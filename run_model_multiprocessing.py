
import numpy as np
import pandas as pd
from rolling_window import *
import pickle
import json
from tqdm import tqdm

import argparse

from multiprocessing import Pool, Process, Manager
from multiprocessing.shared_memory import SharedMemory
from functools import partial

import warnings
from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings("ignore", category=ConvergenceWarning)
from warnings import simplefilter
simplefilter(action="ignore", category=pd.errors.PerformanceWarning)

target_names = [
    "GBPUSD",
    "EURUSD",
    "CHFUSD",
    "AUDUSD",
    "NZDUSD",
]

global_files = {
    "global_variables": {'filepath': 'cleaned_data/data/global_variables.csv', 'args': {'index_col': 'date', 'sep': ';'}},
    "ivs": {'filepath': 'cleaned_data/data/idiosyncratic_volatility_skewness.csv', 'args': {'index_col': 'Month'}},
    "log_returns": {'filepath': 'cleaned_data/data/log_returns.csv', 'args': {'index_col': 'date', 'sep': ';'}},
    "us_data": {'filepath': 'cleaned_data/data/us_data.csv', 'args': {'index_col': 'date', 'sep': ';'}}
}

models = {
    "LASSO": runlasso,
    # "ElasticNet": runelasticnet,
    # "RF": runrf,
    # "XGB": runxgb, 
    # "DNN": runnn
}

tune_functions = {
    "LASSO": tunelasso,
    "ElasticNet": tuneelasticnet,
    "RF": tunerf,
    "XGB": tunexgb,
    "DNN": tunenn
} 

# Rolling window
nwindows = 180
cv_nwindows = 1
# number of predictions inside each cv window
cv_npredictions = 10
optimize_every = 48
nmodels = 12

# Placeholder class to print updates as JSON
class JSON_Progress:
    def __init__(self, total, position, desc, leave):
        self.total = total
        self.position = position
        self.desc = desc
        self.leave = leave
        self.progress = 0
        self.update(0)
    
    def refresh(self):
        return
    
    def update(self, new_progress):
        self.progress += new_progress
        print(f'{{ "desc": "{self.desc}", "position": {self.position}, "total": {self.total}, "progress": {self.progress} }}')
        
    def reset(self):
        self.progress = 0
        self.update(0)
        
    def close(self):
        return




def create_shared_memory_from_dataframe(df, shm_name):
    """Converts a DataFrame to a shared memory array."""
    array = df.to_numpy()
    flat_array = array.flatten()
    try:
        shm = SharedMemory(name=shm_name, create=True, size=flat_array.nbytes)
    except FileExistsError:
        shm = SharedMemory(name=shm_name) # Load the old one and close it, if it already exists
        shm.close()
        shm.unlink()
        shm = SharedMemory(name=shm_name, create=True, size=flat_array.nbytes)
        
    shared_array = np.ndarray(flat_array.shape, dtype=flat_array.dtype, buffer=shm.buf)
    shared_array[:] = flat_array[:]
    return shm, {"shm_name": shm_name, "shape": array.shape, "columns": df.columns, "index": df.index}

def read_shared_memory_to_dataframe(shm_name, shape, columns, index):
    """Reads shared memory and converts it back to a DataFrame."""
    existing_shm = SharedMemory(name=shm_name)
    flat_array = np.ndarray(shape=np.prod(shape), dtype=np.float64, buffer=existing_shm.buf)
    array = flat_array.reshape(shape)
    df = pd.DataFrame(array, columns=columns, index=index)
    return df, existing_shm

def load_and_prepare_df(path, shm_name, **kwargs):
    dt = pd.read_csv(path, **kwargs)
    # Ensure 'date' is the index and is datetime
    dt.index = pd.to_datetime(dt.index)
    
    return create_shared_memory_from_dataframe(dt, shm_name=shm_name)


def monitor_progress(model_indices, global_progress_names, progress_queue, json_progress=False, default_total=1): # total gets updated via message, just a placeholder
    if json_progress:
        used_progress = JSON_Progress
    else:
        used_progress = tqdm
        
        
    global_bars = {
        progress_name: used_progress(total=default_total, position=progress_index, desc=global_progress_names[progress_name], leave=True) # Each model id can have maximum 3 digits, space padded
        for progress_index, progress_name in enumerate(global_progress_names.keys())
    }
    
    model_bars = {
        model_id: used_progress(total=default_total, position=(len(global_bars.keys()) + model_index), desc=f"Model {model_id:3}", leave=True) # Each model id can have maximum 3 digits, space padded
        for model_index, model_id in enumerate(model_indices)
    }
    
    bars = {**global_bars, **model_bars}
    

    done_count = 0
    while done_count < len(bars.keys()):
        msg = progress_queue.get()
        msg_type = msg[0]

        if msg_type == "UPDATE":
            _, model_id, update = msg
            bars[model_id].update(update)
            bars[model_id].refresh()

        elif msg_type == "SET_TOTAL":
            _, model_id, new_total = msg
            bars[model_id].total = new_total
            bars[model_id].refresh()

        elif msg_type == "DONE":
            _, model_id = msg
            done_count += 1
        
        elif msg_type == "RESET":
            _, model_id = msg
            bars[model_id].reset()

    for bar in bars.values():
        bar.close()


def run_model_index(i, shm_dfs, shm_global_dfs, target_name, model_name, progress_queue):
    #print(f"Starting model {i}")
    """Worker function that reads shared memory and processes a row."""
    dfs = dict()
    global_dfs = dict()
    shms = dict()
    for key, shm_meta in shm_dfs.items():
        dfs[key], shms[f'targets_{key}'] = read_shared_memory_to_dataframe(shm_meta['shm_name'], shm_meta['shape'], shm_meta['columns'], shm_meta['index'])
    for key, shm_meta in shm_global_dfs.items():
        global_dfs[key], shms[f'global_{key}'] = read_shared_memory_to_dataframe(shm_meta['shm_name'], shm_meta['shape'], shm_meta['columns'], shm_meta['index'])

    result = rolling_window(models[model_name], dfs, global_dfs, nwindows + i - 1, i, target_name, cv_nwindows=cv_nwindows, optimize_every=optimize_every, cv_nrolling=(cv_npredictions-1), tune_fn=tune_functions[model_name], progress_queue=progress_queue)
    
    # Clear resources
    for key, shm in shms.items():
        shm.close()
    
    #print(f"Training of one horizon model ({i}) finished.")
    return result

def run_for_target(target_name, dfs, global_dfs, model_name, model_indices, num_processes, progress_queue):
    model_list = None
    
    with Pool(processes=num_processes) as p:
        #print("Starting processes...")
        
        partial_model_index = partial(run_model_index, shm_dfs=dfs, shm_global_dfs=global_dfs, target_name=target_name, model_name=model_name, progress_queue=progress_queue)
        model_list = p.map(partial_model_index, model_indices)
        
        #print("Training all models finished.")

    forecasts = np.column_stack([model['forecast'][:nwindows] for model in model_list])
    model_outputs = {model_index: model['outputs'] for model_index, model in enumerate(model_list) }
    model_params = {model_index: model['params'] for model_index, model in enumerate(model_list) }
    model_indizes = {model_index: model['index'] for model_index, model in enumerate(model_list) }

    forecasts = accumulate_model(forecasts)

    # Save forecasts to file
    with open(f"results/{target_name}_{model_name}_{nwindows}.pkl", "wb") as f:
        pickle.dump(forecasts, f)

    forecasts.to_csv(f"results/{target_name}_{model_name}_{nwindows}.csv", index=False)
    
    # Save model_outputs to file
    with open(f"results/{target_name}_{model_name}_{nwindows}_outputs.json", 'w') as f:
         json.dump(model_outputs, f, indent=2)
         
    with open(f"results/{target_name}_{model_name}_{nwindows}_params.json", 'w') as f:
         json.dump(model_params, f, indent=2)
    
    with open(f"results/{target_name}_{model_name}_{nwindows}_indizes.json", 'w') as f:
         json.dump(model_indizes, f, indent=2)

def check_positive(value):
    ivalue = int(value)
    if ivalue <= 0:
        raise argparse.ArgumentTypeError("%s is an invalid positive int value" % value)
    return ivalue

def main():
    global_progress_names = {
        'model': 'ModelType',
        'target': 'Target   '
    }
    
    parser = argparse.ArgumentParser(description="Parse arguments")
    parser.add_argument("--json-progress", default=False, action="store_true",
                        help="Print progress results as JSON")
    parser.add_argument('--num-processes', type=check_positive, default=6)
    args = parser.parse_args()
    
    shms = dict()
    
    global_dfs = dict()
    for filename, file_load_settings in global_files.items():
        #print(f"Preparing global data {filename}.")
        shms[f'global_{filename}'], global_dfs[filename] = load_and_prepare_df(file_load_settings['filepath'], f'global_{filename}', **(file_load_settings['args']))
        
    target_dfs = dict()
    for target_name in target_names:
        shms[f'targets_{target_name}'], target_dfs[target_name] = load_and_prepare_df(f'cleaned_data/data/{target_name}.csv', shm_name=f'targets_{target_name}', index_col='date', sep=';')
    
    model_indices = list(range(1, (nmodels + 1)))
    
    try:
        with Manager() as manager:
            progress_queue = manager.Queue()
            
            monitor = Process(target=monitor_progress, args=(model_indices, global_progress_names, progress_queue, args.json_progress))
            monitor.start()
            
            progress_queue.put(("SET_TOTAL", 'model', len(models.keys())))
            progress_queue.put(("SET_TOTAL", 'target', len(target_names)))
            
            for model_name in models.keys():
                progress_queue.put(("RESET", 'target'))
                for target_name in target_names:
                    #print(f"Starting for target {target_name}.")
                    
                    # Reset all model progress bars
                    for model_index in model_indices:
                        progress_queue.put(("RESET", model_index))
                    
                    run_for_target(target_name, target_dfs, global_dfs, model_name, model_indices, args.num_processes, progress_queue)
                    
                    progress_queue.put(("UPDATE", 'target', 1))
                progress_queue.put(("UPDATE", 'model', 1))

            progress_queue.put(("DONE", 'model'))
            progress_queue.put(("DONE", 'target'))
            
            # Finish all model progress bars
            for model_index in model_indices:
                progress_queue.put(("DONE", model_index))

            monitor.join()
    finally:
        # Clean up shared memory
        for key, shm in shms.items():
            shm.close()
            shm.unlink()
        
    
if __name__ == "__main__":
    main()
    
