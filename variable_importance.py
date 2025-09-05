import pandas as pd
import numpy as np
import json
import re
import matplotlib.pyplot as plt
import math
import os
from rolling_window import *
import warnings
warnings.filterwarnings('ignore')

target_names = [
    "GBPUSD",
    "CHFUSD",
    "AUDUSD",
    "NZDUSD",
    "EURUSD"
]

models = {
    "LASSO": runlasso,
    "ElasticNet": runelasticnet,
    "RF": runrf,
    "XGB": runxgb, 
    "DNN": runnn
}
 

### choose parameter values       
model_params = {
    "alpha": 0.7,
    "l1_ratio": 0.3
    
}

global_files = {
    "global_variables": {'filepath': 'cleaned_data/data/global_variables.csv', 'args': {'index_col': 'date', 'sep': ';'}},
    "ivs": {'filepath': 'cleaned_data/data/idiosyncratic_volatility_skewness.csv', 'args': {'index_col': 'Month'}},
    "log_returns": {'filepath': 'cleaned_data/data/log_returns.csv', 'args': {'index_col': 'date', 'sep': ';'}},
    "us_data": {'filepath': 'cleaned_data/data/us_data.csv', 'args': {'index_col': 'date', 'sep': ';'}}
}

def load_and_prepare_df(path, **kwargs):
    dt = pd.read_csv(path, **kwargs)
    # Ensure 'date' is the index and is datetime
    dt.index = pd.to_datetime(dt.index)
    
    return dt

global_dfs = dict()
for filename, file_load_settings in global_files.items():
    global_dfs[filename] = load_and_prepare_df(file_load_settings['filepath'], **(file_load_settings['args']))
    
target_dfs = dict()
for target_name in target_names:
    target_dfs[target_name] = load_and_prepare_df(f'cleaned_data/data/{target_name}.csv', index_col='date', sep=';')

# Static parameters
random_state = 42

# Parameters to change for different models
variable = "GBPUSD"
model_name = "ElasticNet"
horizon = 1
#sample 1
start_date = '2005-01-01'
end_date = '2014-12-01'

# # #sample 2 full dataset
# start_date = '1994-05-01'
# end_date = '2024-11-01'

#sample 3
# start_date = '2015-01-01'
# end_date = '2024-11-01'


# Create model and run

fn = models[model_name]

start_index = global_dfs['log_returns'].index.get_loc(start_date)

end_index = global_dfs['log_returns'].index.get_loc(end_date)

indices = np.arange(start_index, (end_index + 1))

result = fn(ind=indices,
    dfs=target_dfs,
    global_dfs=global_dfs,
    horizon=horizon,
    variable=variable,
    model_params=model_params,
    random_state=random_state)

with open(f"model_interpretation/variable_importance/{variable}_{model_name}_{horizon}_{start_date}_{end_date}_outputs_simple.json", 'w') as f:
     json.dump(result, f, indent=2)

data = result["outputs"]



target_pattern = "GBPUSD|AUDUSD|NZDUSD|CHFUSD|EURUSD"

def rename_feature(name):
    
    name = name.replace("CumulativeReturn12m", "RET12M")
    
    pattern = rf"^([A-Za-z0-9]+)_({target_pattern})(.*)"
    match = re.match(pattern, name)
    if match:
        prefix, currency, rest = match.groups()
        name = f"{prefix} ({currency}){rest}"
    
    if "__" in name:
        name = re.sub(r"_{2,}", " * ", name)
    
    return name


def plot_nonzero_coefs(feature_names, coefs, title, output_path, rename_func=lambda x: x, tolerance=0):
    # Filter out small coefficients
    filtered = [(rename_feature(f), c) for f, c in zip(feature_names, coefs) if abs(c) > tolerance]
    
    if not filtered:
        print("No significant coefficients to plot.")
        return

    feature_names, coefpar = zip(*filtered)
    num_features = len(feature_names)

    features_per_row = 25
    num_rows = math.ceil(num_features / features_per_row)

    feature_chunks = [feature_names[i:i + features_per_row] for i in range(0, num_features, features_per_row)]
    coef_chunks = [coefpar[i:i + features_per_row] for i in range(0, num_features, features_per_row)]

    fig, axs = plt.subplots(num_rows, 1, figsize=(15, 5 * num_rows), sharey=True)
    if num_rows == 1:
        axs = [axs]

    width = 0.35
    x_full = np.arange(features_per_row)
    
    max_abs_val = max(abs(x) for x in coefs)
    ylim = max_abs_val * 1.1  # add 10% padding
    yticks = np.linspace(-ylim, ylim, num=7)

    for i, (features, coefs) in enumerate(zip(feature_chunks, coef_chunks)):
        pad_length = features_per_row - len(features)
        padded_coefs = list(coefs) + [0] * pad_length

        axs[i].bar(x_full, padded_coefs, width, color='blue', alpha=0.9, align='center')
        axs[i].set_xticks(x_full[:len(features)])
        axs[i].set_xticklabels(features, rotation=80)

        axs[i].axhline(0, color='black', linewidth=0.5)
        axs[i].set_ylabel("Feature Importances") #Standardized Coefficients
        axs[i].set_title(title if num_rows == 1 else f"{title} – Part {i+1}")
        
        # Add y-axis ticks
        axs[i].set_yticks(yticks)
        axs[i].set_yticklabels([f"{yt:.2f}" for yt in yticks])

    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    #print(f"Plot saved to {output_path}")


plot_nonzero_coefs(
    feature_names=data["selected_features"],
    coefs=data["coeflvl"],
    title=f"{variable} - {model_name} - horizon {horizon}",
    output_path=f"model_interpretation/variable_importance/{variable}_{model_name}_{horizon}_{start_date}_{end_date}_simple.svg"
)



################################################
############## Random Forest  ##################



model_params = {
        "n_estimators": 400,
        "max_depth": 5,
        "min_samples_split": 10,
        "min_samples_leaf": 10
        }
    
    
# Parameters to change for different models
variable = "NZDUSD"
model_name = "RF"
horizon = 12
#sample 1
# start_date = '2005-01-01'
# end_date = '2014-12-01'

# #sample 2 full dataset
# start_date = '1994-05-01'
# end_date = '2024-11-01'

#sample 3
start_date = '2015-01-01'
end_date = '2024-11-01'



# Create model and run

fn = models[model_name]

start_index = global_dfs['log_returns'].index.get_loc(start_date)

end_index = global_dfs['log_returns'].index.get_loc(end_date)

indices = np.arange(start_index, (end_index + 1))

result = fn(ind=indices,
    dfs=target_dfs,
    global_dfs=global_dfs,
    horizon=horizon,
    variable=variable,
    model_params=model_params,
    random_state=random_state)


# with open(f"model_interpretation/variable_importance/{variable}_{model_name}_{horizon}_{start_date}_{end_date}_outputs_simple.json", 'w') as f:
#      json.dump(result, f, indent=2)

data = result["outputs"]


plot_nonzero_coefs(
    feature_names=data["selected_features"],
    coefs=data["importance"],
    title=f"{variable} - {model_name} - horizon {horizon}",
    output_path=f"model_interpretation/variable_importance/{variable}_{model_name}_{horizon}_{start_date}_{end_date}_interactions.svg",
    tolerance=0.01
)

