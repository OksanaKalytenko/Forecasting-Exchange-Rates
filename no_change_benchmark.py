import pandas as pd
import numpy as np
import pickle

# window size
nwindows = 180

dt = pd.read_csv('cleaned_data/data/log_returns.csv', sep=";", index_col = "date")
# Ensure 'date' is the index and is datetime
dt.index = pd.to_datetime(dt.index)
dt.index.freq = 'MS'

# targets - all rates in columns
targets = list(dt.columns)

for target_name in targets:    
    # Safe files
    safe_target_name = target_name.replace("/", "")
    
    y = dt[target_name]
    
    # rolling cumulative returns (3M, 6M, 12M)
    def roll_prod(x, n):
        return x.rolling(n).apply(np.prod, raw=True) - 1

    # Accumulated returns
    y = pd.concat([
        y,
        roll_prod(1 + y, 3),
        roll_prod(1 + y, 6),
        roll_prod(1 + y, 12)
    ], axis=1)
    
    y.columns = ['y', 'roll_prod_3', 'roll_prod_6', 'roll_prod_12']
    
    # only last nwindows observations
    yout = y.tail(nwindows)

    # === No-change benchmark for returns ===
    # Forecasted returns are 0 for all horizons
    no_change = np.zeros((nwindows, 12))

    # Forecasted cumulative returns are also 0
    no_change3 = np.zeros(nwindows)
    no_change6 = np.zeros(nwindows)
    no_change12 = np.zeros(nwindows)

    # Combine all benchmarks
    no_change = np.column_stack((no_change, no_change3, no_change6, no_change12))
    
    # Column names 
    colnames = [f"t+{i}" for i in range(1, 13)] + ["acc3", "acc6", "acc12"]
    
    # Save as DataFrame
    no_change_df = pd.DataFrame(no_change, columns=colnames, index=yout.index)
    
    
    with open(f"forecasts/yout_{safe_target_name}_{nwindows}.pkl", "wb") as f:
        pickle.dump(yout, f)
     
    with open(f"forecasts/{safe_target_name}_no_change_{nwindows}.pkl", "wb") as f:
        pickle.dump(no_change_df, f)
         
    yout.to_csv(f"forecasts/yout_{safe_target_name}_{nwindows}.csv", index=False)
    no_change_df.to_csv(f"forecasts/{safe_target_name}_no_change_{nwindows}.csv", index=False)
    
    
    # Create a new DataFrame containing only the index
    index_df = pd.DataFrame(yout.index, columns=['date'])
    # Save the index DataFrame to a CSV file
    index_df.to_csv(f"forecasts/yout_{safe_target_name}_index{nwindows}.csv", index=False)

