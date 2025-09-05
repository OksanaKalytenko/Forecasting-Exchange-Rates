import json
import matplotlib.pyplot as plt
import pandas as pd
import os
import re
from datetime import datetime
from dateutil.relativedelta import relativedelta




target_names = [
    "GBPUSD",
    "AUDUSD",
    "NZDUSD",
    "CHFUSD",
    "EURUSD"
]

models = [

    # "LASSO",
    "ElasticNet",
]



# Create output directory
output_dir = "model_interpretation_plots_svg"
os.makedirs(output_dir, exist_ok=True)

forecast_dir = "1 dataset/added features/forecasts/"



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



recession_start = pd.to_datetime("2019-12-31")  # end of 2019Q4, approx Feb 2020
recession_end = pd.to_datetime("2020-04-30")    # approx April 2020 (2020Q2)



end_date = datetime(2024, 11, 1)

new_params1 = end_date - relativedelta(months=132)
new_params2 = end_date - relativedelta(months=84)
new_params3 = end_date - relativedelta(months=36)
hyperparam_dates = [new_params1, new_params2, new_params3]


for target in target_names:
    for model in models:
        filename = os.path.join(forecast_dir, f"{target}_{model}_180_outputs.json")
        print(model)
        with open(filename, "r") as f:
            data = json.load(f)

        for h in range(12): 
            print(h+1)
            horizon_key = str(h)
            entries = data[horizon_key]
            dates = [end_date - relativedelta(months=i) for i in range(len(entries))][::-1]
            # feature time series
            feature_series = []

            for t_idx, entry in enumerate(entries):
                raw_features = entry['selected_features']
                raw_coefs = entry['coeflvl']
                current_values = dict(zip(raw_features, raw_coefs))
                feature_series.append(current_values)
                
            horizon_df = pd.DataFrame(feature_series, index=dates)
            
            # Drop always-zero columns
            #nonzero_df = horizon_df.loc[:, ~(horizon_df == 0).all()]
            nonzero_df = horizon_df.loc[:, ~(horizon_df.abs() < 0.05).all()]
            
            # Rename variables before plotting
            nonzero_df.columns = [rename_feature(col) for col in nonzero_df.columns]

            
            # Grid layout
            n_vars = len(nonzero_df.columns)
            n_cols = 5
            n_rows = (n_vars + n_cols - 1) // n_cols
            
            fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 3, n_rows * 1.5))
            axes = axes.flatten()
            

            max_abs_val = nonzero_df.abs().max().max()
            ylim = max_abs_val * 1.1  # add 10% padding
            
            for i, col in enumerate(nonzero_df.columns):
                
                ax = axes[i]
                
                for j, date in enumerate(hyperparam_dates):
                    ax.axvline(
                        x=date,
                        color='red',
                        linestyle=':',
                        linewidth=1,
                        label='Hyperparam Opt Point' if j == 0 else None  # label only first line to avoid duplicates
                    )
                ax.axvspan(recession_start, recession_end, color='gray', alpha=0.3, label='Recession Period')
                ax.plot(nonzero_df.index, nonzero_df[col], color="navy", linewidth=1)
                ax.axhline(0, color="gray", linewidth=0.5)
                ax.set_title(col, fontsize=8)
                ax.tick_params(axis='both', which='major', labelsize=6)
                ax.tick_params(axis='x', labelrotation=45, labelsize=6)
                ax.set_ylim(-ylim, ylim) 
                ax.grid(False)
            
            # One global legend
            handles, labels = ax.get_legend_handles_labels()
            fig.legend(handles, labels, fontsize=8, loc='upper right')
                        
            # Hide unused axes
            for j in range(i + 1, len(axes)):
                axes[j].set_visible(False)
                
            fig.tight_layout(rect=[0, 0, 1, 0.98])
            plt.show()
            
            # Optional: save
            os.makedirs(f"plots_grid/{target}/{model}", exist_ok=True)
            fig.savefig(f"plots_grid/{target}/{model}/h{h+1}_features.svg", format='svg')
            plt.close()
            

### feature importance - tree based models
models = [
    "RF",
    # "XGB"
]

for target in target_names:
    for model in models:
        filename = os.path.join(forecast_dir, f"{target}_{model}_180_outputs.json")
        print(model)
        with open(filename, "r") as f:
            data = json.load(f)

        for h in range(12): 
            print(h+1)
            horizon_key = str(h)
            entries = data[horizon_key]
            dates = [end_date - relativedelta(months=i) for i in range(len(entries))][::-1]
            # feature time series
            feature_series = []

            for t_idx, entry in enumerate(entries):
                raw_features = entry['selected_features']
                raw_coefs = entry['importance']
                current_values = dict(zip(raw_features, raw_coefs))
                feature_series.append(current_values)
                
            horizon_df = pd.DataFrame(feature_series, index=dates)
            
            # Drop always-zero columns
            #nonzero_df = horizon_df.loc[:, ~(horizon_df == 0).all()]
            nonzero_df = horizon_df.loc[:, ~(horizon_df.abs() < 0.03).all()]
            
            # Rename variables before plotting
            nonzero_df.columns = [rename_feature(col) for col in nonzero_df.columns]

            
            # Grid layout
            n_vars = len(nonzero_df.columns)
            n_cols = 5
            n_rows = (n_vars + n_cols - 1) // n_cols
            
            fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 3, n_rows * 1.5))
            axes = axes.flatten()
            

            max_abs_val = nonzero_df.abs().max().max()
            ylim = max_abs_val * 1.1  # add 10% padding
            
            for i, col in enumerate(nonzero_df.columns):
                
                ax = axes[i]
                
                for j, date in enumerate(hyperparam_dates):
                    ax.axvline(
                        x=date,
                        color='red',
                        linestyle=':',
                        linewidth=1,
                        label='Hyperparam Opt Point' if j == 0 else None  # label only first line to avoid duplicates
                    )
                ax.axvspan(recession_start, recession_end, color='gray', alpha=0.3, label='Recession Period')
                ax.plot(nonzero_df.index, nonzero_df[col], color="navy", linewidth=1)
                ax.axhline(0, color="gray", linewidth=0.5)
                ax.set_title(col, fontsize=8)
                ax.tick_params(axis='both', which='major', labelsize=6)
                ax.tick_params(axis='x', labelrotation=45, labelsize=6)
                ax.set_ylim(0, ylim) 
                ax.grid(False)
            
            # One global legend
            handles, labels = ax.get_legend_handles_labels()
            fig.legend(handles, labels, fontsize=8, loc='upper right')
                        
            # Hide unused axes
            for j in range(i + 1, len(axes)):
                axes[j].set_visible(False)
                
            fig.tight_layout(rect=[0, 0, 1, 0.98])
            plt.show()
            
            # Optional: save
            os.makedirs(f"plots_grid/{target}/{model}", exist_ok=True)
            fig.savefig(f"plots_grid/{target}/{model}/h{h+1}_features.svg", format='svg')
            plt.close()
            