import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
from dateutil.relativedelta import relativedelta
from sklearn.metrics import mean_squared_error
import os
os.makedirs("plots", exist_ok=True)


# Define the directory containing the forecast files
forecast_dir = "1 dataset/added features/forecasts/"

target_names = [
    "GBPUSD",
    "AUDUSD",
    "NZDUSD",
    "CHFUSD",
    "EURUSD"
]

models = [
    "no_change",
    "LASSO",
    "ElasticNet",
    "RF",
    "XGB",
    "DNN"
]


colors = {
    "NC": "#0C00EB",
    "LASSO": "#DC00EB",
    "ElasticNet": "#f08432",
    "RF": "#00A35D",
    "XGB": "#0362FA", 
    "DNN": "#000000"
}

### models combinations

# models = [
#     "no_change",
#     "ElasticNet_RF",
#     "ElasticNet_DNN",
#     "RF_DNN",
#     "ElasticNet_RF_DNN"
# ]

# colors = {
#     "NC": "#0C00EB",
#     "ElasticNet_RF": "#DC00EB",
#     "ElasticNet_DNN": "#f08432",
#     "RF_DNN": "#00A35D",
#     "ElasticNet_RF_DNN": "#0362FA", 
# }

nwindows = 180
rolling_window_size = 60  # Size of the rolling window


# Define the recession period as datetime (adjust format as per your 'date["date"]' dtype)
recession_start = pd.to_datetime("2019-12-31")  # end of 2019Q4, approx Feb 2020
recession_end = pd.to_datetime("2020-04-30")    # approx April 2020 (2020Q2)

end_date = datetime(2024, 11, 1)

new_params1 = end_date - relativedelta(months=132)
new_params2 = end_date - relativedelta(months=84)
new_params3 = end_date - relativedelta(months=36)
hyperparam_dates = [new_params1, new_params2, new_params3]

target_mse_dfs = {}
rolling_errors_all_targets = {}

# Function to calculate MSE for rolling windows

def rolling_metrics(y_true, y_pred, window):
    mse_list = []
    for end in range(window, len(y_true)):
        start = end - window
        mse = mean_squared_error(y_true[start:end], y_pred[start:end])
        mse_list.append(mse)   
    return mse_list



for target in target_names:
    print(f"\n#### Processing {target} ####")

    rename_dict = {
        f"{target}_{model}_{nwindows}.csv": ("NC" if model == "no_change" else model)
        for model in models
    }

    # Load data
    yout = pd.read_csv(os.path.join(forecast_dir, f"yout_{target}_{nwindows}.csv"))
    date = pd.read_csv(os.path.join(forecast_dir, f"yout_{target}_index{nwindows}.csv"))
    date['date'] = pd.to_datetime(date['date'])

    # Load models
    model_files = [f"{target}_{model}_{nwindows}.csv" for model in models]
    models_list = {
        model_file: pd.read_csv(os.path.join(forecast_dir, model_file))
        for model_file in model_files
    }

    # Plot actual vs forecast (excluding NC)
    filtered_keys = [k for k in models_list if "no_change" not in k]
    fig, axes = plt.subplots(len(filtered_keys), 1, figsize=(24, 6 * len(filtered_keys)), sharex=True, sharey=True)
    
    if len(filtered_keys) == 1:
        axes = [axes]
        
    for ax, model_key in zip(axes, filtered_keys):
        model_name = rename_dict[model_key]
        
        ax.plot(date["date"], yout["y"].values, label="Actual", color='#0C00EB')
        ax.plot(date["date"], models_list[model_key]["t+1"].values, label=f"Forecast with {model_name}", color='#EB5500')
        
        ax.axvspan(recession_start, recession_end, color='gray', alpha=0.3, label='Recession Period')
        
        for j, hp_date in enumerate(hyperparam_dates):
            ax.axvline(
                x=hp_date,
                color='red',
                linestyle=':',
                linewidth=1,
                label='Hyperparam Opt Point' if j == 0 else None  # label only the first to avoid duplicates
            )
        
        ax.set_title(f'{target}: Actual vs {model_name}, horizon = 1', fontsize=20)
        ax.set_xlabel('Date', fontsize=16)
        ax.set_ylabel('Value', fontsize=16)
        ax.legend(fontsize=16)
        ax.grid(True)

    plt.tight_layout()
    plt.savefig(f"plots/{target}_forecast_vs_actual.svg", format='svg')
    plt.show()

    # --------- Static MSE ---------
    errors_mse = {}
    for model_file, model in models_list.items():
        error_mse = [mean_squared_error(yout.iloc[:, 0], model.iloc[:, i]) for i in range(12)]
        errors_mse[model_file] = error_mse

    errors_mse_df = pd.DataFrame(errors_mse).rename(columns=rename_dict)
    errors_mse_df.index += 1
    errors_mse_df.index.name = 'horizon'
    errors_mse_df = errors_mse_df.div(errors_mse_df["NC"], axis=0)
    errors_mse_df = errors_mse_df[["NC"] + [col for col in errors_mse_df.columns if col != "NC"]]

    # print(errors_mse_df)
    
    # Convert to LaTeX
    latex_table = errors_mse_df.to_latex(index=False, float_format=lambda x: f"{x:.2f}")
    print(latex_table)

    target_mse_dfs[target] = errors_mse_df

    # --------- Rolling MSE ---------
    rolling_errors_mse = {}
    for model_file, model in models_list.items():
        model_mse = [rolling_metrics(yout.iloc[:, 0], model.iloc[:, i], rolling_window_size) for i in range(12)]
        rolling_errors_mse[model_file] = np.array(model_mse).T

    nc_key = f"{target}_no_change_{nwindows}.csv"
    rolling_errors_mse_normalized = {}

    for model_file, errors_array in rolling_errors_mse.items():
        if nc_key in rolling_errors_mse:
            rolling_errors_mse_normalized[model_file] = errors_array / rolling_errors_mse[nc_key]
    rolling_errors_normalized = {
        rename_dict[k]: v for k, v in rolling_errors_mse_normalized.items() if k != nc_key
    }
    rolling_errors_all_targets[target] = rolling_errors_normalized

# --------- Rolling MSE PLOTS ---------


for target in target_names:
    date = pd.read_csv(os.path.join(forecast_dir, f"yout_{target}_index{nwindows}.csv"))
    date['date'] = pd.to_datetime(date['date'])
    start_date = date["date"].iloc[rolling_window_size:]

    for h in range(12):  # Horizons
        plt.figure(figsize=(18, 12))
        for model, errors in rolling_errors_all_targets[target].items():
            if h < errors.shape[1]:
                plt.plot(start_date, errors[:, h], label=model, color=colors.get(model, 'black'), linewidth=2)

        plt.title(f'Rolling MSPE - {target}, h = {h+1}', fontsize=24)
        plt.xlabel('Date', fontsize=20)
        plt.ylabel('MSPE', fontsize=20)
        plt.xticks(fontsize=18, rotation=45)
        plt.yticks(fontsize=18)
        
        # Add shaded vertical bar for recession
        plt.axvspan(recession_start, recession_end, color='gray', alpha=0.3, label='Recession Period')

        plt.grid(True)
        plt.legend(fontsize=16)
        plt.tight_layout()
        plt.savefig(f"plots/{target}_rolling_mspe_h{h+1}.svg", format='svg')
        plt.show()      




