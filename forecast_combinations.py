import os
import pandas as pd

# Define the directory containing the forecast files
forecast_dir = "1 dataset/added features/forecasts/"


target_names = [
    "GBPUSD",
    "AUDUSD",
    "NZDUSD",
    "CHFUSD",
    "EURUSD"
]

# best models

models = [
    "ElasticNet",
    "RF",
    "DNN"
]

nwindows = 180


# === equal-weight average ===
def avg_ensemble(df_list):
    return sum(df_list) / len(df_list)

for target in target_names:
    print(f"\n#### Processing {target} ####")

    # Load all model forecasts into dict
    model_files = {m: f"{target}_{m}_{nwindows}.csv" for m in models}
    models_list = {
        m: pd.read_csv(os.path.join(forecast_dir, fname))
        for m, fname in model_files.items()
    }
    
    # --- Pairwise combinations ---
    # ElasticNet + RF
    ens_en_rf = avg_ensemble([models_list["ElasticNet"], models_list["RF"]])
    ens_en_rf.to_csv(os.path.join(forecast_dir, f"{target}_ElasticNet_RF_{nwindows}.csv"), index=False)

    # ElasticNet + DNN
    ens_en_dnn = avg_ensemble([models_list["ElasticNet"], models_list["DNN"]])
    ens_en_dnn.to_csv(os.path.join(forecast_dir, f"{target}_ElasticNet_DNN_{nwindows}.csv"), index=False)

    # RF + DNN
    ens_rf_dnn = avg_ensemble([models_list["RF"], models_list["DNN"]])
    ens_rf_dnn.to_csv(os.path.join(forecast_dir, f"{target}_RF_DNN_{nwindows}.csv"), index=False)

    # --- All three together ---
    ens_all = avg_ensemble([models_list["ElasticNet"], models_list["RF"], models_list["DNN"]])
    ens_all.to_csv(os.path.join(forecast_dir, f"{target}_ElasticNet_RF_DNN_{nwindows}.csv"), index=False)

    print(f"Saved ensembles for {target}")
    


