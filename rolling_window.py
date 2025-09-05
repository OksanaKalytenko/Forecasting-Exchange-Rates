import numpy as np
import pandas as pd
from data_preparation import dataprep
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Lasso
from sklearn.linear_model import ElasticNet
from xgboost import XGBRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import root_mean_squared_error
import optuna

optuna.logging.set_verbosity(optuna.logging.WARNING)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")



def show_progress_and_run(process_index, current_index, max_index, fn, progress_queue, **kwargs):
    if progress_queue is not None:
        if current_index == 0:
            progress_queue.put(("SET_TOTAL", process_index, max_index))
            
    results = fn(**kwargs)
    
    if progress_queue is not None:
        progress_queue.put(("UPDATE", process_index, 1))
    
    return results



def rolling_window(fn, dfs, global_dfs, nwindow=1, horizon=None, variable=None, cv_nwindows=1, cv_nrolling=0, optimize_every=None, tune_trials=60, random_state=42, tune_fn=None, **fn_kwargs):    
    target_length = len(global_dfs['log_returns'])
    
    first_prediction = target_length - nwindow
    # Size of the window
    full_window_size = target_length - nwindow
    # Reserve cv_nwindows non-overlapping windows for cross validation. This is the split of the training data. From there the window size is calculated to be uniform for cv and training
    cv_window_size = int(full_window_size / (cv_nwindows + 1))
    # Subtract horizon from all windows to allow for cv without lookahead bias
    cv_window_size_horizon = cv_window_size - horizon
    # Make the window size smaller to allow for rolling all the cv_windows - By default 0, just takes one prediction, no rolling
    window_size = cv_window_size_horizon - cv_nrolling
    print(window_size)
    # Create an index matrix
    indmat = np.full((window_size, nwindow), np.nan)

    # The rows in the first process of creating indmat are basically all start indices for the window.
    # Construct index array by taking a range array of length nwindow as the start.
    # It needs to have window_size rows in the end for transpose.
    # So start from (- window_size) seen from the end and repeat until the end is reached
    indmat[0, :] = np.arange(start=(first_prediction - window_size), stop=(target_length - window_size))
    
    # By default optimize every cv_windows so we only have non-overlapping
    if optimize_every is None:
        optimize_every = cv_window_size * cv_nwindows
    
    # Fill the index matrix
    for i in range(1, len(indmat)):
        indmat[i, :] = indmat[i - 1, :] + 1
        
    indmat = indmat.T
    
    forecast, outputs, indizes, params = [], [], [], []
    current_params = None
    
    for i in range(len(indmat)):
        current_indices = indmat[i, :].astype(int)
        used_index_range = global_dfs['log_returns'].iloc[current_indices].index
        index = [str(used_index_range[0]), str(used_index_range[-1])]
        indizes.append(index)

        tune = (i % optimize_every == 0)
        
        if tune or current_params is None:
            def objective(trial):
                metrics = []
                
                # Only create params once for each iteration
                tuning_params = tune_fn(trial)
                # For tuning go back at least one window size, so we end with CV before we start the next prediction
                # Go back more if cv_nwindows is bigger than 1. Reversed, so we start from the oldest window.
                # The tuning windows are blocked and do not overlap
                for current_cv_window in reversed(range(cv_nwindows)):
                    # Go back by the largest window size division (first split for number of windows). Inside we take the smallest window size that leaves space for all cv moves
                    current_tune_indices = current_indices - (cv_window_size * (current_cv_window + 1))
                    
                    # Move inside the cv_window split by each rolling index and add results. If cv_nrolling is 0 it behaves like regular without rolling
                    for current_cv_rolling in range(cv_nrolling + 1):
                        current_rolling_tune_indices = current_tune_indices + current_cv_rolling
                        
                        tune_result = fn(ind=current_rolling_tune_indices,
                            dfs=dfs,
                            global_dfs=global_dfs,
                            horizon=horizon,
                            variable=variable,
                            model_params=tuning_params,
                            random_state=random_state,
                            **fn_kwargs)
                        
                        metrics.append(tune_result['outputs']['metric'])
                    
                return float(np.mean(metrics))
            
            # Execute tuning and save best_params as current params
            study = optuna.create_study(
                direction="minimize",
                sampler=optuna.samplers.TPESampler(seed=random_state)
                )
            study.optimize(objective, n_trials=tune_trials, show_progress_bar=False)
            
            current_params = study.best_params
            
            params.append({'used_params': current_params, 'index': i})
            
        # Run the model as usual with the last tuned params
        # In each tuning cycle we take a new model with completely new parameters, so there is no bias from past executions
        # Each time the tune flag is true it marks a new experiment/study
        result = show_progress_and_run(
            horizon, i, len(indmat), fn,
            ind=current_indices,
            dfs=dfs,
            global_dfs=global_dfs,
            horizon=horizon,
            variable=variable,
            model_params=current_params,
            random_state=random_state,
            **fn_kwargs
            )

        # Extract forecasts and outputs
        forecast.append(result['forecast'])
        outputs.append(result['outputs'])
    
    return {'forecast': forecast, 'outputs': outputs, 'params': params, 'index': indizes}

def tunelasso(trial):
    return {
        "alpha": trial.suggest_float("alpha", 0.5, 0.7, log=True)
    }

def runlasso(ind, dfs, global_dfs, variable, horizon, model_params, random_state, **kwargs):    
    prep_data = dataprep(ind, dfs, global_dfs, variable, horizon)
    Xin = prep_data['Xin']
    yin = prep_data['yin']
    Xout = prep_data['Xout']
    Yout = prep_data['Yout']
    features = prep_data['features']
    
    # Standardize features 
    scaler = StandardScaler()
    Xin_std = scaler.fit_transform(Xin)
    Xout_std = scaler.transform(Xout)
    
    # Center the target (yin), but do not scale
    yin_mean = yin.mean()
    yin_centered = yin.values - yin_mean

    lasso = Lasso(**model_params, random_state=random_state)

    lasso.fit(Xin_std, yin_centered)
    
    forecast_centered = lasso.predict(Xout_std)[0]
    forecast = forecast_centered + yin_mean  # Add back the mean 

    # Outputs
    coeflvl = lasso.coef_
    coefpar = coeflvl * scaler.scale_  # Rescale to original variable scale
    lambda_used = model_params['alpha']

    outputs = {
        'coeflvl': coeflvl.tolist(),
        'coefpar': coefpar.tolist(),
        'lambda': float(lambda_used),
        'selected_features': features,
        'metric': (root_mean_squared_error([Yout], [forecast]) if Yout is not None else None)
    }

    return {'forecast': forecast, 'outputs': outputs}


def tuneelasticnet(trial):
    return {
        "alpha": trial.suggest_float("alpha", 0.6, 1.0, log=True),
        "l1_ratio": trial.suggest_float("l1_ratio", 0.4, 0.5, log=False)
    }

def runelasticnet(ind, dfs, global_dfs, variable, horizon, model_params, random_state, **kwargs):
    
    prep_data = dataprep(ind, dfs, global_dfs, variable, horizon) 
    Xin = prep_data['Xin']
    yin = prep_data['yin']
    Xout = prep_data['Xout']
    Yout = prep_data['Yout']
    features = prep_data['features']

        
    # Standardize features 
    scaler = StandardScaler()
    Xin_std = scaler.fit_transform(Xin)
    Xout_std = scaler.transform(Xout)
    
    # Center the target 
    yin_mean = yin.mean()
    yin_centered = yin.values - yin_mean
    
    elasticnet = ElasticNet(**model_params, random_state=random_state)
    # Fit the model
    elasticnet.fit(Xin_std, yin_centered)

    modelest = elasticnet
    best_alpha = model_params['alpha']
    best_l1_ratio = model_params['l1_ratio']
    
    forecast_centered = modelest.predict(Xout_std)[0]
    forecast = forecast_centered + yin_mean  # Add back the mean 
    
    # Outputs
    coeflvl = modelest.coef_
    coefpar = coeflvl * scaler.scale_  # Rescale to original variable scale
    lambda_used = best_alpha
    
    outputs = {
        'coeflvl': coeflvl.tolist(),
        'coefpar': coefpar.tolist(),
        'lambda': float(lambda_used),
        'l1_ratio': float(best_l1_ratio),
        'selected_features': features,
        'metric': (root_mean_squared_error([Yout], [forecast]) if Yout is not None else None)
    }
    
    return {'forecast': forecast, 'outputs': outputs}
    
def tunerf(trial):
    return {
        "n_estimators": trial.suggest_int('n_estimators', 300, 500),
        "max_depth": trial.suggest_int('max_depth', 3, 10),
        "min_samples_split": trial.suggest_int('min_samples_split', 5, 20),
        "min_samples_leaf": trial.suggest_int('min_samples_leaf', 5, 20)
    }

def runrf(ind, dfs, global_dfs, variable, horizon, model_params, random_state, **kwargs):
    
    prep_data = dataprep(ind, dfs, global_dfs, variable, horizon)
    Xin = prep_data['Xin']
    yin = prep_data['yin']
    Xout = prep_data['Xout']
    Yout = prep_data['Yout']
    features = prep_data['features']
        
    n_features = Xin.shape[1] 
    max_feat = max(n_features // 3, 1)
    # current params
    rf_model = RandomForestRegressor(
        **model_params,
        max_features=max_feat,
        bootstrap=True,
        random_state=random_state,
        n_jobs=1
        )

    rf_model.fit(Xin, yin)
    forecast = rf_model.predict(Xout)
    # Get feature importance directly from the trained model
    importance = rf_model.feature_importances_
    
    outputs = {'importance': importance.tolist(),
               'selected_features': features,
               'metric': (root_mean_squared_error([Yout], [forecast]) if Yout is not None else None)
               }
    
    return {'forecast': forecast, 'outputs': outputs}

def tunexgb(trial):
    return {
        "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.05, log=True),
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "subsample": trial.suggest_float("subsample", 0.7, 0.9),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 0.8),
        "min_child_weight": trial.suggest_int("min_child_weight", 5, 20),
        "reg_lambda": trial.suggest_float("lambda", 5.0, 20.0, log=True),
        "reg_alpha": trial.suggest_float("alpha", 5.0, 20.0, log=True),    
    }

def runxgb(ind, dfs, global_dfs, variable, horizon, model_params, random_state, **kwargs):
    
    prep_data = dataprep(ind, dfs, global_dfs, variable, horizon)
    Xin = prep_data['Xin']
    yin = prep_data['yin']
    Xout = prep_data['Xout']
    Yout = prep_data['Yout']
    features = prep_data['features']
    
    # XGBoost model
    xgb_model = XGBRegressor(
        **model_params,
        verbosity=0,
        objective="reg:squarederror",
        tree_method="hist",
        n_estimators=500,
        n_jobs=1,
        random_state=random_state
    )
    
    xgb_model.fit(Xin, yin, verbose=False)
    forecast = xgb_model.predict(Xout)
    # Get feature importance
    importance = xgb_model.feature_importances_
    
    outputs = {'importance': importance.tolist(),
               'selected_features': features,
               'metric': (root_mean_squared_error([Yout], [forecast]) if Yout is not None else None)
               }
    
    return {'forecast': forecast, 'outputs': outputs}

def train_nn(Xin, yin, params):
    # Split into train/validation
    X_train, X_val, y_train, y_val = train_test_split(Xin, yin, test_size=0.2, shuffle=False)

    X_train_tensor = torch.tensor(X_train, dtype=torch.float32).to(device)
    y_train_tensor = torch.tensor(y_train, dtype=torch.float32).view(-1, 1).to(device)

    X_val_tensor = torch.tensor(X_val, dtype=torch.float32).to(device)
    y_val_tensor = torch.tensor(y_val, dtype=torch.float32).view(-1, 1).to(device)

    class DNN(nn.Module):
        def __init__(self, input_dim, dropout, negative_slope):
            super().__init__()
            self.layers = nn.Sequential(
                nn.Linear(input_dim, 16, bias=True),
                nn.LeakyReLU(negative_slope=negative_slope),
                nn.Dropout(dropout),
                nn.Linear(16, 8, bias=True),
                nn.LeakyReLU(negative_slope=negative_slope),
                nn.Dropout(dropout),
                nn.Linear(8, 4, bias=True),
                nn.LeakyReLU(negative_slope=negative_slope),
                nn.Linear(4, 2, bias=True),
                nn.LeakyReLU(negative_slope=negative_slope),
                nn.Linear(2, 1, bias=True)
            )

        def forward(self, x):
            return self.layers(x)

    model = DNN(input_dim=Xin.shape[1], dropout=params['dropout_rate'], 
                negative_slope=params["negative_slope"]).to(device)
    optimizer = optim.Adam(model.parameters(), lr=params['lr'])
    criterion = nn.MSELoss()

    # Early stopping config
    best_val_loss = float('inf')
    patience = 10
    patience_counter = 0
    
    for epoch in range(params['epochs']):
        model.train()
        optimizer.zero_grad()
        out = model(X_train_tensor)
        loss = criterion(out, y_train_tensor)

        l1 = sum(torch.norm(p, 1) for p in model.parameters())
        l2 = sum(torch.norm(p, 2) for p in model.parameters())
        loss += params['l1_lambda'] * l1 + params['l2_lambda'] * l2

        loss.backward()
        optimizer.step()
        
        # Validation loss
        model.eval()
        with torch.no_grad():
            pred_val = model(X_val_tensor)
            val_loss = criterion(pred_val, y_val_tensor).item()
           
        # Early stopping check
        if val_loss < best_val_loss - 1e-5:  # Tiny margin to avoid noise
            best_val_loss = val_loss
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break

    return model

def tunenn(trial):
    return {
        "dropout_rate": trial.suggest_float("dropout_rate", 0.2, 0.5),
        "lr": trial.suggest_float("lr", 2e-3, 1e-2, log=True),
        "l1_lambda": trial.suggest_float("l1_lambda", 1e-7, 5e-4, log=True),
        "l2_lambda": trial.suggest_float("l2_lambda", 1e-5, 5e-2, log=True),
        "epochs": trial.suggest_int("epochs", 200, 500),
        "negative_slope": trial.suggest_float("negative_slope", 0.01, 0.2)
    }

def runnn(ind, dfs, global_dfs, variable, horizon, model_params, random_state, **kwargs):
    
    prep_data = dataprep(ind, dfs, global_dfs, variable, horizon)
    Xin = prep_data['Xin']
    yin = prep_data['yin']
    Xout = prep_data['Xout']
    Yout = prep_data['Yout']
    features = prep_data['features']

    model = train_nn(
        Xin=Xin,
        yin=yin.to_numpy(),
        params=model_params
    )

    forecast = model(torch.tensor(Xout, dtype=torch.float32).to(device)).detach().cpu().numpy().flatten()

    outputs = {
        'selected_features': features,
        'metric': (root_mean_squared_error([Yout], [forecast]) if Yout is not None else None)
    }

    return {'forecast': forecast, 'outputs': outputs}




def accumulate_model(forecasts):
    # Number of rows in forecasts
    n_rows = forecasts.shape[0]
    
    # Initialize accumulated arrays with NaNs
    acc3 = np.full(n_rows, np.nan)
    acc6 = np.full(n_rows, np.nan)
    acc12 = np.full(n_rows, np.nan)
    
    # Compute acc3
    for i in range(2, n_rows):
        acc3[i] = np.prod(1 + np.diag(forecasts[i-2:i+1, :3])) - 1
    
    # Compute acc6
    for i in range(5, n_rows):
        acc6[i] = np.prod(1 + np.diag(forecasts[i-5:i+1, :6])) - 1
    
    # Compute acc12
    for i in range(11, n_rows):
        acc12[i] = np.prod(1 + np.diag(forecasts[i-11:i+1, :12])) - 1
    
    # Combine forecasts with accumulated values
    forecasts = np.column_stack((forecasts, acc3, acc6, acc12))
    
    # Update column names (assuming the forecasts variable is a DataFrame)
    column_names = [f"t+{i+1}" for i in range(12)] + ["acc3", "acc6", "acc12"]
    
    # Return forecasts as DataFrame with updated column names
    return pd.DataFrame(forecasts, columns=column_names)

