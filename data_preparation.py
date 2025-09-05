import numpy as np
import pandas as pd
from statsmodels.tsa.filters.cf_filter import cffilter
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.ar_model import AutoReg



def ar1_residual_autoreg(series):
    series = series.dropna()
    model = AutoReg(series, lags=1).fit()
    residuals  = model.resid
    # Reindex residuals to full series index, padding with NaN at start
    residuals = residuals.reindex(series.index)
    return residuals

reference_data = 'us_data'

# dummy dates are not added by default see dataprep func
dummy_dates = [
    "2008-11-01",
    "2020-02-01"
]

add_features = True
add_other_countries = True

def dataprep(ind, dfs, global_dfs, variable, horizon, add_dummy=False, univar=False, factonly=False, nofact=False, scale_final_raw_data=True):
    used_countries = [variable]
    return_countries = [variable]
    if add_other_countries:
        used_countries = list(dfs.keys())
        
    final_dfs = {}
    
    for country in used_countries:
        target_country_df = dfs[country].iloc[ind, :].copy()
        reference_df = global_dfs[reference_data].iloc[ind, :].copy()
        
        for unem_df in [target_country_df, reference_df]:
            unem = unem_df['UNEMP'].dropna()
            cyclical, trend = cffilter(unem, low=6, high=96, drift=True)
            unem_df.loc[cyclical.index, 'UNGAP'] = cyclical
            unem_df.drop(columns=['UNEMP'], inplace=True)
            
        country_df = target_country_df - reference_df
        country_df[['IV', 'IS']] = global_dfs['ivs'].iloc[ind, :][[f'IV_{variable}', f'IS_{variable}']]
        country_df = country_df.add_suffix(f'_{country}')
        final_dfs[country] = country_df

    # Merge all on index (column-wise)
    df = pd.concat(final_dfs.values(), axis=1)
    
    global_variables_df = global_dfs['global_variables'].iloc[ind, :].copy()
    global_variables_df = global_variables_df.asfreq('MS')# Specify monthly start frequency

    for var in ['GVOL_t', 'GILL_t', 'GCOR']:
        series = global_variables_df[var]
        residual = ar1_residual_autoreg(series)
        global_variables_df.loc[residual.index, var] = residual
    
    # global_variables_df = global_dfs['global_variables'].iloc[ind, :]
    
    if scale_final_raw_data:
        scaler = StandardScaler()
        # Scale all columns
        df[df.columns] = scaler.fit_transform(df[df.columns])
        
        global_scaler = StandardScaler()
        # Scale all columns
        global_variables_df[global_variables_df.columns] = global_scaler.fit_transform(global_variables_df[global_variables_df.columns])
    
    if add_features:
        original_product_cols = df.columns
        # Nested loop to make a full product
        for col1 in original_product_cols:
            for col2 in global_variables_df.columns:
                df[f'{col1}___{col2}'] = df[col1] * global_variables_df[col2]          
    else:
        for col in global_variables_df.columns:
            df[col] = global_variables_df[col]
        

    df[return_countries] = global_dfs['log_returns'].iloc[ind, :][return_countries]
    feature_matrix = df.copy()
    

    # predict from the Xout index (last value) -> horizon steps (in the range from 1 to 12) into the future
    Yout_index = ind[-1] + horizon
   
    try:   
        Yout = global_dfs['log_returns'].iloc[Yout_index, :][variable]
    except IndexError:
        # If no data available we are predicting a future value
        Yout = None
    
    # Drop any rows with NaNs due to lagging
    feature_matrix = feature_matrix.dropna()

    # Separate features and target
    x = feature_matrix.drop(columns=[variable])
    y = feature_matrix[variable]
    features_used = list(x.columns)
    # to numpy array
    X = x.to_numpy()
    Xin = X[:-horizon, :]
    Xout = X[-1, :].reshape(1, -1)
    yin = y.iloc[-len(Xin):]
    dummy = np.zeros(len(yin))
    
    for dummy_date in dummy_dates:
        if dummy_date in yin.index:
            intervention = yin.index.get_loc(dummy_date)
            dummy[intervention] = 1
            
    if add_dummy:
        Xin = np.hstack([Xin, dummy.reshape(-1, 1)])
        Xout = np.hstack([Xout, [[0]]])

    return {"dummy": dummy, "Xin": Xin, "Xout": Xout, "yin": yin, "Yout": Yout, "scaler": scaler, "features": features_used}
