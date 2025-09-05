import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt



def expanding_standardize(df):
    means = df.expanding().mean()
    stds = df.expanding().std()
    return (df - means) / stds


# constant values that are needed
# Define the directory containing files
data_dir = "final_data/"
us_placeholder = "US"
placeholder = "GBPUSD"

# exchange rate and log returns
exchange_rates = pd.read_csv('cleaned_data/exchange_rates_.csv', sep=',', index_col = "date")  
# Ensure 'date' is the index and is datetime
exchange_rates.index = pd.to_datetime(exchange_rates.index, dayfirst=True)
# Resample to end-of-month values
exchange_rates = exchange_rates.resample('ME').last()
exchange_rates

#log returns
log_returns = pd.read_csv('cleaned_data/log_returns.csv', sep=',', index_col = "date")  
log_returns.index = pd.to_datetime(log_returns.index, dayfirst=True).to_period('M').to_timestamp()
log_returns = log_returns[(log_returns.index >= '1993-06-01') & (log_returns.index < '2025-01-01')]
log_returns

plt.plot(log_returns["GBPUSD"])

# idiosyncratic
is_iv = pd.read_csv('cleaned_data/idiosyncratic_volatility_skewness.csv')
is_iv.rename(columns={'Month': 'date'}, inplace=True)
is_iv = is_iv.set_index('date')
is_iv.index = pd.to_datetime(is_iv.index, dayfirst=True).to_period('M').to_timestamp()
# global variables
global_variables = pd.read_csv('cleaned_data/global_variables.csv')
global_variables = global_variables.set_index('date')
global_variables.index = pd.to_datetime(global_variables.index)
global_variables = global_variables[(global_variables.index >= '1993-06-01') & (global_variables.index < '2025-01-01')]
# us data
us_df = pd.read_csv(os.path.join(data_dir, f"{us_placeholder}/data.csv"), sep= ";", index_col=0)
us_df = us_df.set_index('date')
us_df.index = pd.to_datetime(us_df.index)

# uk data
uk_df = pd.read_csv(os.path.join(data_dir, f"{placeholder}/data.csv"), sep= ";", index_col=0)
uk_df = uk_df.set_index('date')
uk_df.index = pd.to_datetime(uk_df.index)

df = (uk_df - us_df).round(4)
df[f"{placeholder}_IS"] = is_iv[f"{placeholder}_IS"]
df[f"{placeholder}_IV"] = is_iv[f"{placeholder}_IV"]

df = df[(df.index >= '1993-06-01') & (df.index < '2025-01-01')]
df.index = pd.to_datetime(df.index)
final = pd.merge(df, global_variables, on = "date")
final.sort_index(inplace=True)
final = expanding_standardize(final)
final[f"{placeholder}"] = log_returns[f"{placeholder}"]

final = final[(final.index >= '1993-08-01') & (final.index < '2025-01-01')]

final.to_csv(f'final_data/{placeholder}/final_data.csv')


global_variables = pd.read_csv('cleaned_data/global_variables.csv')
global_variables = global_variables.set_index('date')
global_variables = global_variables[(global_variables.index >= '1993-06-01') & (global_variables.index < '2025-01-01')]

# exchange rate and log returns
exchange_rates = pd.read_csv('cleaned_data/exchange_rates_.csv', sep=',', index_col = "date")  
# Ensure 'date' is the index and is datetime
exchange_rates.index = pd.to_datetime(exchange_rates.index, dayfirst=True)
# Resample to end-of-month values
exchange_rates = exchange_rates.resample('ME').last()
# dataframe for log returns
log_returns = pd.DataFrame()

for col in exchange_rates.columns:
    log_returns[col] = np.log(exchange_rates[col]).diff()
    
log_returns.to_csv('cleaned_data/log_returns.csv')
log_returns.to_csv('data/preprocessed_data/log_returns.csv')
log_returns.index = pd.to_datetime(log_returns.index, dayfirst=True).to_period('M').to_timestamp()
log_returns = log_returns[(log_returns.index >= '1993-06-01') & (log_returns.index < '2025-01-01')]


df = df[(df.index >= '1993-06-01') & (df.index < '2025-01-01')]

# save
#df.to_csv('cleaned_data/GBPUSD/full_uk.csv')
#df.to_csv('data/preprocessed_data/full_uk.csv')

global_df = expanding_standardize(global_variables)
global_df.index = pd.to_datetime(global_df.index)

df_std = expanding_standardize(df)
df_std.index = pd.to_datetime(df_std.index)

final = pd.merge(df_std, global_df, on= "date")
final.sort_index(inplace=True)
final = final[(final.index >= '1993-08-01') & (final.index < '2025-01-01')]
final["GBPUSD"] = log_returns["GBPUSD"]
final.to_csv('cleaned_data/GBPUSD/full_uk.csv')

