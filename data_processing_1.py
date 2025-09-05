import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression


#############################################################################
###########################  Exchange Rates  ################################

# %%
# 1month fw rates
fw_rates = pd.read_csv('data/currencies/forward bid ask_.csv', sep=',', encoding='ISO-8859-1')
fw_rates.rename(columns={'Code': 'date'}, inplace=True)
fw_rates = fw_rates.set_index('date')
# use data from 01.06.1990 cause available only from 25 May 1990
fw_rates = fw_rates.iloc[2718:]
fw_rates
#revert some of the rates
fw_rates["TDAUD1M(ER)"] = 1/fw_rates["TDAUD1M(ER)"].astype(float) 
fw_rates["TDEUR1M(ER)"] = 1/fw_rates["TDEUR1M(ER)"].astype(float) 
fw_rates["TDGBP1M(ER)"] = 1/fw_rates["TDGBP1M(ER)"].astype(float) 
fw_rates["TDNZD1M(ER)"] = 1/fw_rates["TDNZD1M(ER)"].astype(float) 
#nicer names
fw_rates.rename(columns={
    'TDCHF1M(ER)': 'CHFUSD 1M',
    'TDCAD1M(ER)': 'CADUSD 1M',
    'TDAUD1M(ER)': 'AUDUSD 1M',
    'TDEUR1M(ER)': 'EURUSD 1M',
    'TDGBP1M(ER)': 'GBPUSD 1M',
    'TDJPY1M(ER)': 'JPYUSD 1M',
    'TDNZD1M(ER)': 'NZDUSD 1M'
}, inplace=True)
# save
fw_rates.to_csv('cleaned_data/forward_rates_.csv', sep=';')  
# spot rates
exchange_rates = pd.read_csv('data/currencies/ExchangeRates.csv', sep=';', decimal=',', encoding='ISO-8859-1')
# drop first 2 rows
exchange_rates = exchange_rates.iloc[2:]
# drop 2 columns
exchange_rates.drop(columns=['01.01.1980', 'Unnamed: 2'], inplace=True)
# set index
exchange_rates = exchange_rates.set_index('Start')
# transpose
exchange_rates = exchange_rates.T
# rename column to date
exchange_rates.rename(columns={'Name': 'date'}, inplace=True)
# set index
exchange_rates = exchange_rates.set_index('date')
# keep only uniquerates
exchange_rates = exchange_rates[['GBP TO USD (BOE) - EXCHANGE RATE', 'NEW ZEALAND $ TO US $ (BBI) - EXCHANGE RATE',
 'AUD TO USD (BOE) - EXCHANGE RATE', 'CANADIAN $ TO US $ (BBI) - EXCHANGE RATE',
 'SWISS FRANC TO US $ (BBI) - EXCHANGE RATE', 'JAPANESE YEN TO US $ (BBI) - EXCHANGE RATE',
 'EUR TO USD (BOE) - EXCHANGE RATE']]
# Rename the columns - mapping - shorter names
exchange_rates.rename(columns={
    'GBP TO USD (BOE) - EXCHANGE RATE': 'GBPUSD',
    'NEW ZEALAND $ TO US $ (BBI) - EXCHANGE RATE': 'NZDUSD',
    'AUD TO USD (BOE) - EXCHANGE RATE': 'AUDUSD',
    'CANADIAN $ TO US $ (BBI) - EXCHANGE RATE': 'CADUSD',
    'SWISS FRANC TO US $ (BBI) - EXCHANGE RATE': 'CHFUSD',
    'JAPANESE YEN TO US $ (BBI) - EXCHANGE RATE': 'JPYUSD',
    'EUR TO USD (BOE) - EXCHANGE RATE': 'EURUSD'
}, inplace=True)
# use data from 01.06.1990
exchange_rates = exchange_rates.iloc[2718:]
# save the final version
exchange_rates.to_csv('cleaned_data/exchange_rates.csv', sep=';')  
#read data
exchange_rates = pd.read_csv('cleaned_data/exchange_rates_.csv', sep=',')
exchange_rates = exchange_rates.set_index('date')
exchange_rates.index = pd.to_datetime(exchange_rates.index, dayfirst=True)

exchange_rates = exchange_rates.apply(pd.to_numeric, errors = "raise")
exchange_rates.sort_index(inplace=True)
exchange_rates_monthly = exchange_rates.resample('ME').last()
# dataframe for log returns
log_returns = pd.DataFrame()
for col in exchange_rates_monthly.columns:
    log_returns[col] = (np.log(exchange_rates_monthly[col]).diff()) * 100
log_returns.to_csv('cleaned_data/log_returns.csv')
#log_returns.to_csv('data/preprocessed_data/log_returns.csv')
#plt.plot(log_returns["GBPUSD"])

# %%
#############################################################################
########################  Processing Variables  #############################
###################### Idiosyncratic volatility #############################
####################### Idiosyncratic skewness ##############################

exchange_rates = pd.read_csv('cleaned_data/exchange_rates_.csv', sep=',')
exchange_rates = exchange_rates.round(4)
fw_rates = pd.read_csv('cleaned_data/forward_rates_.csv', sep=';')
fw_rates = fw_rates.set_index('date')
exchange_rates = exchange_rates.set_index('date')
fw_rates.index = pd.to_datetime(fw_rates.index, dayfirst=True)
exchange_rates.index = pd.to_datetime(exchange_rates.index, dayfirst=True)
# sort
fw_rates.sort_index(inplace=True)
exchange_rates.sort_index(inplace=True)
# to numeric
fw_rates = fw_rates.apply(pd.to_numeric, errors ="raise")
exchange_rates = exchange_rates.apply(pd.to_numeric, errors = "raise")

fw_rates = fw_rates[fw_rates.index < '2025-05-01']
exchange_rates = exchange_rates[exchange_rates.index < '2025-05-01']

currency_pairs = [col for col in exchange_rates.columns]
fw_rates = fw_rates.rename(columns = lambda x: x.replace(" 1M", "")) 

# daily log excess returns
spot_df = exchange_rates.copy()
fwd_df = fw_rates.copy()

# We'll build an aligned DataFrame of excess returns
excess_retuns = pd.DataFrame(index=spot_df.index)

# Save aligned forward rates that are used with the corresponding spot rates for further calculations
aligned_fw_rates = pd.DataFrame(index=spot_df.index)

for col in spot_df.columns:
    spot_col = spot_df[[col]].dropna().reset_index().rename(columns={'date': 'SpotDate', col: 'Spot'})
    fwd_col = fwd_df[[col]].dropna().reset_index().rename(columns={'date': 'FwdQuoteDate', col: 'Forward_1M'})

    # Compute "target quote date" = 1 month before each spot date
    spot_col['TargetFwdQuoteDate'] = spot_col['SpotDate'] - pd.DateOffset(months=1)

    # Sort before merging
    spot_col = spot_col.sort_values('TargetFwdQuoteDate')
    fwd_col = fwd_col.sort_values('FwdQuoteDate')

    # Merge to find the forward rate from 1M ago or earlier
    aligned = pd.merge_asof(
        spot_col,
        fwd_col,
        left_on='TargetFwdQuoteDate',
        right_on='FwdQuoteDate',
        direction='backward'
    )

    # Compute rx
    aligned['rx'] = np.log(aligned['Forward_1M']) - np.log(aligned['Spot'])
    
    # Use SpotDate as index
    aligned_indexed = aligned.set_index('SpotDate')

    # Save to excess_retuns 
    excess_retuns[col] = aligned_indexed['rx']
    # Save to aligned_fw_rates
    aligned_fw_rates[col] = aligned_indexed['Forward_1M']
    
    
# factors calculation
# monthly sorting for HMLFX grouping
monthly_sorted = {}
for month, group in fw_rates.groupby(fw_rates.index.to_period("M")):
    last_day = group.index.max()
    try:
        fwd_vals = np.log(fw_rates.loc[last_day])
        spot_vals = np.log(exchange_rates.loc[last_day])
        fwd_discount = fwd_vals - spot_vals
        sorted_currencies = fwd_discount.sort_values()
        low_group = sorted_currencies.index[:2].tolist()
        high_group = sorted_currencies.index[-2:].tolist()
        monthly_sorted[month] = (low_group, high_group)
    except Exception:
        continue
    
HMLFX = pd.Series(index=excess_retuns.index, dtype="float64")
for date in excess_retuns.index:
    month = date.to_period("M")
    if month in monthly_sorted:
        low, high = monthly_sorted[month]
        if all(ccy in excess_retuns.columns for ccy in low + high):
            try:
                HMLFX.loc[date] = (
                    excess_retuns.loc[date, high].mean() - 
                    excess_retuns.loc[date, low].mean())
            except:
                continue
       
            
HMLFX.name = "HMLFX"
# RX factor cross sectional average return
RX = excess_retuns.mean(axis=1)
RX.name = "RX"

export_factors = pd.concat([RX, HMLFX, excess_retuns.rename(columns = lambda x: f'{x}_RET')], axis=1).dropna()
export_factors.to_csv('cleaned_data/portfolio_factors.csv')

# Initialize output containers
iv_dict = {}
is_dict = {}

# Join returns with factors
returns_with_factors = pd.concat([excess_retuns, RX, HMLFX], axis=1).dropna()

# Iterate over months and currencies
for (month, group) in returns_with_factors.groupby(returns_with_factors.index.to_period("M")):
    residuals_month = {}
    
    for ccy in currency_pairs:
        try:
            if ccy not in group.columns:
                continue

            data = group[[ccy, 'RX', 'HMLFX']].dropna()
            if len(data) < 10:
                continue  # Skip thin months

            X = data[['RX', 'HMLFX']].values
            y = data[ccy].values
            model = LinearRegression().fit(X, y)
            residuals = y - model.predict(X)

            # Compute IV and IS for that month/currency
            Ti = len(residuals)
            IV = np.sqrt(np.mean(residuals ** 2))
            IS = np.sum(residuals ** 3) / ((Ti - 2) * (IV ** 3)) if IV > 0 and Ti > 2 else np.nan

            iv_dict[(month, ccy)] = IV
            is_dict[(month, ccy)] = IS

        except Exception:
            continue

# Convert to DataFrames
iv_df = pd.Series(iv_dict).unstack().add_prefix('IV_')
is_df = pd.Series(is_dict).unstack().add_prefix('IS_')

# Combine
combined_df = pd.concat([iv_df, is_df], axis=1).reset_index().rename(columns={'index': 'Month'})
combined_df["Month"] = combined_df["Month"].dt.to_timestamp()
combined_df = combined_df.set_index('Month')
combined_df.index = pd.to_datetime(combined_df.index)
combined_df = combined_df[(combined_df.index >= '1994-05-01') & (combined_df.index < '2024-12-01')]
combined_df.info()

combined_df.to_csv('cleaned_data/data/idiosyncratic_volatility_skewness.csv')

# %%

bid_ask = pd.read_csv('data/currencies/bid_ask_rates.csv', sep=',', encoding='ISO-8859-1')
bid_ask = bid_ask[["Code", "CADUSD bid", "CADUSD mid", "CADUSD ask", "USDEUR bid", "USDEUR mid", "USDEUR ask", 
                   "CHFUSD bid", "CHFUSD mid", "CHFUSD ask", "USDGBP bid", "USDGBP mid", "USDGBP ask", 
                   "JPYUSD bid", "JPYUSD mid", "JPYUSD ask", "AUDUSD bid", "AUDUSD mid", "AUDUSD ask",
                   "NZDUSD bid", "NZDUSD mid", "NZDUSD ask"]]
#reverse some rates
bid_ask["EURUSD bid"] = 1/bid_ask["USDEUR bid"].astype(float) 
bid_ask["EURUSD mid"] = 1/bid_ask["USDEUR mid"].astype(float) 
bid_ask["EURUSD ask"] = 1/bid_ask["USDEUR ask"].astype(float)
bid_ask.drop(columns=["USDEUR bid", "USDEUR mid", "USDEUR ask"], inplace=True)

# rename column to date
bid_ask.rename(columns={'Code': 'date'}, inplace=True)
# set index
bid_ask = bid_ask.set_index('date')
bid_ask.index = pd.to_datetime(bid_ask.index, dayfirst=True)
bid_ask.sort_index(inplace=True)
# from same date as other rates
bid_ask = bid_ask.iloc[2718:]

# Extract bid and ask columns
ask_cols = bid_ask.filter(like='ask')
ask_cols = ask_cols.rename(columns = lambda x: x.replace(" ask", "")) 
bid_cols = bid_ask.filter(like='bid')
bid_cols = bid_cols.rename(columns = lambda x: x.replace(" bid", "")) 
# Check if there are any 'mid' columns
mid_cols = bid_ask.filter(like='mid')
mid_cols = mid_cols.rename(columns = lambda x: x.replace(" mid", "")) 

if not mid_cols.empty:
    spread = ((ask_cols - bid_cols) / mid_cols)* 100
else:
    # Use average of bid and ask as proxy for mid
    spread = ((ask_cols - bid_cols) / ((ask_cols + bid_cols) / 2)) *100

# Daily cross-sectional average
daily_cross_avg = spread.mean(axis=1)

# Monthly average
global_fx_illiq = daily_cross_avg.resample('ME').mean()
global_fx_illiq.name = "GILL_t"

### Global FX volatility (GVOLt). Following Menkhoff et al. (2012a)
df = pd.read_csv("cleaned_data/exchange_rates_.csv", sep=",")
df['date'] = pd.to_datetime(df['date'], format='%d.%m.%Y')
df.set_index('date', inplace=True)
df = df.sort_index()
df = df[df.index < '2025-05-01']

#daily log returns 
log_returns = np.log(df / df.shift(1)).dropna()

#absolute log returns
abs_log_returns = log_returns.abs()

# daily cross-sectional average of absolute returns
daily_cross_avg = abs_log_returns.mean(axis=1, skipna=True)

# to monthly (GVOL)
vol_monthly = daily_cross_avg.resample('ME').mean()
vol_monthly.name = "GVOL_t"


# GCOR Similarly to Mueller, Stathopoulos, and Vedolin (2017),
#measure global FX correlation as the average of the realized correlations 
#for all currency pairs computed using daily log currency excess returns for the month.

def compute_monthly_gcor(excess_returns_df):
    """
    Computes monthly global FX correlation (GCORt) from a DataFrame of daily excess returns.

    Parameters:
    - excess_returns_df: DataFrame with datetime index and currency pairs as columns.

    Returns:
    - Series with monthly GCOR values.
    """
    # Ensure datetime index is sorted and proper
    excess_returns_df = excess_returns_df.sort_index()
    excess_returns_df.index = pd.to_datetime(excess_returns_df.index)

    gcor_monthly = {}

    # Group by month
    for month, df_month in excess_returns_df.groupby(pd.Grouper(freq='ME')):
        # Drop any currencies with too many missing values
        df_month_clean = df_month.dropna(axis=1, thresh=int(0.75 * len(df_month)))
        df_month_clean = df_month_clean.dropna()  # Drop rows with any NaNs

        if df_month_clean.shape[1] < 2 or df_month_clean.shape[0] < 5:
            continue  # skip months with insufficient data

        # Compute correlation matrix
        corr_matrix = df_month_clean.corr()

        # Get upper triangle values excluding diagonal
        upper_tri_values = corr_matrix.where(
            np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
        ).stack()

        # Average of off-diagonal correlations
        gcor_monthly[month] = upper_tri_values.mean()

    return pd.Series(gcor_monthly, name='GCOR')


gcor_monthly = compute_monthly_gcor(excess_retuns)
gcor_monthly.index.name = 'date'


# %%
#############################################################################
####################  Processing Global Variables  ##########################

# global variables

# Monetary policy uncertainty based on on coverage frequencies in ten major US newspapers
# https://www.policyuncertainty.com/monetary.html

mpu = pd.read_csv("data/US_MPU_Monthly.csv")
mpu = mpu[:-1] #drop last row
#merge year and month nicely
mpu['date'] = pd.to_datetime(mpu[['Year', 'Month']].assign(day=1))
#shorter name
mpu['MPU10'] = mpu['BBD MPU Index Based on 10 Major Papers']
#only keep mpu10
mpu = mpu[["date", "MPU10"]]

# economic policy uncertainty index based on coverage frequencies in ten major US newspapers
# https://www.policyuncertainty.com/us_monthly.html

epu = pd.read_csv("data/US_Policy_Uncertainty_Data/MainIndex.csv")
epu = epu[:-1] #drop last row
#merge year and month nicely
epu['date'] = pd.to_datetime(epu[['Year', 'Month']].assign(day=1))
#shorter name
epu['EPU10'] = epu['News_Based_Policy_Uncert_Index']
#only keep mpu10
epu = epu[["date", "EPU10"]]

# geopolitical risk index based on newspaper coverage.
# https://www.matteoiacoviello.com/gpr.htm

gpr = pd.read_csv("data/GPR_monthly.csv")
# proper date
gpr['date'] = pd.to_datetime(gpr['month'], format="%m/%d/%y")

# keep only gpr
gpr = gpr[["date", "GPR"]]

df_combined = pd.merge(mpu, epu, on='date', how='outer')
df_combined = pd.merge(df_combined, gpr, on='date', how='outer')

df_combined = df_combined.set_index('date')
df_combined.index = pd.to_datetime(df_combined.index, dayfirst=True)
df_combined = df_combined[df_combined.index >= '1990-06-01']

df_combined_calculated = pd.merge(vol_monthly, global_fx_illiq, on='date', how='outer')
df_combined_calculated = pd.merge(df_combined_calculated , gcor_monthly, on='date', how='outer')
df_combined_calculated.index = pd.to_datetime(df_combined_calculated.index, dayfirst=True).to_period('M').to_timestamp()
df_combined_calculated = df_combined_calculated[df_combined_calculated.index < '2025-05-01']


df_combined = pd.merge(df_combined, df_combined_calculated, on='date', how='outer')
#df_combined.to_csv('data/preprocessed_data/global_variables.csv')
df_combined.to_csv('cleaned_data/global_variables.csv')





