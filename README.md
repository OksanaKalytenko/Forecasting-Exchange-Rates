# Forecasting-Exchange-Rates
Forecasting Exchange Rates: The Benefits of Machine Learning Methods (python code)


This repository contains a set of scripts for running, evaluating, and interpreting exchange rate forecasting models.  
The workflow is designed around rolling window forecasts, model tuning, and performance evaluation.

## Repository Structure

- **`run_model_multiprocessing.py`**  
  Uses multiprocessing to run forecasting models of different horizons in parallel, distributing the workload across multiple processors for faster execution.  
  - Configures the models and rolling window parameters.  
  - Handles data distribution through shared memory.  
  - Applies the rolling window framework.  
  - Stores generated forecasts for later analysis.  
  - Reports progress.  

- **`rolling_window.py`**  
  Applies forecasting models using the rolling window framework.  
  - Takes the given horizon from `run_model_multiprocessing.py`.  
  - Calls data preparation functions from `data_preparation.py` using rolling window slices.  
  - Performs cross-validation inside rolling_window function.
  - Defines the objective function for tuning with Optuna.  
  - Defines all models and their parameter ranges for tuning.  

- **`data_preparation.py`**  
  Prepares the input data for modeling.  
  - Takes indexed slices of data.  
  - Calculates predictors and their combinations.  
  - Applies preprocessing and scaling steps.  

- **`forecast_combinations.py`**  
  Combines forecasts from different models to generate ensemble/model combination results.  

- **`validation.py`**  
  Evaluates the forecasting accuracy of models.  
  - Calculates MSPE.  
  - Evaluates performance over rolling windows.  
  - Generates visualisations for comparison.  

- **`model_interpretation.py`**  
  Creates visualisations to interpret model behaviour over time.  

- **`variable_importance.py`**  
  Generates Elastic Net (ENet) coefficient plots to analyse variable importance.  

- **`no_change_benchmark.py`**  
  Calculates the no-change benchmark forecast for comparison.  

- **`data_processing_1.py`**  
  Preprocesses and cleans raw datasets into a unified format for consistent model input.  

- **`data_processing_2.py`**  
  Combines prepared files into datasets for global and country-level analysis.  
  - Calculates log returns of exchange rates.
 
## Requirements

- Python 3.10.4

### Python Packages
- matplotlib==3.10.1
- numpy==2.2.4
- pandas==2.2.3
- optuna==4.3.0
- scikit-learn==1.6.1
- statsmodels==0.14.4
- torch==2.7.1
- tqdm==4.67.1
- xgboost==3.0.2

You can install all dependencies with:

```bash
pip install -r requirements.txt
```
