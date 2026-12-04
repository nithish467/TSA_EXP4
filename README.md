# Ex.No:04   FIT ARMA MODEL FOR TIME SERIES
# Date: 05/11/2026



### AIM:
To implement ARMA model in python.

### DATASET:
Tesla Vehicle Sales Performance

### ALGORITHM:
1. Import necessary libraries.
2. Set up matplotlib settings for figure size.
3. Define an ARMA(1,1) process with coefficients ar1 and ma1, and generate a sample of 1000

data points using the ArmaProcess class. Plot the generated time series and set the title and x-
axis limits.

4. Display the autocorrelation and partial autocorrelation plots for the ARMA(1,1) process using
plot_acf and plot_pacf.
5. Define an ARMA(2,2) process with coefficients ar2 and ma2, and generate a sample of 10000

data points using the ArmaProcess class. Plot the generated time series and set the title and x-
axis limits.

6. Display the autocorrelation and partial autocorrelation plots for the ARMA(2,2) process using
plot_acf and plot_pacf.
### PROGRAM:

```
# STEP 1: Import necessary libraries

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from google.colab import files

from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.arima_process import ArmaProcess
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf


# STEP 2: Upload Tesla dataset

uploaded = files.upload()

filename = next(iter(uploaded))

data = pd.read_csv(filename)

print("Dataset loaded successfully!")
print(data.head())


# STEP 3: Convert order_date into datetime format

data['order_date'] = pd.to_datetime(
    data['order_date'], errors='coerce'
)

data['units_sold'] = pd.to_numeric(
    data['units_sold'], errors='coerce'
)

data = data.dropna(
    subset=['order_date', 'units_sold']
)


# STEP 4: Aggregate daily vehicle sales

daily_sales = data.groupby('order_date')['units_sold'].sum()

daily_sales = daily_sales.asfreq('D', fill_value=0)

X = daily_sales

plt.rcParams['figure.figsize'] = [12, 6]


# STEP 5: Plot original Tesla vehicle sales data

plt.plot(X)
plt.title('Original Tesla Vehicle Sales Data')
plt.xlabel('Date')
plt.ylabel('Daily Units Sold')
plt.show()


# STEP 6: Convert data into stationary series

stationary_data = X.diff().dropna()

plt.plot(stationary_data)
plt.title('Stationary Tesla Vehicle Sales Data')
plt.xlabel('Date')
plt.ylabel('Differenced Units Sold')
plt.show()


# STEP 7: Plot ACF and PACF of original stationary data

fig, axes = plt.subplots(2, 1, figsize=(12, 8))

plot_acf(stationary_data, lags=40, ax=axes[0])
axes[0].set_title('Original Data ACF')

plot_pacf(stationary_data, lags=40, ax=axes[1])
axes[1].set_title('Original Data PACF')

plt.tight_layout()
plt.show()


# STEP 8: Fit ARMA(1,1) model

arma11_model = ARIMA(
    stationary_data,
    order=(1, 0, 1)
).fit()

print("ARMA(1,1) Model Summary")
print(arma11_model.summary())


# Extract AR and MA coefficients

params11 = dict(zip(
    arma11_model.param_names,
    arma11_model.params
))

phi1_arma11 = params11['ar.L1']
theta1_arma11 = params11['ma.L1']

ar1 = np.array([1, -phi1_arma11])
ma1 = np.array([1, theta1_arma11])


# STEP 9: Simulate ARMA(1,1) process

np.random.seed(42)

ARMA_1 = ArmaProcess(
    ar1, ma1
).generate_sample(nsample=1000)

plt.figure(figsize=(12, 6))
plt.plot(ARMA_1)

plt.title('Simulated ARMA(1,1) Process')
plt.xlabel('Time')
plt.ylabel('Values')
plt.xlim([0, 500])

plt.show()


# Plot ACF and PACF for ARMA(1,1)

fig, axes = plt.subplots(2, 1, figsize=(12, 8))

plot_acf(ARMA_1, lags=40, ax=axes[0])
axes[0].set_title('Autocorrelation - ARMA(1,1)')

plot_pacf(ARMA_1, lags=40, ax=axes[1])
axes[1].set_title('Partial Autocorrelation - ARMA(1,1)')

plt.tight_layout()
plt.show()


# STEP 10: Fit ARMA(2,2) model

arma22_model = ARIMA(
    stationary_data,
    order=(2, 0, 2)
).fit()

print("ARMA(2,2) Model Summary")
print(arma22_model.summary())


# Extract AR and MA coefficients

params22 = dict(zip(
    arma22_model.param_names,
    arma22_model.params
))

phi1_arma22 = params22['ar.L1']
phi2_arma22 = params22['ar.L2']

theta1_arma22 = params22['ma.L1']
theta2_arma22 = params22['ma.L2']


ar2 = np.array([
    1,
    -phi1_arma22,
    -phi2_arma22
])

ma2 = np.array([
    1,
    theta1_arma22,
    theta2_arma22
])


# STEP 11: Simulate ARMA(2,2) process

ARMA_2 = ArmaProcess(
    ar2, ma2
).generate_sample(nsample=10000)

plt.figure(figsize=(12, 6))
plt.plot(ARMA_2)

plt.title('Simulated ARMA(2,2) Process')
plt.xlabel('Time')
plt.ylabel('Values')
plt.xlim([0, 500])

plt.show()


# Plot ACF and PACF for ARMA(2,2)

fig, axes = plt.subplots(2, 1, figsize=(12, 8))

plot_acf(ARMA_2, lags=40, ax=axes[0])
axes[0].set_title('Autocorrelation - ARMA(2,2)')

plot_pacf(ARMA_2, lags=40, ax=axes[1])
axes[1].set_title('Partial Autocorrelation - ARMA(2,2)')

plt.tight_layout()
plt.show()


# STEP 12: Display final result

print("ARMA(1,1) and ARMA(2,2) models fitted successfully!")
print("Tesla Vehicle Sales Time Series Analysis Completed.")



```
OUTPUT:

Original Tesla Vehicle Sales Data:

<img width="658" height="360" alt="image" src="https://github.com/user-attachments/assets/eabd13cb-1622-4c73-9679-757940c68ffe" />


Stationary Tesla Vehicle Sales Data:

<img width="659" height="367" alt="image" src="https://github.com/user-attachments/assets/666aec9e-e70d-4617-a747-dd3a2dd8ba43" />

Original Data AFC:

<img width="660" height="229" alt="image" src="https://github.com/user-attachments/assets/44743363-1510-4bf5-9cb1-5234b19c2bda" />

Original Data PACF:

<img width="661" height="219" alt="image" src="https://github.com/user-attachments/assets/d17ac006-514f-4ace-9c53-1e6001333fef" />


SIMULATED ARMA(1,1) PROCESS:

<img width="664" height="356" alt="image" src="https://github.com/user-attachments/assets/7bc74025-e8c0-434e-82df-31a23720f061" />


Partial Autocorrelation

<img width="658" height="222" alt="image" src="https://github.com/user-attachments/assets/fb84da9f-754e-4dec-92d6-d55d2fc9f5fe" />

Autocorrelation

<img width="658" height="228" alt="image" src="https://github.com/user-attachments/assets/4bb2e6b1-b73b-4122-9ebf-d27cee16ca1e" />



SIMULATED ARMA(2,2) PROCESS:

<img width="655" height="356" alt="image" src="https://github.com/user-attachments/assets/f3ca9c87-1847-4a99-873c-bff15d5a9ef7" />


Partial Autocorrelation

<img width="657" height="217" alt="image" src="https://github.com/user-attachments/assets/0371137d-9744-4d15-9d7e-cb6a358babe0" />


Autocorrelation

<img width="660" height="222" alt="image" src="https://github.com/user-attachments/assets/2fdc4806-65e9-4d29-8aa9-8bea1ea6d000" />


RESULT:

Thus, the Python program to fit ARMA(1,1) and ARMA(2,2) models using the Tesla Vehicle Sales Performance dataset was successfully implemented in Google Colab. The time series, autocorrelation, and partial autocorrelation plots were generated successfully.
