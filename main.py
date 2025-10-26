import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

# Generate synthetic data
np.random.seed(42)
dates = pd.date_range(start='2020-01-01', end='2023-12-31', freq='D')
bed_occupancy = np.random.randint(50, 150, size=len(dates)) + np.sin(np.linspace(0, 10*np.pi, len(dates)))*30
flu_outbreak = np.zeros(len(dates))
flu_outbreak[(dates.month == 1) | (dates.month == 2)] = np.random.randint(0, 20, size=sum((dates.month == 1) | (dates.month == 2)))
flu_outbreak[(dates.month == 11) | (dates.month == 12)] = np.random.randint(0, 20, size=sum((dates.month == 11) | (dates.month == 12)))

data = pd.DataFrame({'date': dates, 'bed_occupancy': bed_occupancy, 'flu_outbreak': flu_outbreak})
data = data.set_index('date')

# Split data into training and testing sets
train_data, test_data = train_test_split(data, test_size=0.2, shuffle=False)

# Define and fit the SARIMAX model
# SARIMAX(p, d, q)(P, D, Q, s)
# p: order of autoregressive (AR) terms
# d: degree of differencing
# q: order of moving average (MA) terms
# P: seasonal AR order
# D: seasonal difference order
# Q: seasonal MA order
# s: seasonal period

try:
    model = SARIMAX(train_data['bed_occupancy'], exog=train_data['flu_outbreak'], order=(5, 1, 0), seasonal_order=(1, 1, 0, 365//7)) # Weekly seasonality approximated
    model_fit = model.fit(disp=False) # Suppress convergence output
except Exception as e:
    print(f"Model fitting failed: {e}")
    exit()

# Make predictions on the test set
predictions = model_fit.predict(start=len(train_data), end=len(data)-1, exog=test_data['flu_outbreak'])

# Evaluate the model
rmse = np.sqrt(mean_squared_error(test_data['bed_occupancy'], predictions))
print(f'Root Mean Squared Error: {rmse}')

# Plot the results
plt.figure(figsize=(12, 6))
plt.plot(train_data['bed_occupancy'], label='Training Data')
plt.plot(test_data['bed_occupancy'], label='Test Data', color='orange')
plt.plot(predictions, label='Predictions', color='green')
plt.xlabel('Date')
plt.ylabel('Bed Occupancy')
plt.title('Hospital Bed Occupancy Forecasting')
plt.legend()
plt.show()

# Future forecasting (example for next 30 days)
future_dates = pd.date_range(start=data.index[-1] + pd.Timedelta(days=1), end=data.index[-1] + pd.Timedelta(days=30), freq='D')
future_flu_outbreak = np.zeros(30) # Assuming no flu outbreak in the next 30 days

try:
    future_predictions = model_fit.get_forecast(steps=30, exog=future_flu_outbreak).predicted_mean
except Exception as e:
    print(f"Forecasting failed: {e}")
    future_predictions = np.zeros(30)

plt.figure(figsize=(12, 6))
plt.plot(data['bed_occupancy'], label='Historical Data')
plt.plot(future_dates, future_predictions, label='Future Predictions', color='red')
plt.xlabel('Date')
plt.ylabel('Bed Occupancy')
plt.title('Hospital Bed Occupancy Future Forecasting')
plt.legend()
plt.show()