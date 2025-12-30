
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX
import matplotlib.pyplot as plt

# Load data
df = pd.read_csv("salesmonthly.csv")

# Convert date
df['datum'] = pd.to_datetime(df['datum'])

# Set date as index
df.set_index('datum', inplace=True)

df.head()

category = 'N02BE'
ts = df[category]


model = SARIMAX(
    ts,
    order=(1,1,1),
    seasonal_order=(1,1,1,12),
    enforce_stationarity=False,
    enforce_invertibility=False
)

results = model.fit(disp=False)

target_year = int(input("Enter the year:"))
target_month = int(input("Enter the month:"))

target_date = pd.Timestamp(year=target_year, month=target_month, day=1)

# Number of months to forecast ahead
months_ahead = (target_year - ts.index[-1].year) * 12 + (target_month - ts.index[-1].month)

forecast = results.get_forecast(steps=months_ahead)
prediction = forecast.predicted_mean.iloc[-1]

print(f"Predicted {category} sales for {target_year}-{target_month}: {prediction:.2f}")


conf_int = forecast.conf_int().iloc[-1]

print(f"Lower bound: {conf_int[0]:.2f}")
print(f"Upper bound: {conf_int[1]:.2f}")


forecast_index = pd.date_range(
    start=ts.index[-1] + pd.offsets.MonthEnd(1),
    periods=months_ahead,
    freq='M'
)

plt.figure()
plt.plot(ts, label='Historical')
plt.plot(forecast_index, forecast.predicted_mean, label='Forecast')
plt.axvline(target_date, linestyle='--')
plt.legend()
plt.title(f'{category} Monthly Sales Forecast')
plt.show()

