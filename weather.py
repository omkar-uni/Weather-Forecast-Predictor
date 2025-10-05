import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

data = {
    'Date': pd.date_range(start='2025-01-01', periods=30, freq='D'),
    'Temperature': [15, 16, 14, 15, 17, 18, 16, 17, 19, 20,
                    18, 17, 16, 15, 16, 17, 19, 20, 21, 20,
                    19, 18, 17, 16, 15, 16, 17, 18, 19, 20]
}

df = pd.DataFrame(data)

df['Day'] = (df['Date'] - df['Date'].min()).dt.days


df['Prev_Temp'] = df['Temperature'].shift(1)
df = df.dropna()  


X = df[['Day', 'Prev_Temp']]
y = df['Temperature']


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


model = LinearRegression()
model.fit(X_train, y_train)


y_pred = model.predict(X_test)


mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print(f"Mean Squared Error: {mse:.2f}")
print(f"R^2 Score: {r2:.2f}")

plt.figure(figsize=(10,5))
plt.scatter(df['Day'], df['Temperature'], color='blue', label='Actual Temperature')
plt.plot(df['Day'], model.predict(df[['Day','Prev_Temp']]), color='red', linewidth=2, label='Predicted Temperature')
plt.xlabel('Day')
plt.ylabel('Temperature (°C)')
plt.title('Weather Forecast Predictor (Improved)')
plt.legend()
plt.show()
