import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

# 1. Prepare the dataset based on your provided figures
data = {
    'Year': [2021, 2022, 2023, 2024, 2025],
    'Cost_of_Revenue': [1486000, 4812000, 8830000, 13955000, 20210000],
    'Sales_Marketing': [2120000, 8010000, 13920000, 20780000, 28900000],
    'Product_Engineering': [1220000, 2820000, 4910000, 6830000, 9100000],
    'GA_Expenses': [510000, 1030000, 1980000, 3220000, 4700000],
    'Active_Customers': [14240, 29711, 44877, 59583, 74331],
    'Churn_Customers': [1768, 4572, 7425, 11098, 15876],
    'ARPU': [497, 771, 855, 901, 926],
    'Net_Profit': [1738778, 6246135, 8750369, 8888766, 5933330]
}

df = pd.DataFrame(data)

# 2. Define Features (X) and Target (y)
# We exclude 'Year' to focus on operational drivers
X = df.drop(columns=['Year', 'Net_Profit'])
y = df['Net_Profit']

# 3. Standardize the features
# Crucial step: This allows us to compare coefficients of different scales (e.g., ARPU vs Expenses)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 4. Train the Linear Regression Model
model = LinearRegression()
model.fit(X_scaled, y)

# 5. Extract and Sort Weights (Coefficients)
importance = pd.DataFrame({
    'Metric': X.columns,
    'Weight': model.coef_
}).sort_values(by='Weight', ascending=False)

print("--- Feature Importance (Standardized Weights) ---")
print(importance)

# 6. Visualization
plt.figure(figsize=(10, 6))
plt.barh(importance['Metric'], importance['Weight'], color=['green' if x > 0 else 'red' for x in importance['Weight']])
plt.xlabel('Impact on Net Profit (Standardized Coefficient)')
plt.title('Critical Weights Influencing Net Profit')
plt.grid(axis='x', linestyle='--', alpha=0.7)
plt.show()