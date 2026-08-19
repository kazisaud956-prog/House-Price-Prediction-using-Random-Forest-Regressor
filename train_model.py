import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# 1. Load Data
df = pd.read_csv('housing_dataset.csv')
X = df.drop(columns=['Price_USD'])
y = df['Price_USD']

# 2. Train / Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 3. Model Training
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 4. Evaluation Metrics
y_pred = model.predict(X_test)
r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print("=" * 50)
print("📊 HOUSE PRICE MODEL PERFORMANCE")
print("=" * 50)
print(f"R² Score              : {r2:.4f}")
print(f"Mean Absolute Error   : ${mae:,.2f}")
print(f"Root Mean Sq. Error   : ${rmse:,.2f}\n")

# 5. Feature Importance Plot
importances = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=True)

plt.figure(figsize=(7, 4.5))
importances.plot(kind='barh', color='#f97316')
plt.title('Random Forest Feature Importance', fontsize=12, fontweight='bold')
plt.xlabel('Relative Importance')
plt.tight_layout()
plt.savefig('feature_importance.png', dpi=300)
print("📈 Feature importance plot saved as 'feature_importance.png'")
plt.show() 