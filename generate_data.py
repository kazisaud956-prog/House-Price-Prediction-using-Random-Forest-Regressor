import numpy as np
import pandas as pd

np.random.seed(42)
n_samples = 400

square_feet = np.random.uniform(800, 4500, n_samples)
bedrooms = np.random.randint(1, 6, n_samples)
bathrooms = np.random.randint(1, 5, n_samples)
age_years = np.random.uniform(0, 40, n_samples)
distance_city_km = np.random.uniform(1.0, 25.0, n_samples)

# Calculate Price in thousands ($k)
price = (
    50 + 
    (square_feet * 0.18) + 
    (bedrooms * 15) + 
    (bathrooms * 25) - 
    (age_years * 1.8) - 
    (distance_city_km * 4.5) + 
    np.random.normal(0, 25, n_samples)
)

df = pd.DataFrame({
    'Square_Feet': np.round(square_feet, 0),
    'Bedrooms': bedrooms,
    'Bathrooms': bathrooms,
    'Age_Years': np.round(age_years, 1),
    'Distance_City_Km': np.round(distance_city_km, 1),
    'Price_USD': np.round(price * 1000, 2)
})

df.to_csv('housing_dataset.csv', index=False)
print("✅ 'housing_dataset.csv' generated successfully with 400 records!")