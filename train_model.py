import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
import joblib
import os

# 1. Define the Schema & Generate Synthetic Data
def generate_data(n_samples=5000):
    np.random.seed(42)
    
    # Features based on Kaggle dataset schema
    distances = np.random.randint(50, 2000, n_samples)  # Distance in km
    weather_conditions = np.random.choice(['Clear', 'Rainy', 'Foggy'], n_samples, p=[0.6, 0.25, 0.15])
    days_of_week = np.random.choice(['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday'], n_samples)
    times_of_day = np.random.choice(['Morning', 'Afternoon', 'Evening', 'Night'], n_samples)
    train_types = np.random.choice(['Express', 'Superfast', 'Local'], n_samples, p=[0.4, 0.4, 0.2])
    congestion_levels = np.random.choice(['Low', 'Medium', 'High'], n_samples, p=[0.4, 0.35, 0.25])

    # Generate delays based on simple logic (synthetic correlation)
    delays = []
    for i in range(n_samples):
        base_delay = 5  # Minimum average delay
        
        # Distance factor: longer trips -> more chance of slight delay
        base_delay += (distances[i] / 500) * 2 
        
        # Weather factor
        if weather_conditions[i] == 'Rainy':
            base_delay += np.random.randint(10, 40)
        elif weather_conditions[i] == 'Foggy':
            base_delay += np.random.randint(20, 60)
            
        # Time/Congestion factor
        if congestion_levels[i] == 'High':
            base_delay += np.random.randint(15, 45)
        elif congestion_levels[i] == 'Medium':
            base_delay += np.random.randint(5, 20)
            
        # Train type factor (Locals might get deprioritized)
        if train_types[i] == 'Local':
            base_delay += np.random.randint(5, 25)

        # Random noise
        base_delay += np.random.randint(-5, 15) 
        
        # Ensure no negative delays
        delays.append(max(0, int(base_delay)))

    # Create DataFrame
    df = pd.DataFrame({
        'Distance': distances,
        'Weather': weather_conditions,
        'Day': days_of_week,
        'Time_of_Day': times_of_day,
        'Train_Type': train_types,
        'Congestion': congestion_levels,
        'Delay': delays
    })
    
    return df

print("Generating synthetic dataset...")
df = generate_data()
df.to_csv("train_delay_dataset.csv", index=False)
print("Dataset saved to train_delay_dataset.csv")

# 2. Preprocessing
print("Preprocessing data...")
le_weather = LabelEncoder()
le_day = LabelEncoder()
le_time = LabelEncoder()
le_train_type = LabelEncoder()
le_congestion = LabelEncoder()

df['Weather'] = le_weather.fit_transform(df['Weather'])
df['Day'] = le_day.fit_transform(df['Day'])
df['Time_of_Day'] = le_time.fit_transform(df['Time_of_Day'])
df['Train_Type'] = le_train_type.fit_transform(df['Train_Type'])
df['Congestion'] = le_congestion.fit_transform(df['Congestion'])

# Features and Target
X = df.drop('Delay', axis=1)
y = df['Delay']

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. Model Training
print("Training Random Forest Regressor...")
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Accuracy
score = model.score(X_test, y_test)
print(f"Model R^2 Score: {score:.4f}")

# 4. Save Model & Encoders
print("Saving model and encoders...")
joblib.dump(model, 'model.joblib')
joblib.dump({
    'weather': le_weather,
    'day': le_day,
    'time': le_time,
    'train_type': le_train_type,
    'congestion': le_congestion
}, 'encoders.joblib')

print("Done! Files 'model.joblib' and 'encoders.joblib' created.")
