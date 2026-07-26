import joblib
import pandas as pd

# Load the trained model
model = joblib.load("models/decision_tree_model.pkl")

print("Model loaded successfully.")

# New house to predict
new_house = pd.DataFrame([
    {
        "price": 420000,
        "bedrooms": 3,
        "bathrooms": 2,
        "distance_from_city_center": 5,
        "garage": 1,
        "year_built": 2018,
        "floors": 2
    }
])

prediction = model.predict(new_house)

print("\nPrediction:")
print(prediction[0])