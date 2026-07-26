import os

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree


# Sample dataset
data = {
    "price": [
        300000,
        250000,
        450000,
        500000,
        280000,
        600000,
        320000,
        700000,
        350000,
        480000,
    ],
    "bedrooms": [3, 2, 4, 5, 2, 5, 3, 6, 3, 4],
    "bathrooms": [2, 1, 3, 4, 2, 4, 2, 5, 2, 3],
    "distance_from_city_center": [5, 18, 4, 2, 20, 3, 12, 1, 10, 6],
    "garage": [
        "Yes",
        "No",
        "Yes",
        "Yes",
        "No",
        "Yes",
        "Yes",
        "Yes",
        "No",
        "Yes",
    ],
    "year_built": [2010, 2005, 2018, 2020, 2008, 2022, 2015, 2023, 2012, 2019],
    "floors": [2, 1, 2, 3, 1, 3, 2, 3, 2, 2],
    "buy": ["Yes", "No", "Yes", "Yes", "No", "Yes", "No", "Yes", "No", "Yes"],
}


# Convert dictionary into a DataFrame
df = pd.DataFrame(data)

print("Sample Dataset:")
print(df)


# Convert categorical values into numbers
df["garage"] = df["garage"].map({
    "Yes": 1,
    "No": 0,
})


# Separate features and target
X = df.drop("buy", axis=1)
y = df["buy"]

print("\n============================")
print("Features (X)")
print("============================")
print(X)

print("\n============================")
print("Target (y)")
print("============================")
print(y)


# Split the dataset into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y,
)

print("\nTraining features:")
print(X_train)

print("\nTesting features:")
print(X_test)

print("\nTraining target:")
print(y_train)

print("\nTesting target:")
print(y_test)


# Create the Decision Tree model
model = DecisionTreeClassifier(
    max_depth=3,
    random_state=42,
)


# Train the model
model.fit(X_train, y_train)

print("\nModel training completed successfully.")


# Make predictions using the test data
y_pred = model.predict(X_test)

print("\nActual values:")
print(y_test.to_list())

print("\nPredicted values:")
print(y_pred)


# Calculate model accuracy
accuracy = accuracy_score(y_test, y_pred)

print(f"\nModel accuracy: {accuracy:.2f}")


# Create the models directory if it does not exist
os.makedirs("models", exist_ok=True)


# Save the trained model
model_path = "models/decision_tree_model.pkl"

joblib.dump(model, model_path)

print(f"\nModel saved successfully at: {model_path}")


# Visualize the Decision Tree
plt.figure(figsize=(15, 8))

plot_tree(
    model,
    feature_names=X.columns,
    class_names=model.classes_,
    filled=True,
    rounded=True,
    fontsize=10,
)

plt.title("Decision Tree")
plt.tight_layout()
plt.show()