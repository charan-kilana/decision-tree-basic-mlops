# Decision Tree Basic MLOps

A beginner-friendly Machine Learning project demonstrating the complete lifecycle of a Decision Tree classifier using Scikit-learn.

The project covers:

- Creating a dataset
- Preprocessing data
- Training a Decision Tree model
- Evaluating model performance
- Visualizing the Decision Tree
- Saving the trained model
- Loading the saved model
- Predicting on new data

---

## Project Structure

```
decision-tree-basic-mlops/
│
├── data/
├── models/
│   └── decision_tree_model.pkl
├── src/
│   └── train.py
├── predict.py
├── requirements.txt
├── utils.py
└── .gitignore
```

---

## Technologies Used

- Python
- Pandas
- Scikit-learn
- Matplotlib
- Joblib

---

## Workflow

```
Dataset
    ↓
Data Preprocessing
    ↓
Train/Test Split
    ↓
Decision Tree Training
    ↓
Model Evaluation
    ↓
Decision Tree Visualization
    ↓
Save Trained Model
    ↓
Load Saved Model
    ↓
Predict New Data
```

---

## Installation

Clone the repository

```bash
git clone <repository-url>
```

Navigate to the project

```bash
cd decision-tree-basic-mlops
```

Create a virtual environment

```bash
python -m venv .venv
```

Activate the virtual environment

Windows

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

## Train the Model

```bash
python src/train.py
```

This will:

- Train the Decision Tree
- Evaluate the model
- Display the Decision Tree visualization
- Save the trained model inside the `models` directory

---

## Make Predictions

```bash
python predict.py
```

## Prediction Output

The trained model is loaded from disk and predicts whether a new house should be purchased.

![Prediction Output](assets/predict-output.png)

This loads the saved model and predicts whether a new house should be bought based on its features.

---

## Concepts Covered

- Features (X)
- Target Variable (Y)
- Train/Test Split
- Decision Tree Classifier
- Model Training
- Model Evaluation
- Prediction
- Model Serialization using Joblib

---

## Future Improvements

- Replace the sample dataset with a real dataset
- Add feature engineering
- Hyperparameter tuning
- Cross-validation
- Build a REST API using FastAPI
- Containerize using Docker
- Deploy using Kubernetes

---

## Author

**Charan Surya Nikhil Kilana**