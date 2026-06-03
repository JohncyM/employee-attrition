import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib
import os

# Create sample IBM HR dataset
np.random.seed(42)
n = 1470

data = {
    'Age': np.random.randint(18, 60, n),
    'DistanceFromHome': np.random.randint(1, 30, n),
    'MonthlyIncome': np.random.randint(1000, 20000, n),
    'YearsAtCompany': np.random.randint(0, 40, n),
    'OverTime': np.random.randint(0, 2, n),
    'JobSatisfaction': np.random.randint(1, 5, n),
    'WorkLifeBalance': np.random.randint(1, 5, n),
    'NumCompaniesWorked': np.random.randint(0, 10, n),
    'TotalWorkingYears': np.random.randint(0, 40, n),
    'TrainingTimesLastYear': np.random.randint(0, 6, n),
    'Attrition': np.random.choice([0, 1], n, p=[0.84, 0.16])
}

df = pd.DataFrame(data)

X = df.drop('Attrition', axis=1)
y = df['Attrition']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

accuracy = accuracy_score(y_test, model.predict(X_test))
print(f"Model Accuracy: {accuracy * 100:.2f}%")

os.makedirs('model', exist_ok=True)
joblib.dump(model, 'model/attrition_model.pkl')
print("Model saved to model/attrition_model.pkl")