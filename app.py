from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

model = joblib.load('model/attrition_model.pkl')

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        features = [
            int(request.form['age']),
            int(request.form['distance']),
            int(request.form['monthly_income']),
            int(request.form['years_at_company']),
            int(request.form['overtime']),
            int(request.form['job_satisfaction']),
            int(request.form['work_life_balance']),
            int(request.form['num_companies']),
            int(request.form['total_working_years']),
            int(request.form['training_times']),
        ]
        prediction = model.predict([features])[0]
        probability = model.predict_proba([features])[0][1] * 100
        result = "Likely to Leave" if prediction == 1 else "Likely to Stay"
        color = "red" if prediction == 1 else "green"
        return render_template('result.html', result=result, probability=round(probability, 1), color=color)
    except Exception as e:
        return str(e)

if __name__ == '__main__':
    app.run(debug=True)