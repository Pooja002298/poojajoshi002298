from flask import Flask, render_template, request
import numpy as np
import pickle
from sklearn.datasets import load_breast_cancer

app = Flask(__name__)

# load model and scaler
model = pickle.load(open('svm_model.pkl', 'rb'))
scaler = pickle.load(open('scaler.pkl', 'rb'))

# get feature names from dataset
data = load_breast_cancer()
feature_names = data.feature_names

@app.route('/')
def home():
    return render_template('index.html', feature_names=feature_names)

@app.route('/predict', methods=['POST'])
def predict():
    features = []

    # read 30 inputs from form
    for i in range(30):
        value = float(request.form[f'f{i}'])
        features.append(value)

    features_np = np.array([features])
    features_scaled = scaler.transform(features_np)

    pred = model.predict(features_scaled)[0]

    if pred == 0:
        result = "Patient has Cancer (malignant tumor)"
    else:
        result = "Patient has no Cancer (benign tumor)"

    return render_template('result.html', result=result)

if __name__ == '__main__':
    app.run(debug=True)