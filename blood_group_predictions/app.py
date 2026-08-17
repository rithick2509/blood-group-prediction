from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load trained model
model = pickle.load(open('model.pkl', 'rb'))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    age = float(request.form['age'])
    gender = int(request.form['gender'])      # 0 = Female, 1 = Male
    hemoglobin = float(request.form['hemoglobin'])
    rbc = float(request.form['rbc'])
    wbc = float(request.form['wbc'])
    platelets = float(request.form['platelets'])

    features = np.array([[age, gender, hemoglobin, rbc, wbc, platelets]])
    prediction = model.predict(features)[0]

    labels = ['A', 'B', 'AB', 'O']
    result = labels[int(prediction)]

    return render_template('index.html', prediction_text=f'Predicted Blood Group: {result}')

if __name__ == '__main__':
    app.run(debug=True)