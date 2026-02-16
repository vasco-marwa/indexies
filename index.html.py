import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from flask import Flask, render_template_string, request

# ---------------------------
# 1️⃣ Load CSV and Train Model
# ---------------------------
# Make sure your CSV is in the same folder
data = pd.read_csv("Project1_Weather_Preprocessed.csv")

# Six features used in the model
FEATURES = ['Temp_C', 'Dew Point Temp_C', 'Rel Hum_%', 
            'Wind Speed_km/h', 'Visibility_km', 'Press_kPa']

X = data[FEATURES]
le_weather = LabelEncoder()
y = le_weather.fit_transform(data['Weather'])

# Train Decision Tree
dt_weather = DecisionTreeClassifier(random_state=0)
dt_weather.fit(X, y)

# ---------------------------
# 2️⃣ Flask App
# ---------------------------
app = Flask(__name__)

# HTML template embedded (blue & green style)
HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>Weather Prediction App</title>
    <style>
        body {
            font-family: Arial, sans-serif;
            background: linear-gradient(to right, #a1c4fd, #c2e9fb);
            display: flex;
            justify-content: center;
            align-items: center;
            height: 100vh;
            margin: 0;
        }
        .container {
            background-color: white;
            padding: 30px 40px;
            border-radius: 15px;
            box-shadow: 0 0 20px rgba(0,0,0,0.2);
            width: 400px;
        }
        h2 {
            text-align: center;
            color: #028a0f;
            margin-bottom: 20px;
        }
        label {
            display: block;
            margin-top: 10px;
            font-weight: bold;
        }
        input[type="number"] {
            width: 100%;
            padding: 8px;
            margin-top: 5px;
            border-radius: 8px;
            border: 1px solid #ccc;
        }
        input[type="submit"] {
            background-color: #028a0f;
            color: white;
            padding: 12px;
            margin-top: 20px;
            width: 100%;
            border: none;
            border-radius: 10px;
            font-size: 16px;
            cursor: pointer;
        }
        input[type="submit"]:hover {
            background-color: #026f0d;
        }
        .result {
            text-align: center;
            margin-top: 20px;
            font-size: 20px;
            color: #034f84;
            font-weight: bold;
        }
    </style>
</head>
<body>
    <div class="container">
        <h2>🌤 Weather Prediction</h2>
        <form method="POST">
            <label>Temperature (°C)</label>
            <input type="number" step="0.1" name="temp" required>
            <label>Dew Point Temp (°C)</label>
            <input type="number" step="0.1" name="dew" required>
            <label>Relative Humidity (%)</label>
            <input type="number" step="0.1" name="humidity" required>
            <label>Wind Speed (km/h)</label>
            <input type="number" step="0.1" name="wind" required>
            <label>Visibility (km)</label>
            <input type="number" step="0.1" name="visibility" required>
            <label>Pressure (kPa)</label>
            <input type="number" step="0.1" name="pressure" required>
            <input type="submit" value="Predict Weather">
        </form>
        {% if prediction %}
        <div class="result">
            ✅ Predicted Weather: {{ prediction }}
        </div>
        {% endif %}
    </div>
</body>
</html>
"""

@app.route('/', methods=['GET', 'POST'])
def home():
    prediction = None
    if request.method == 'POST':
        try:
            # Collect inputs
            temp = float(request.form['temp'])
            dew = float(request.form['dew'])
            hum = float(request.form['humidity'])
            wind = float(request.form['wind'])
            vis = float(request.form['visibility'])
            press = float(request.form['pressure'])

            # Prepare DataFrame for prediction
            input_df = pd.DataFrame([[temp, dew, hum, wind, vis, press]], columns=FEATURES)

            # Predict
            weather_encoded = dt_weather.predict(input_df)
            weather_pred = le_weather.inverse_transform(np.ravel(weather_encoded).astype(int))
            prediction = weather_pred[0]
        except:
            prediction = "Error! Check input values."
    return render_template_string(HTML_TEMPLATE, prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)
