"""
Project 3: House Price Predictor - Flask Web App
Run with: python3 app.py
Then open: http://127.0.0.1:5000
"""

from flask import Flask, request, render_template
from joblib import load
import numpy as np

app = Flask(__name__)

# Load the trained model once when the app starts
model = load("model.joblib")


@app.route("/", methods=["GET"])
def home():
    return render_template("index.html", prediction=None)


@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Collect all 8 features — same order as training data
        features = [
            float(request.form["medinc"]),       # Median income ($10,000s)
            float(request.form["houseage"]),      # Median house age (years)
            float(request.form["averooms"]),      # Average rooms per household
            float(request.form["avebedrms"]),     # Average bedrooms per household
            float(request.form["population"]),    # Block population
            float(request.form["aveoccup"]),      # Average household members
            float(request.form["latitude"]),      # Latitude
            float(request.form["longitude"]),     # Longitude
        ]

        input_data = np.array([features])

        # Model predicts in $100,000s — multiply to get real dollar amount
        predicted_value = model.predict(input_data)[0]
        predicted_dollars = predicted_value * 100_000

        result = {
            "price": f"${predicted_dollars:,.0f}",
            "raw": round(predicted_value, 2),
        }

    except Exception as e:
        result = {"error": str(e)}

    return render_template("index.html", prediction=result)


if __name__ == "__main__":
    app.run(debug=True)
