import pandas as pd
import joblib
from preprocessing import preprocess_input

# -----------------------------
# Load the trained model
# -----------------------------
MODEL_PATH = "model.pkl"

try:
    model = joblib.load(MODEL_PATH)
    print("Model loaded successfully!")
except FileNotFoundError:
    print("ERROR: model.pkl not found. Train the model first.")
    exit()

# -----------------------------
# Prediction Function
# -----------------------------
def predict_heart_disease(input_data):
    """
    input_data → dictionary form
    example:
    {
        "age": 45,
        "sex": 1,
        "cp": 2,
        "trestbps": 130,
        "chol": 256,
        ...
    }
    """

    # Convert to DataFrame
    df = pd.DataFrame([input_data])

    # Preprocess
    processed = preprocess_input(df)

    # Prediction
    prediction = model.predict(processed)[0]
    probability = model.predict_proba(processed)[0][1]

    if prediction == 1:
        result = "Heart Disease Detected"
    else:
        result = "No Heart Disease"

    return {
        "prediction": result,
        "probability": round(probability * 100, 2)
    }

# -----------------------------
# RUN DIRECTLY FROM TERMINAL
# -----------------------------
if __name__ == "__main__":
    sample = {
        "age": 52,
        "sex": 1,
        "cp": 0,
        "trestbps": 125,
        "chol": 212,
        "fbs": 0,
        "restecg": 1,
        "thalach": 168,
        "exang": 0,
        "oldpeak": 1.0,
        "slope": 2,
        "ca": 0,
        "thal": 2
    }

    result = predict_heart_disease(sample)
    print("\nPREDICTION RESULT:")
    print(result)
