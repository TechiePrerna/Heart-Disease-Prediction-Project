from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import joblib
from preprocessing import load_data, preprocess_data

def train_model():
    # Load dataset
    df = load_data("data/heart.csv")

    # Preprocess
    X_train, X_test, y_train, y_test, scaler = preprocess_data(df)

    # Logistic Regression Model
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    # Predictions
    y_pred = model.predict(X_test)

    # Accuracy
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\n=============================")
    print(f" Model Accuracy: {accuracy * 100:.2f}%")
    print("=============================\n")

    # Classification Report
    print(classification_report(y_test, y_pred))

    # Save model + scaler
    joblib.dump(model, "model.joblib")
    joblib.dump(scaler, "scaler.joblib")

    print("Model & scaler saved successfully!")

    return model


if __name__ == "__main__":
    train_model()
