
import pandas as pd
from tensorflow import keras
import joblib

# Reuse project paths
from src.preprocessing import BASE_DIR, PROCESSED_DIR


# Model location
MODEL_DIR = BASE_DIR / "models"


# 1. Load test data
def load_test_data():

    X_test = pd.read_csv(PROCESSED_DIR / "X_test.csv")
    y_test = pd.read_csv(PROCESSED_DIR / "y_test.csv").squeeze()

    return X_test, y_test


# 2. Load trained model
def load_trained_model():

    model = keras.models.load_model(
        MODEL_DIR / "customer_churn_ann.keras"
    )

    return model


# 3. Evaluate model
def evaluate_model(model, X_test, y_test):

    loss, accuracy = model.evaluate(
        X_test,
        y_test,
        verbose=1
    )

    print("\n--- Model Testing Results ---")
    print("Test Loss:", loss)
    print("Test Accuracy:", accuracy)


# 4. Main execution
if __name__ == "__main__":

    X_test, y_test = load_test_data()

    model = load_trained_model()

    evaluate_model(model, X_test, y_test)
