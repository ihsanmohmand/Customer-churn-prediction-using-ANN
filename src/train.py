
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# Reuse paths from preprocessing.py
from src.preprocessing import BASE_DIR, PROCESSED_DIR


# Model save location
MODEL_DIR = BASE_DIR / "models"


# 1. Load processed data
def load_processed_data():

    X_train = pd.read_csv(PROCESSED_DIR / "X_train.csv")
    X_test = pd.read_csv(PROCESSED_DIR / "X_test.csv")

    y_train = pd.read_csv(PROCESSED_DIR / "y_train.csv").squeeze()
    y_test = pd.read_csv(PROCESSED_DIR / "y_test.csv").squeeze()

    return X_train, X_test, y_train, y_test


# 2. Build ANN model
def build_model(input_features):

    model = keras.Sequential([

        # Input layer
        keras.Input(shape=(input_features,)),

        # Hidden layer 1
        layers.Dense(64, activation="relu"),

        # Hidden layer 2
        layers.Dense(32, activation="relu"),

        # Output layer
        layers.Dense(1, activation="sigmoid")

    ])

    return model


# 3. Compile model
def compile_model(model):

    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    return model


# 4. Train model
def train_model(model, X_train, y_train):

    history = model.fit(
        X_train,
        y_train,
        epochs=50,
        batch_size=32,
        validation_split=0.2,
        verbose=1
    )

    return history


# 5. Save trained model
def save_model(model):

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    model.save(MODEL_DIR / "customer_churn_ann.keras")

    print("\nTrained model saved successfully!")


# 6. Main execution
if __name__ == "__main__":

    X_train, X_test, y_train, y_test = load_processed_data()

    model = build_model(X_train.shape[1])

    model = compile_model(model)

    model.summary()

    history = train_model(model, X_train, y_train)

    save_model(model)
