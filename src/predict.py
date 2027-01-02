
import pandas as pd
import joblib
from tensorflow import keras

# Reuse project paths
from src.preprocessing import BASE_DIR, MODEL_DIR


# 1. Load preprocessing pipeline
def load_preprocessing_pipeline():

    preprocessing_pipeline = joblib.load(
        MODEL_DIR / "preprocessing_pipeline.pkl"
    )

    return preprocessing_pipeline


# 2. Load trained ANN model
def load_trained_model():

    model = keras.models.load_model(
        MODEL_DIR / "customer_churn_ann.keras"
    )

    return model


# 3. Get new customer data
def get_customer_data():

    customer_data = {
        "Customer_Age": 35,
        "Gender": "M",
        "Dependent_count": 2,
        "Education_Level": "Graduate",
        "Marital_Status": "Married",
        "Income_Category": "$60K - $80K",
        "Card_Category": "Blue",
        "Months_on_book": 36,
        "Total_Relationship_Count": 4,
        "Months_Inactive_12_mon": 2,
        "Contacts_Count_12_mon": 2,
        "Credit_Limit": 5000,
        "Total_Revolving_Bal": 1000,
        "Avg_Open_To_Buy": 4000,
        "Total_Amt_Chng_Q4_Q1": 0.7,
        "Total_Trans_Amt": 3000,
        "Total_Trans_Ct": 50,
        "Total_Ct_Chng_Q4_Q1": 0.6,
        "Avg_Utilization_Ratio": 0.2
    }

    customer_df = pd.DataFrame([customer_data])

    return customer_df


# 4. Make prediction
def predict_churn(model, preprocessing_pipeline, customer_data):

    processed_data = preprocessing_pipeline.transform(customer_data)

    prediction_probability = model.predict(processed_data, verbose=0)

    probability = prediction_probability.squeeze()

    if probability >= 0.5:
        result = "Likely to Churn"
    else:
        result = "Likely to Stay"

    print("\n--- Customer Churn Prediction ---")
    print("Churn Probability:", round(float(probability) * 100, 2), "%")
    print("Prediction:", result)


# 5. Main execution
if __name__ == "__main__":

    print("Loading preprocessing pipeline...")
    preprocessing_pipeline = load_preprocessing_pipeline()
    print("Pipeline loaded!")

    print("Loading ANN model...")
    model = load_trained_model()
    print("Model loaded!")

    print("Creating customer data...")
    customer_data = get_customer_data()
    print("Customer data created!")

    print("Making prediction...")
    predict_churn(model, preprocessing_pipeline, customer_data)

    print("Finished!")
