
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib

# Project's main directory
BASE_DIR = Path(__file__).resolve().parents[1]

# Dataset location
DATA_PATH = BASE_DIR / "data" / "raw" / "BankChurners.csv"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "models"


# 1. Load dataset
def load_data():
    df = pd.read_csv(DATA_PATH)
    return df


# 2. Remove unnecessary columns
def remove_unnecessary_columns(df):

    columns_to_drop = ["CLIENTNUM"]

    for col in df.columns:
        if col.startswith("Naive_Bayes_Classifier_"):
            columns_to_drop.append(col)

    df = df.drop(columns=columns_to_drop)

    print("\nRemoved Columns:", columns_to_drop)
    print("Updated Dataset Shape:", df.shape)

    return df


# 3. Inspect dataset
def inspect_data(df):

    print("\n--- Dataset Preview ---")
    print(df.head())

    print("\n--- Dataset Shape ---")
    print(df.shape)

    print("\n--- Dataset Information ---")
    df.info()

    print("\n--- Missing Values ---")
    print(df.isnull().sum())

    print("\n--- Target Distribution ---")
    print(df["Attrition_Flag"].value_counts())


# 4. Separate features and target, then split data
def split_data(df):

    X = df.drop(columns=["Attrition_Flag"])

    y = df["Attrition_Flag"].map({
        "Existing Customer": 0,
        "Attrited Customer": 1
    })

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    print("\n--- Data Splitting Results ---")
    print("Training Features:", X_train.shape)
    print("Testing Features:", X_test.shape)
    print("Training Target:", y_train.shape)
    print("Testing Target:", y_test.shape)

    return X_train, X_test, y_train, y_test


# 5. Encode categorical features and scale numerical features
def encode_and_scale(X_train, X_test, y_train, y_test):

    categorical_columns = [
        "Gender",
        "Education_Level",
        "Marital_Status",
        "Income_Category",
        "Card_Category"
    ]

    numerical_columns = [
        "Customer_Age",
        "Dependent_count",
        "Months_on_book",
        "Total_Relationship_Count",
        "Months_Inactive_12_mon",
        "Contacts_Count_12_mon",
        "Credit_Limit",
        "Total_Revolving_Bal",
        "Avg_Open_To_Buy",
        "Total_Amt_Chng_Q4_Q1",
        "Total_Trans_Amt",
        "Total_Trans_Ct",
        "Total_Ct_Chng_Q4_Q1",
        "Avg_Utilization_Ratio"
    ]

    # Categorical pipeline
    categorical_pipeline = Pipeline(steps=[
        ("encoder", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        ))
    ])

    # Numerical pipeline
    numerical_pipeline = Pipeline(steps=[
        ("scaler", StandardScaler())
    ])

    # Combine both pipelines
    preprocessor = ColumnTransformer(transformers=[
        ("categorical", categorical_pipeline, categorical_columns),
        ("numerical", numerical_pipeline, numerical_columns)
    ])

    # Complete preprocessing pipeline
    preprocessing_pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor)
    ])

    # Fit on training data, transform training and testing data
    X_train_processed = preprocessing_pipeline.fit_transform(X_train)
    X_test_processed = preprocessing_pipeline.transform(X_test)

    # Get feature names
    feature_names = preprocessing_pipeline.get_feature_names_out()

    # Convert into DataFrames
    X_train_processed = pd.DataFrame(
        X_train_processed,
        columns=feature_names,
        index=X_train.index
    )

    X_test_processed = pd.DataFrame(
        X_test_processed,
        columns=feature_names,
        index=X_test.index
    )

    print("\n--- Encoding and Scaling Results ---")
    print("Training Data Shape:", X_train_processed.shape)
    print("Testing Data Shape:", X_test_processed.shape)

    print("\n--- Processed Data Preview ---")
    print(X_train_processed.head())

    return (
        preprocessing_pipeline,
        X_train_processed,
        X_test_processed,
        y_train,
        y_test
    )

# 6. Save processed data and preprocessing pipeline
def save_processed_data(
    preprocessing_pipeline,
    X_train_processed,
    X_test_processed,
    y_train,
    y_test
):

    PROCESSED_DIR = BASE_DIR / "data" / "processed"
    MODEL_DIR = BASE_DIR / "models"

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # Save features
    X_train_processed.to_csv(PROCESSED_DIR / "X_train.csv", index=False)
    X_test_processed.to_csv(PROCESSED_DIR / "X_test.csv", index=False)

    # Save target labels
    y_train.to_csv(PROCESSED_DIR / "y_train.csv", index=False)
    y_test.to_csv(PROCESSED_DIR / "y_test.csv", index=False)

    # Save preprocessing pipeline
    joblib.dump(
        preprocessing_pipeline,
        MODEL_DIR / "preprocessing_pipeline.pkl"
    )

    print("\nProcessed data and pipeline saved successfully!")


# 6. Main execution
if __name__ == "__main__":

    data = load_data()

    data = remove_unnecessary_columns(data)

    inspect_data(data)

    X_train, X_test, y_train, y_test = split_data(data)

    (
        preprocessing_pipeline,
        X_train_processed,
        X_test_processed,
        y_train,
        y_test
    ) = encode_and_scale(
        X_train,
        X_test,
        y_train,
        y_test
    )

    save_processed_data(
    preprocessing_pipeline,
    X_train_processed,
    X_test_processed,
    y_train,
    y_test
)

