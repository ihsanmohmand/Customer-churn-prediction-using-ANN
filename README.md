# Bank Customer Churn Prediction Using ANN

## Project Overview

This project uses an Artificial Neural Network (ANN) to predict whether a bank customer is likely to leave the bank (churn) or stay.

The model is trained on customer demographic, account, and transaction information. It uses a preprocessing pipeline to handle categorical and numerical features before training.

## Dataset

The project uses the **Bank Customer Churn Dataset**.

- Total records: 10,127
- Original features: 23
- Target column: `Attrition_Flag`
- Prediction classes:
  - `0` – Existing Customer
  - `1` – Attrited Customer

The `CLIENTNUM` identifier and unnecessary Naive Bayes classifier output columns are removed during preprocessing.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- TensorFlow / Keras
- Joblib
- Git and GitHub

## Project Structure

```text
ann-practice/
│
├── data/
│   ├── raw/
│   │   └── BankChurners.csv
│   │
│   └── processed/
│       ├── X_train.csv
│       ├── X_test.csv
│       ├── y_train.csv
│       └── y_test.csv
│
├── models/
│   ├── customer_churn_ann.keras
│   └── preprocessing_pipeline.pkl
│
├── notebooks/
│
├── src/
│   ├── preprocessing.py
│   ├── train.py
│   ├── test.py
│   └── predict.py
│
├── README.md
├── requirements.txt
└── .gitignore
```

## Project Workflow

### 1. Data Preprocessing

- Load the dataset.
- Remove unnecessary columns.
- Separate input features and target.
- Split data into training and testing sets.
- Apply One-Hot Encoding to categorical features.
- Apply Standard Scaling to numerical features.
- Save processed data and the preprocessing pipeline.

### 2. Model Development

An ANN is built using TensorFlow/Keras.

**Model Architecture:**

```text
Input Layer: 37 Features
       |
Dense Layer: 64 Neurons (ReLU)
       |
Dense Layer: 32 Neurons (ReLU)
       |
Output Layer: 1 Neuron (Sigmoid)
```

- Optimizer: Adam
- Loss Function: Binary Crossentropy
- Metric: Accuracy
- Epochs: 50
- Batch Size: 32

### 3. Model Evaluation

The trained model is evaluated using the separate test dataset.

**Test Results:**

- Test Accuracy: 93.73%
- Test Loss: 0.3265

### 4. Customer Prediction

The project also supports prediction for an individual customer.

The input customer data is transformed using the saved preprocessing pipeline and passed to the trained ANN.

The model returns a churn probability and predicts whether the customer is likely to churn or stay.

## How to Run the Project

### 1. Clone the Repository

```bash
git clone <your-github-repository-url>
cd ann-practice
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Add the Dataset

Place `BankChurners.csv` inside:

```text
data/raw/
```

### 4. Run Preprocessing

```bash
python -m src.preprocessing
```

### 5. Train the ANN

```bash
python -m src.train
```

### 6. Evaluate the Model

```bash
python -m src.test
```

### 7. Make a Customer Prediction

```bash
python -m src.predict
```

## Future Improvements

- Experiment with different ANN architectures.
- Tune hyperparameters to improve model performance.
- Evaluate the model using precision, recall, F1-score, and a confusion matrix.
- Develop an interactive web interface for customer churn prediction.

## Author

**Ihsanullah Mohmand**