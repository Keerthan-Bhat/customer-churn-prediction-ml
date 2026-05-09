import pandas as pd

def load_and_preprocess_data(filepath):

    # Load dataset
    df = pd.read_csv(filepath)

    # Convert TotalCharges to numeric
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')

    # Fill missing values
    df['TotalCharges'].fillna(df['TotalCharges'].median(), inplace=True)

    # Drop customerID
    df.drop('customerID', axis=1, inplace=True)

    # Convert target variable
    df['Churn'] = df['Churn'].map({'No': 0, 'Yes': 1})

    # One-hot encoding
    df = pd.get_dummies(df, drop_first=True)

    # Split features and target
    X = df.drop('Churn', axis=1)
    y = df['Churn']

    return X, y
