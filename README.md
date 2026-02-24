# Customer Churn Prediction ML Project

## Overview
This project predicts customer churn using machine learning techniques on a real-world telecom dataset. Customer churn refers to when a customer stops using a company's service. Predicting churn helps businesses take preventive actions to retain customers and reduce revenue loss.

This project demonstrates a complete end-to-end machine learning workflow including data preprocessing, exploratory data analysis, feature engineering, model training, evaluation, and model saving using production-level code structure.

---

## Dataset Information

Dataset: Telco Customer Churn Dataset

Total Records: 7043 customers

Features include:

- Customer demographics (gender, senior citizen, partner, dependents)
- Account information (tenure, contract type)
- Services subscribed (internet service, phone service, streaming services)
- Billing information (monthly charges, total charges, payment method)
- Target variable: Churn (Yes / No)

---

## Project Structure


customer-churn-prediction-ml
│
├── data
│ └── Churn.csv
│
├── notebook
│ └── churn_analysis.ipynb
│
├── src
│ ├── data_preprocessing.py
│ ├── train_model.py
│ └── evaluate_model.py
│
├── models
│ └── churn_model.pkl
│
├── README.md
├── requirements.txt


---

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Matplotlib
- Seaborn
- Joblib
- Jupyter Notebook
- VS Code

---

## Machine Learning Workflow

The project follows a standard machine learning pipeline:

### 1. Data Preprocessing
- Loaded dataset using Pandas
- Converted TotalCharges column to numeric
- Handled missing values using median imputation
- Dropped unnecessary columns like customerID
- Converted categorical variables into numerical using One-Hot Encoding

### 2. Exploratory Data Analysis (EDA)
- Analyzed churn distribution
- Visualized relationships between churn and important features
- Identified key churn patterns based on contract type, tenure, and charges

### 3. Feature Engineering
- Converted categorical variables to numeric format
- Prepared feature matrix and target variable
- Split dataset into training and testing sets

### 4. Model Training
Trained multiple machine learning models including:

- Logistic Regression
- Random Forest Classifier
- XGBoost Classifier (Final model)

### 5. Model Evaluation
Evaluated models using:

- Accuracy score
- Confusion matrix
- Classification report
- Feature importance analysis

### 6. Model Saving
Saved trained model using Joblib for future use and deployment.

Saved model location:


models/churn_model.pkl


---

## Results

- Achieved approximately 80% prediction accuracy
- Successfully identified key features influencing customer churn

Top factors affecting churn include:

- Contract type (Month-to-month customers churn more)
- Tenure (New customers churn more frequently)
- Monthly charges (Higher charges increase churn probability)
- Total charges

---

## Business Impact

This model helps telecom companies:

- Identify customers at risk of leaving
- Take preventive actions to improve retention
- Reduce customer churn
- Improve customer satisfaction
- Reduce revenue loss

---

## How to Run the Project

### Step 1: Install dependencies


pip install -r requirements.txt


### Step 2: Train the model


python src/train_model.py


### Step 3: Evaluate the model


python src/evaluate_model.py


---

## Key Skills Demonstrated

- Data preprocessing
- Exploratory data analysis
- Feature engineering
- Machine learning model training
- Model evaluation
- Handling real-world datasets
- Production-level code structure
- Model saving and loading

---

## Future Improvements

- Hyperparameter tuning
- Model deployment using Flask or Streamlit
- Real-time prediction system
- Integration with business dashboard

---

## Author

Keerthan Bhat

Machine Learning and Data Science Enthusiast

---

## License

This project is for educational and portfolio purposes.