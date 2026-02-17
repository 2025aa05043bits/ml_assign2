import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, precision_score, recall_score, f1_score, matthews_corrcoef, confusion_matrix
import os
import joblib

# Ensure models directory exists
if not os.path.exists('models'):
    os.makedirs('models')

def load_data():
    """Loads and merges the Indian Engineering Placement dataset."""
    try:
        features = pd.read_csv('indian_engineering_student_placement.csv')
        targets = pd.read_csv('placement_targets.csv')
        
        # Merge on Student_ID
        df = pd.merge(features, targets, on='Student_ID')
        
        # Encode categorical variables
        categorical_cols = ['gender', 'branch', 'part_time_job', 'family_income_level', 
                          'city_tier', 'internet_access', 'extracurricular_involvement', 'placement_status']
        
        # Simple label encoding for simplicity in this context, 
        # normally OneHotEncoder would be better for some but we want to keep dimensionality low for some models
        # For 'placement_status', we must ensure it's 0/1 for some models, or leave as string for others?
        # Scikit-learn models need numeric targets.
        
        # Mapping for target to ensure specific order if needed, but LabelEncoder is fine.
        # Let's map 'Placed' to 1 and 'Not Placed' to 0 for clarity
        df['target'] = df['placement_status'].map({'Placed': 1, 'Not Placed': 0})
        
        # Drop original target columns and ID
        df = df.drop(['Student_ID', 'placement_status', 'salary_lpa'], axis=1) # salary is potential target for regression, drop for classification
        
        # One-hot encode features to handle nominal data properly
        df = pd.get_dummies(df, columns=[c for c in categorical_cols if c != 'placement_status'], drop_first=True)
        
        target_names = ['Not Placed', 'Placed']
        return df, target_names
    except FileNotFoundError:
        raise FileNotFoundError("Dataset files not found. Please ensure 'indian_engineering_student_placement.csv' and 'placement_targets.csv' are in the directory.")


def train_model(model_name, X_train, y_train):
    """Trains the selected model and returns it."""
    if model_name == 'Logistic Regression':
        model = LogisticRegression(max_iter=10000)
    elif model_name == 'Decision Tree Classifier':
        model = DecisionTreeClassifier(random_state=42)
    elif model_name == 'K-Nearest Neighbor Classifier':
        model = KNeighborsClassifier()
    elif model_name == 'Naive Bayes Classifier':
        model = GaussianNB()
    elif model_name == 'Random Forest Classifier':
        model = RandomForestClassifier(random_state=42)
    elif model_name == 'XGBoost Classifier':
        model = XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
    else:
        raise ValueError("Invalid model name")
    
    model.fit(X_train, y_train)
    
    # Save the model
    filename = f"models/{model_name.replace(' ', '_')}.pkl"
    joblib.dump(model, filename)
    
    return model

def evaluate_model(model, X_test, y_test):
    """Evaluates the model and returns metrics."""
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else y_pred # Handle models without predict_proba if any, though all chosen do.
    
    metrics = {
        "Accuracy": accuracy_score(y_test, y_pred),
        "AUC Score": roc_auc_score(y_test, y_prob),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1 Score": f1_score(y_test, y_pred),
        "MCC Score": matthews_corrcoef(y_test, y_pred)
    }
    
    cm = confusion_matrix(y_test, y_pred)
    
    return metrics, cm
