ML Assignment 2 Implementation Plan
Goal Description
Build and deploy a Streamlit web application that demonstrates multiple machine learning classification models on the Breast Cancer Wisconsin (Diagnostic) dataset. The app will include model training, evaluation metrics, and interactive visualizations.

User Review Required
NOTE

I have selected the Breast Cancer Wisconsin (Diagnostic) dataset from sklearn.datasets as it meets the assignment criteria (30 features, 569 instances, binary classification).

Proposed Changes
Project Structure
The project will be organized as follows:

app.py: Main Streamlit application.
requirements.txt: Python dependencies.
README.md: Project documentation and assignment answers.
models/: Directory to store trained model files (optional, or trained on the fly for simplicity given the small dataset size). Decision: I will train models on the fly in app.py or a helper module to keep it simple and interactive, unless persistence is strictly required by "saved model files". The assignment mentions "model/" folder with saved files, so I will implement saving.
utils.py: Helper functions for model training and metrics.
[Root Directory]
[NEW] 
requirements.txt
streamlit
scikit-learn
pandas
numpy
matplotlib
seaborn
xgboost
[NEW] 
README.md
Problem Statement
Dataset Description
Model Comparison Table
Observations
[NEW] 
utils.py
Function load_data(): Loads Breast Cancer dataset.
Function train_model(model_name, X_train, y_train): Returns trained model.
Function evaluate_model(model, X_test, y_test): Returns dictionary of metrics (Accuracy, AUC, Precision, Recall, F1, MCC).
[NEW] 
app.py
Sidebar:
Navigation (Dataset, Model Training, Evaluation).
Dataset Section:
Display dataset shape, head, and description.
Visualizations (Correlation heatmap, pairplot or distribution).
Model Training Section:
Dropdown to select model (LogReg, DT, KNN, NB, RF, XGB).
Train button.
Display training success and save model to models/ folder.
Evaluation Section:
Display metrics for selected model.
Confusion Matrix plot.
Comparison Table of all models.
[models/]
Directory creation to store .pkl or .joblib files.
Verification Plan
Automated Tests
Run streamlit run app.py and verify no startup errors.
Verify requirements.txt installs correctly.
Manual Verification
Dataset: Check if data loads and displays correctly in the app.
Training: Train each of the 6 models and verify they complete without error.
Metrics: Verify metrics are displayed and reasonable (e.g., Accuracy > 0.5).
Comparison: Check if the comparison table populates with all models.
Download/Repo: Verify the requested file structure for submission.