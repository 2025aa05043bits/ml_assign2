# Student Placement Prediction App

## Problem Statement
The goal of this assignment is to build a machine learning application that predicts **Student Placement Status** (Placed/Not Placed) based on academic records, skills, and other student attributes. This involves training multiple classification models, evaluating their performance, and deploying the solution as an interactive Streamlit web application.

## Dataset Description
The **Indian Engineering College Placement** dataset is used for this project.
- **Source**: Kaggle ([Indian Engineering College Placement Dataset](https://www.kaggle.com/datasets/vishardmehta/indian-engineering-college-placement-dataset))
- **Files Used**: 
    - `indian_engineering_student_placement.csv` (Features)
    - `placement_targets.csv` (Target: `placement_status`)
- **Key Features**: 
    - Academic Performance (CGPA, 10th/12th grades)
    - Skills (Coding, Communication, Aptitude)
    - Background (Gender, City Tier, Family Income)
    - Internships & Projects
- **Target**: 
    - Placed (1)
    - Not Placed (0)

## Models Used
The following 6 classification models are implemented and compared:
1.  Logistic Regression
2.  Decision Tree Classifier
3.  K-Nearest Neighbors (KNN)
4.  Naive Bayes (Gaussian)
5.  Random Forest (Ensemble)
6.  XGBoost (Ensemble)

## Model Comparison Table
| ML Model Name | Accuracy | AUC | Precision | Recall | F1 Score | MCC |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Logistic Regression | 0.8890 | 0.9066 | 0.9168 | 0.9582 | 0.9370 | 0.4790 |
| Decision Tree Classifier | 0.8200 | 0.6582 | 0.9069 | 0.8817 | 0.8941 | 0.2962 |
| K-Nearest Neighbor Classifier | 0.8640 | 0.7242 | 0.8829 | 0.9710 | 0.9249 | 0.2589 |
| Naive Bayes Classifier | 0.8180 | 0.8763 | 0.9620 | 0.8213 | 0.8861 | 0.4839 |
| Random Forest Classifier | 0.8870 | 0.8908 | 0.9075 | 0.9675 | 0.9366 | 0.4444 |
| XGBoost Classifier | 0.8660 | 0.8833 | 0.9118 | 0.9350 | 0.9233 | 0.3983 |

## Observations
- **Overview**: The models demonstrate high predictive capability for placement status, with most achieving accuracy above 80%.
- **Best Model**: **Logistic Regression** achieved the highest accuracy (88.90%) and F1 score (0.9370), indicating it handles the linear relationships in the placement data well.
- **Random Forest**: Performed comparably to Logistic Regression (88.70% Accuracy), showing that ensemble methods are also effective.
- **Naive Bayes**: While accuracy was lower (81.80%), it had the highest Precision (0.9620), meaning when it predicts "Placed", it is highly reliable.
- **Class Imbalance**: The dataset has a significant number of "Placed" students vs "Not Placed" (approx 6:1 ratio), which explains the high Recall scores across models. The MCC score is a better indicator here, where Logistic Regression and Naive Bayes performed best. 

