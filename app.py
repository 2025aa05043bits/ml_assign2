import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from utils import load_data, train_model, evaluate_model
import plotly.express as px

# Set page config
st.set_page_config(page_title="Student Placement Prediction", layout="wide")

# Title and Description
st.title("Student Placement Prediction App")
st.markdown("""
This app predicts whether an engineering student will be **Placed** or **Not Placed** based on academic performance, skills, and background using machine learning.
""")

# Sidebar
st.sidebar.header("Navigation")
options = st.sidebar.radio("Go to:", ["Dataset", "Model Training", "Evaluation"])

# Load Data
uploaded_file = st.sidebar.file_uploader("Upload your input CSV file", type=["csv"])
if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    if 'target' not in df.columns:
         st.error("Uploaded CSV must contain a 'target' column.")
         st.stop()
    target_names = ['Not Placed', 'Placed']
else:
    df, target_names = load_data()

X = df.drop('target', axis=1)
y = df['target']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

if options == "Dataset":
    st.header("Dataset Overview")
    if uploaded_file:
        st.info("Using uploaded dataset.")
    else:
        st.info("Using **Indian Engineering College Placement** dataset.")
    
    st.write(f"Shape of dataset: {df.shape}")
    st.dataframe(df.head())
    
    st.subheader("Class Distribution")
    fig, ax = plt.subplots()
    sns.countplot(x='target', data=df, ax=ax)
    st.pyplot(fig)

elif options == "Model Training":
    st.header("Model Training")
    model_name = st.selectbox(
        "Select Model",
        ['Logistic Regression', 'Decision Tree Classifier', 'K-Nearest Neighbor Classifier', 
         'Naive Bayes Classifier', 'Random Forest Classifier', 'XGBoost Classifier']
    )
    
    if st.button("Train Model"):
        with st.spinner("Training model..."):
            trained_model = train_model(model_name, X_train, y_train)
            st.success(f"{model_name} trained successfully!")
            
            # Show metrics immediately after training
            metrics_res, cm = evaluate_model(trained_model, X_test, y_test)
            st.write("### Evaluation Metrics")
            st.json(metrics_res)

elif options == "Evaluation":
    st.header("Model Evaluation & Comparison")
    
    # Train all models for comparison
    models_list = ['Logistic Regression', 'Decision Tree Classifier', 'K-Nearest Neighbor Classifier', 
                   'Naive Bayes Classifier', 'Random Forest Classifier', 'XGBoost Classifier']
    
    comparison_data = []
    
    if st.button("Run Comprehensive Evaluation"):
        progress_bar = st.progress(0)
        for i, m_name in enumerate(models_list):
            with st.spinner(f"Training and Evaluating {m_name}..."):
                model = train_model(m_name, X_train, y_train)
                met, _ = evaluate_model(model, X_test, y_test)
                met['Model'] = m_name
                comparison_data.append(met)
            progress_bar.progress((i + 1) / len(models_list))
        
        comp_df = pd.DataFrame(comparison_data)
        st.subheader("Comparison Table")
        st.dataframe(comp_df.set_index('Model'))
        
        # Highlight best model based on Accuracy
        best_model = comp_df.loc[comp_df['Accuracy'].idxmax()]
        st.success(f"Best Model by Accuracy: **{best_model['Model']}** with Accuracy: {best_model['Accuracy']:.4f}")

# Footer
st.sidebar.markdown("---")
st.sidebar.text("BITS ML Assignment 2")
