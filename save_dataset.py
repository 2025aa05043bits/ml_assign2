from sklearn.datasets import load_breast_cancer
import pandas as pd

# Load dataset
data = load_breast_cancer()
df = pd.DataFrame(data.data, columns=data.feature_names)
df['target'] = data.target

# Verify dimensions
print(f"Features: {len(data.feature_names)}")
print(f"Instances: {len(df)}")

if len(data.feature_names) >= 12 and len(df) >= 500:
    print("Dataset meets criteria.")
    df.to_csv('breast_cancer.csv', index=False)
    print("Saved to breast_cancer.csv")
else:
    print("Dataset DOES NOT meet criteria.")
