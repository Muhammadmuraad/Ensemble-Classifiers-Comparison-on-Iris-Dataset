import streamlit as st
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier, AdaBoostClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report
import pandas as pd

# Optional: suppress warnings from catboost
import warnings
warnings.filterwarnings("ignore")

# Import XGBoost and CatBoost
from xgboost import XGBClassifier
from catboost import CatBoostClassifier

# Load Iris dataset
iris = load_iris()
X = iris.data
y = iris.target
feature_names = iris.feature_names
target_names = iris.target_names

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Define models
models = {
    "Bagging": BaggingClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42),
    "AdaBoost": AdaBoostClassifier(random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric='mlogloss', random_state=42),
    "CatBoost": CatBoostClassifier(verbose=0, random_state=42)
}

# Streamlit UI
st.title("Ensemble Classifiers Comparison on Iris Dataset")

st.write("This app compares several ensemble algorithms on the Iris dataset.")

# Show dataset
if st.checkbox("Show Iris Dataset"):
    st.dataframe(pd.DataFrame(X, columns=feature_names).assign(target=y))

results = []

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    results.append((name, acc, classification_report(y_test, y_pred, target_names=target_names, output_dict=True)))

# Display results
st.header("Model Accuracies")
df_results = pd.DataFrame([(name, acc) for name, acc, _ in results], columns=["Model", "Accuracy"])
st.dataframe(df_results.sort_values("Accuracy", ascending=False).reset_index(drop=True))

# Show best model
best_model = max(results, key=lambda x: x[1])
st.success(f"Best Accuracy: {best_model[1]:.4f} ({best_model[0]})")

# Show classification report for each model
st.header("Classification Reports")
for name, acc, report in results:
    st.subheader(f"{name} (Accuracy: {acc:.4f})")
    st.dataframe(pd.DataFrame(report).transpose())