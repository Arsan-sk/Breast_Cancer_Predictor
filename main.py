import streamlit as st
import pickle
import numpy as np
from sklearn import datasets
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# App Configuration
st.set_page_config(page_title="Breast Cancer Predictor", layout="wide")
st.title("🔬 Breast Cancer Prediction")
st.markdown("A simple and interactive app to predict if a tumor is **malignant** or **benign** using a trained SVM model.")

# Load Dataset
cancer = datasets.load_breast_cancer()
feature_names = cancer.feature_names
target_names = cancer.target_names

# Load Trained Model
with open("Breast_canser_predict_model.pickle", "rb") as f:
    model = pickle.load(f)

# Sidebar – Model Info
st.sidebar.title("📊 Model Info & Metrics")

# Data for metric display
X = cancer.data
y = cancer.target

# Predict and display metrics using test split
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
st.sidebar.metric("Accuracy", f"{accuracy*100:.2f}%")

# Confusion matrix
conf_matrix = confusion_matrix(y_test, y_pred)
fig, ax = plt.subplots()
sns.heatmap(conf_matrix, annot=True, fmt="d", cmap="Blues", xticklabels=target_names, yticklabels=target_names, ax=ax)
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
ax.set_title("Confusion Matrix")
st.sidebar.pyplot(fig)

# Classification report
report = classification_report(y_test, y_pred, target_names=target_names, output_dict=True)
report_df = pd.DataFrame(report).transpose()
with st.sidebar.expander("📄 Classification Report"):
    st.dataframe(report_df.style.background_gradient(cmap='coolwarm'), height=300)

# Input Section
st.markdown("### 📝 Enter Tumor Measurements")

with st.form(key="input_form"):
    cols = st.columns(3)
    input_data = []

    for idx, feature in enumerate(feature_names):
        col = cols[idx % 3]
        min_val = float(np.min(X[:, idx]))
        max_val = float(np.max(X[:, idx]))
        mean_val = float(np.mean(X[:, idx]))
        val = col.slider(label=feature, min_value=min_val, max_value=max_val, value=mean_val, step=(max_val - min_val) / 100)
        input_data.append(val)

    submitted = st.form_submit_button("🔍 Predict")

if submitted:
    prediction = model.predict([input_data])[0]
    result = target_names[prediction].capitalize()

    st.success(f"🎯 **Prediction Result:** The tumor is **{result}**.")
    st.balloons()
