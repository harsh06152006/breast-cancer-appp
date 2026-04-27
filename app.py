import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier

# ==============================
# PAGE CONFIG (DARK + WIDE)
# ==============================
st.set_page_config(
    page_title="Cancer Prediction System",
    layout="wide"
)

# ==============================
# CUSTOM STYLING
# ==============================
st.markdown("""
<style>
body {
    background-color: #0e1117;
    color: white;
}
.stButton>button {
    background-color: #00adb5;
    color: white;
    font-size: 16px;
    border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)

# ==============================
# LOAD DEFAULT DATA
# ==============================
data = load_breast_cancer()
X = data.data
y = data.target
feature_names = data.feature_names

# Train model
model = RandomForestClassifier()
model.fit(X, y)

# ==============================
# TITLE
# ==============================
st.title("🧬 Breast Cancer Prediction Dashboard")
st.write("AI-based system for early cancer detection using machine learning")

# ==============================
# SIDEBAR
# ==============================
st.sidebar.header("Options")

mode = st.sidebar.radio("Select Mode", ["Manual Input", "Upload Dataset"])

# ==============================
# MODE 1: MANUAL INPUT
# ==============================
if mode == "Manual Input":
    st.subheader("Enter Tumor Details")

    col1, col2 = st.columns(2)

    with col1:
        radius = st.slider("Mean Radius", float(X[:,0].min()), float(X[:,0].max()))
        texture = st.slider("Mean Texture", float(X[:,1].min()), float(X[:,1].max()))
        perimeter = st.slider("Mean Perimeter", float(X[:,2].min()), float(X[:,2].max()))

    with col2:
        area = st.slider("Mean Area", float(X[:,3].min()), float(X[:,3].max()))
        smoothness = st.slider("Mean Smoothness", float(X[:,4].min()), float(X[:,4].max()))

    input_data = np.zeros((1, X.shape[1]))
    input_data[0][0] = radius
    input_data[0][1] = texture
    input_data[0][2] = perimeter
    input_data[0][3] = area
    input_data[0][4] = smoothness

    if st.button("🔍 Predict"):
        prediction = model.predict(input_data)
        probability = model.predict_proba(input_data)

        if prediction[0] == 1:
            st.success(f"✅ Benign ({probability[0][1]*100:.2f}%)")
        else:
            st.error(f"⚠️ Malignant ({probability[0][0]*100:.2f}%)")

# ==============================
# MODE 2: UPLOAD DATASET
# ==============================
elif mode == "Upload Dataset":
    st.subheader("Upload CSV File")

    file = st.file_uploader("Upload your dataset (.csv)", type=["csv"])

    if file is not None:
        df = pd.read_csv(file)
        st.write("Dataset Preview:")
        st.dataframe(df.head())

        if st.button("Run Prediction on Dataset"):
            try:
                predictions = model.predict(df.values)
                df['Prediction'] = predictions
                df['Prediction'] = df['Prediction'].map({0: 'Malignant', 1: 'Benign'})

                st.success("Prediction Completed ✅")
                st.dataframe(df.head())

            except:
                st.error("Dataset format mismatch. Ensure features match model.")

# ==============================
# FEATURE IMPORTANCE
# ==============================
st.subheader("📊 Feature Importance")

importance = model.feature_importances_

imp_df = pd.DataFrame({
    'Feature': feature_names,
    'Importance': importance
}).sort_values(by='Importance', ascending=False)

fig, ax = plt.subplots()
ax.barh(imp_df['Feature'][:10], imp_df['Importance'][:10])
ax.invert_yaxis()
st.pyplot(fig)

# ==============================
# FOOTER
# ==============================
st.markdown("---")
st.write("Developed using Streamlit | Data Science Project")