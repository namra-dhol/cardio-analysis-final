# import streamlit as st
# import pickle
# import pandas as pd
# import numpy as np
# from pathlib import Path
# from sklearn.metrics import accuracy_score
# from sklearn.model_selection import train_test_split
#
# # ------------------ PAGE CONFIG ------------------
# st.set_page_config(
#     page_title="Cardio ML Model Comparison",
#     layout="wide"
# )
# st.title("❤️ Cardio Disease Model Comparison Dashboard")
#
# # ------------------ BASE DIR ------------------
# BASE_DIR = Path(__file__).resolve().parent
#
# # ------------------ GLOBAL CSV LOADER (FIX) ------------------
# def load_csv_clean(path):
#     df = pd.read_csv(path)
#     # 🔥 GLOBAL FIX: drop index/unnamed columns everywhere
#     df = df.loc[:, ~df.columns.str.contains(r"^Unnamed")]
#     return df
#
# # ------------------ LOAD DATA ------------------
# @st.cache_data
# def load_data():
#     return load_csv_clean(BASE_DIR / "Preprocessed_cardio_dataset.csv")
#
# df = load_data()
#
# # ------------------ FEATURES / TARGET ------------------
# X = df.drop("cardio", axis=1)
# y = df["cardio"]
#
# # ------------------ TRAIN / TEST SPLIT ------------------
# X_train, X_test, y_train, y_test = train_test_split(
#     X, y, test_size=0.2, random_state=42
# )
#
# # ------------------ MODEL FILES ------------------
# model_files = {
#     "Logistic Regression": BASE_DIR / "Logistic Regression.pkl",
#     "KNN": BASE_DIR / "KNN.pkl",
#     "Decision Tree": BASE_DIR / "Decision Tree.pkl",
#     "Random Forest": BASE_DIR / "Random Forest.pkl",
# }
#
# # ------------------ LOAD MODEL ------------------
# @st.cache_resource
# def load_model(path):
#     with open(path, "rb") as file:
#         return pickle.load(file)
#
# # ------------------ EVALUATE MODELS ------------------
# results = []
#
# for name, path in model_files.items():
#     model_data = load_model(path)
#     model = model_data["model"]
#     scaler = model_data["scaler"]
#
#     # scale test data
#     X_test_scaled = scaler.transform(X_test)
#
#     # predict
#     y_pred = model.predict(X_test_scaled)
#
#     acc = accuracy_score(y_test, y_pred)
#
#     results.append({
#         "Model": name,
#         "Accuracy (%)": round(acc * 100, 2)
#     })
#
# results_df = pd.DataFrame(results).sort_values(
#     by="Accuracy (%)", ascending=False
# )
#
# # ------------------ UI: COMPARISON ------------------
# st.subheader("📊 Model Accuracy Comparison")
# st.dataframe(results_df, use_container_width=True)
#
# st.bar_chart(
#     results_df.set_index("Model")["Accuracy (%)"]
# )
#
# # ------------------ UI: PREDICTION ------------------
# st.write("### Enter Patient Details")
#
# age = st.number_input("Age (years)", 1, 120, 45, step=1)
#
# gender = st.selectbox(
#     "Gender",
#     options=[1, 2],
#     format_func=lambda x: "Male" if x == 1 else "Female"
# )
#
# height = st.number_input("Height (cm)", 100, 250, 165, step=1)
# weight = st.number_input("Weight (kg)", 30, 200, 70, step=1)
#
# # 🔥 BMI AUTO-CALCULATION
# height_m = height / 100
# bmi = round(weight / (height_m ** 2), 2)
#
# st.info(f"Calculated BMI: **{bmi}**")
#
# ap_hi = st.number_input("Systolic BP (ap_hi)", 80, 250, 120, step=1)
# ap_lo = st.number_input("Diastolic BP (ap_lo)", 40, 200, 80, step=1)
#
# cholesterol = st.selectbox(
#     "Cholesterol",
#     options=[1, 2, 3],
#     format_func=lambda x: {
#         1: "Normal",
#         2: "Above Normal",
#         3: "Well Above Normal"
#     }[x]
# )
#
# gluc = st.selectbox(
#     "Glucose",
#     options=[1, 2, 3],
#     format_func=lambda x: {
#         1: "Normal",
#         2: "Above Normal",
#         3: "Well Above Normal"
#     }[x]
# )
#
# smoke = st.selectbox("Smoking", [0, 1], format_func=lambda x: "No" if x == 0 else "Yes")
# alco = st.selectbox("Alcohol Intake", [0, 1], format_func=lambda x: "No" if x == 0 else "Yes")
# active = st.selectbox("Physically Active", [0, 1], format_func=lambda x: "No" if x == 0 else "Yes")
#
# input_array = np.array([[
#     age,
#     gender,
#     height,
#     weight,
#     bmi,
#     ap_hi,
#     ap_lo,
#     cholesterol,
#     gluc,
#     smoke,
#     alco,
#     active
# ]])
#
#
# # if st.button("Predict"):
# #     input_array = np.array(input_values).reshape(1, -1)
# #     input_scaled = scaler.transform(input_array)
# #     prediction = model.predict(input_scaled)[0]
# #
# #     if prediction == 1:
# #         st.error("⚠️ Cardio Disease Detected")
# #     else:
# #         st.success("✅ No Cardio Disease Detected")
# if st.button("Predict"):
#     input_scaled = scaler.transform(input_array)
#     prediction = model.predict(input_scaled)[0]
#
#     if prediction == 1:
#         st.error("⚠️ High Risk of Cardio Disease")
#     else:
#         st.success("✅ Low Risk of Cardio Disease")
#
import streamlit as st
import pickle
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

# ------------------ PAGE CONFIG ------------------
st.set_page_config(
    page_title="Cardio ML Model Comparison",
    layout="wide"
)
st.title("❤️ Cardio Disease Model Comparison Dashboard")

# ------------------ BASE DIR ------------------
BASE_DIR = Path(__file__).resolve().parent

# ------------------ GLOBAL CSV LOADER (FIX) ------------------
def load_csv_clean(path):
    df = pd.read_csv(path)
    df = df.loc[:, ~df.columns.str.contains(r"^Unnamed")]
    return df

# ------------------ LOAD DATA ------------------
@st.cache_data
def load_data():
    return load_csv_clean(BASE_DIR / "Preprocessed_cardio_dataset.csv")

df = load_data()

# ------------------ FEATURES / TARGET ------------------
X = df.drop("cardio", axis=1)
y = df["cardio"]

# ------------------ TRAIN / TEST SPLIT ------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ------------------ MODEL FILES ------------------
model_files = {
    "Logistic Regression": BASE_DIR / "Logistic Regression.pkl",
    "KNN": BASE_DIR / "KNN.pkl",
    "Decision Tree": BASE_DIR / "Decision Tree.pkl",
    "Random Forest": BASE_DIR / "Random Forest.pkl",
}

# ------------------ LOAD MODEL ------------------
@st.cache_resource
def load_model(path):
    with open(path, "rb") as file:
        return pickle.load(file)

# ------------------ EVALUATE MODELS ------------------
results = []
models_dict = {}  # Store models for later use

for name, path in model_files.items():
    model_data = load_model(path)
    model = model_data["model"]
    scaler = model_data["scaler"]

    # Store for later use
    models_dict[name] = {"model": model, "scaler": scaler}

    # scale test data
    X_test_scaled = scaler.transform(X_test)

    # predict
    y_pred = model.predict(X_test_scaled)

    acc = accuracy_score(y_test, y_pred)

    results.append({
        "Model": name,
        "Accuracy (%)": round(acc * 100, 2)
    })

results_df = pd.DataFrame(results).sort_values(
    by="Accuracy (%)", ascending=False
)

# ------------------ UI: COMPARISON ------------------
st.subheader("📊 Model Accuracy Comparison")
st.dataframe(results_df, use_container_width=True)

st.bar_chart(
    results_df.set_index("Model")["Accuracy (%)"]
)

# ------------------ UI: PREDICTION ------------------
st.write("---")
st.subheader("🔮 Make a Prediction")

# Model Selection
selected_model_name = st.selectbox(
    "Select Model for Prediction",
    options=list(models_dict.keys()),
    index=0  # Default to first model (best accuracy)
)

st.write("### Enter Patient Details")

col1, col2, col3 = st.columns(3)

with col1:
    age = st.number_input("Age (years)", 1, 120, 45, step=1)
    height = st.number_input("Height (cm)", 100, 250, 165, step=1)
    weight = st.number_input("Weight (kg)", 30, 200, 70, step=1)

with col2:
    gender = st.selectbox(
        "Gender",
        options=[1, 2],
        format_func=lambda x: "Male" if x == 1 else "Female"
    )
    ap_hi = st.number_input("Systolic BP (ap_hi)", 80, 250, 120, step=1)
    ap_lo = st.number_input("Diastolic BP (ap_lo)", 40, 200, 80, step=1)

with col3:
    cholesterol = st.selectbox(
        "Cholesterol",
        options=[1, 2, 3],
        format_func=lambda x: {
            1: "Normal",
            2: "Above Normal",
            3: "Well Above Normal"
        }[x]
    )
    gluc = st.selectbox(
        "Glucose",
        options=[1, 2, 3],
        format_func=lambda x: {
            1: "Normal",
            2: "Above Normal",
            3: "Well Above Normal"
        }[x]
    )

col4, col5, col6 = st.columns(3)

with col4:
    smoke = st.selectbox("Smoking", [0, 1], format_func=lambda x: "No" if x == 0 else "Yes")

with col5:
    alco = st.selectbox("Alcohol Intake", [0, 1], format_func=lambda x: "No" if x == 0 else "Yes")

with col6:
    active = st.selectbox("Physically Active", [0, 1], format_func=lambda x: "No" if x == 0 else "Yes")

# BMI AUTO-CALCULATION
height_m = height / 100
bmi = round(weight / (height_m ** 2), 2)

st.info(f"📊 Calculated BMI: **{bmi}**")

# Prepare input array with correct feature order
input_array = np.array([[
    age,
    gender,
    height,
    weight,
    ap_hi,
    ap_lo,
    cholesterol,
    gluc,
    smoke,
    alco,
    active,
    bmi  # BMI should be last
]])

# PREDICTION BUTTON
if st.button("🔍 Predict Risk", type="primary"):
    # Get the selected model and scaler
    selected_model = models_dict[selected_model_name]["model"]
    selected_scaler = models_dict[selected_model_name]["scaler"]

    # Scale and predict
    input_scaled = selected_scaler.transform(input_array)
    prediction = selected_model.predict(input_scaled)[0]
    prediction_proba = selected_model.predict_proba(input_scaled)[0]

    st.write("---")
    st.subheader(f"Results using {selected_model_name}")

    if prediction == 1:
        st.error(f"⚠️ **High Risk of Cardiovascular Disease**")
        st.write(f"Confidence: {prediction_proba[1]*100:.2f}%")
    else:
        st.success(f"✅ **Low Risk of Cardiovascular Disease**")
        st.write(f"Confidence: {prediction_proba[0]*100:.2f}%")

    # Show risk factors
    st.write("### Risk Factor Analysis")
    risk_factors = []

    if bmi > 30:
        risk_factors.append("🔴 High BMI (Obesity)")
    elif bmi > 25:
        risk_factors.append("🟡 Elevated BMI (Overweight)")

    if ap_hi > 140 or ap_lo > 90:
        risk_factors.append("🔴 High Blood Pressure")

    if cholesterol >= 2:
        risk_factors.append("🔴 Elevated Cholesterol")

    if gluc >= 2:
        risk_factors.append("🔴 Elevated Glucose")

    if smoke == 1:
        risk_factors.append("🔴 Smoking")

    if age > 55:
        risk_factors.append("🟡 Advanced Age")

    if active == 0:
        risk_factors.append("🟡 Lack of Physical Activity")

    if risk_factors:
        st.write("**Identified Risk Factors:**")
        for factor in risk_factors:
            st.write(f"- {factor}")
    else:
        st.write("✅ No major risk factors identified")