import streamlit as st
import pickle
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

# ------------------ PAGE CONFIG ------------------
st.set_page_config(
    page_title="CardioCare AI | Heart Disease Analytics",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for Professional Look
st.markdown("""
<style>
    .main {
        background-color: #f8f9fa;
    }
    .stButton>button {
        width: 100%;
        border-radius: 5px;
        height: 3em;
        background-color: #ff4b4b;
        color: white;
    }
    .prediction-card {
        padding: 20px;
        border-radius: 10px;
        background-color: white;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        margin-bottom: 20px;
    }
    .report-header {
        color: #1e3a8a;
        border-bottom: 2px solid #1e3a8a;
        padding-bottom: 10px;
    }
</style>
""", unsafe_allow_html=True)

# ------------------ BASE DIR & CONSTANTS ------------------
BASE_DIR = Path(__file__).resolve().parent

# ------------------ HELPERS ------------------
@st.cache_data
def load_data():
    df = pd.read_csv(BASE_DIR / "Preprocessed_cardio_dataset.csv")
    df = df.loc[:, ~df.columns.str.contains(r"^Unnamed")]
    return df

@st.cache_resource
def load_model(path):
    with open(path, "rb") as file:
        return pickle.load(file)

def get_risk_color(score):
    if score < 30: return "green"
    if score < 70: return "orange"
    return "red"

# ------------------ DATA & MODELS ------------------
df = load_data()
X = df.drop("cardio", axis=1)
y = df["cardio"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model_files = {
    "Logistic Regression": BASE_DIR / "Logistic Regression.pkl",
    "KNN": BASE_DIR / "KNN.pkl",
    "Decision Tree": BASE_DIR / "Decision Tree.pkl",
}

# ------------------ SIDEBAR NAVIGATION ------------------
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/822/822143.png", width=100)
    st.title("CardioCare AI")
    st.markdown("---")
    menu = st.radio(
        "Navigation",
        ["🏠 Dashboard", "🔍 Predict Risk", "📊 Data Analytics", "ℹ️ About"],
        index=0
    )
    st.markdown("---")
    st.info("This tool uses machine learning to predict cardiovascular risk based on patient clinical data.")

# ------------------ PAGE: DASHBOARD ------------------
if menu == "🏠 Dashboard":
    st.title("🚀 Model Performance Dashboard")
    st.write("Overview of trained models and their accuracy on the testing dataset.")

    results = []
    models_dict = {}

    cols = st.columns(len(model_files))
    
    for i, (name, path) in enumerate(model_files.items()):
        model_data = load_model(path)
        model = model_data["model"]
        scaler = model_data["scaler"]
        
        models_dict[name] = {"model": model, "scaler": scaler}
        
        X_test_scaled = scaler.transform(X_test)
        y_pred = model.predict(X_test_scaled)
        acc = accuracy_score(y_test, y_pred)
        
        results.append({"Model": name, "Accuracy (%)": round(acc * 100, 2)})
        
        with cols[i]:
            st.metric(label=name, value=f"{round(acc * 100, 1)}%", delta="Verified")

    results_df = pd.DataFrame(results).sort_values(by="Accuracy (%)", ascending=False)

    col_chart, col_table = st.columns([2, 1])
    
    with col_chart:
        fig = px.bar(results_df, x="Model", y="Accuracy (%)", color="Accuracy (%)",
                     title="Model Accuracy Comparison", color_continuous_scale="RdBu")
        st.plotly_chart(fig, use_container_width=True)
    
    with col_table:
        st.write("### leaderboard")
        st.table(results_df)

# ------------------ PAGE: PREDICT RISK ------------------
elif menu == "🔍 Predict Risk":
    st.title("🔍 Patient Risk Assessment")
    st.write("Fill in the patient details below to estimate cardiovascular risk.")

    # Model Selection in Sidebar for this page
    selected_model_name = st.selectbox("Select Intelligence Engine", list(model_files.keys()))
    
    model_data = load_model(model_files[selected_model_name])
    model = model_data["model"]
    scaler = model_data["scaler"]

    with st.container():
        st.markdown('<div class="prediction-card">', unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3)
        
        with c1:
            st.markdown("##### 👤 Demographics")
            age = st.number_input("Age (Years)", 1, 120, 45)
            gender = st.selectbox("Gender", [1, 2], format_func=lambda x: "Male" if x == 1 else "Female")
            height = st.number_input("Height (cm)", 100, 250, 170)
            weight = st.number_input("Weight (kg)", 30, 200, 75)
        
        with c2:
            st.markdown("##### 🩸 Clinical Vitals")
            ap_hi = st.number_input("Systolic BP (ap_hi)", 80, 250, 120)
            ap_lo = st.number_input("Diastolic BP (ap_lo)", 40, 150, 80)
            cholesterol = st.selectbox("Cholesterol Level", [1, 2, 3], 
                                     format_func=lambda x: ["Normal", "Above Normal", "High"][x-1])
            gluc = st.selectbox("Glucose Level", [1, 2, 3], 
                               format_func=lambda x: ["Normal", "Above Normal", "High"][x-1])

        with c3:
            st.markdown("##### 🚬 Lifestyle Factors")
            smoke = st.radio("Smoking Habit", [0, 1], format_func=lambda x: "No" if x == 0 else "Yes", horizontal=True)
            alco = st.radio("Alcohol Intake", [0, 1], format_func=lambda x: "No" if x == 0 else "Yes", horizontal=True)
            active = st.radio("Physical Activity", [0, 1], format_func=lambda x: "No" if x == 0 else "Yes", horizontal=True)
        
        # BMI Calculation
        bmi = round(weight / ((height/100)**2), 2)
        st.markdown(f"**Computed BMI:** `{bmi}`")
        st.markdown('</div>', unsafe_allow_html=True)

    if st.button("🚀 Analyze Risk"):
        # Features: age, gender, height, weight, ap_hi, ap_lo, cholesterol, gluc, smoke, alco, active, bmi
        input_data = np.array([[age, gender, height, weight, ap_hi, ap_lo, cholesterol, gluc, smoke, alco, active, bmi]])
        input_scaled = scaler.transform(input_data)
        
        prediction = model.predict(input_scaled)[0]
        prob = model.predict_proba(input_scaled)[0][1] * 100

        st.markdown("---")
        res_col1, res_col2 = st.columns([1, 2])
        
        with res_col1:
            st.markdown("### Result")
            if prediction == 1:
                st.error("⚠️ HIGH RISK DETECTED")
                st.markdown(f"The model predicts a **{prob:.1f}%** probability of cardiovascular disease.")
            else:
                st.success("✅ LOW RISK DETECTED")
                st.markdown(f"The model predicts a **{prob:.1f}%** probability of cardiovascular disease.")
            
            # Gauge Chart
            fig = go.Figure(go.Indicator(
                mode = "gauge+number",
                value = prob,
                domain = {'x': [0, 1], 'y': [0, 1]},
                title = {'text': "Risk Percentage"},
                gauge = {
                    'axis': {'range': [None, 100]},
                    'bar': {'color': get_risk_color(prob)},
                    'steps': [
                        {'range': [0, 30], 'color': "lightgreen"},
                        {'range': [30, 70], 'color': "yellow"},
                        {'range': [70, 100], 'color': "salmon"}],
                }
            ))
            fig.update_layout(height=250, margin=dict(l=20, r=20, t=50, b=20))
            st.plotly_chart(fig, use_container_width=True)

        with res_col2:
            st.markdown("### 📋 Clinical Summary")
            risk_points = []
            if ap_hi > 140 or ap_lo > 90: risk_points.append("Hypertension detected.")
            if cholesterol > 1: risk_points.append("Elevated cholesterol levels.")
            if bmi > 25: risk_points.append(f"Overweight BMI ({bmi}).")
            if smoke: risk_points.append("Active smoker.")
            
            if risk_points:
                for p in risk_points: st.write(f"- {p}")
            else:
                st.write("No major clinical risk factors identified from vitals.")
            
            st.markdown("---")
            st.markdown("##### � Recommendations")
            if prediction == 1:
                st.warning("Immediate consultation with a cardiologist is recommended. Monitor blood pressure daily and consider a low-sodium diet.")
            else:
                st.info("Maintain a healthy lifestyle with at least 30 minutes of physical activity daily and routine checkups.")

# ------------------ PAGE: ANALYTICS ------------------
elif menu == "📊 Data Analytics":
    st.title("📊 Population Health Insights")
    st.write("Exploratory analysis of the historical cardio dataset used for training.")

    tab1, tab2, tab3 = st.tabs(["Distributions", "Correlations", "Risk Factors"])
    
    with tab1:
        c1, c2 = st.columns(2)
        with c1:
            fig = px.histogram(df, x="age", color="cardio", title="Age Distribution vs Cardio Risk", barmode='group')
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            fig = px.box(df, x="cardio", y="BMI", title="BMI vs Cardio Risk", color="cardio")
            st.plotly_chart(fig, use_container_width=True)

    with tab2:
        st.write("### Feature correlation heatmap")
        corr = df.corr()
        fig = px.imshow(corr, text_auto=True, aspect="auto", title="Feature Correlation Matrix", color_continuous_scale='RdBu_r')
        st.plotly_chart(fig, use_container_width=True)

    with tab3:
        st.write("### Key Risk Drivers")
        # Let's show avg blood pressure for cardio vs non-cardio
        avg_vitals = df.groupby('cardio')[['ap_hi', 'ap_lo', 'cholesterol']].mean().reset_index()
        fig = px.bar(avg_vitals, x="cardio", y=["ap_hi", "ap_lo"], barmode="group", title="Average Blood Pressure by Cardio Outcome")
        st.plotly_chart(fig, use_container_width=True)

# ------------------ PAGE: ABOUT ------------------
elif menu == "ℹ️ About":
    st.title("ℹ️ Project Information")
    
    st.markdown("""
    ### 🏥 About CardioCare AI
    This application is a clinical decision support tool designed to assist healthcare professionals in early identification of cardiovascular diseases using Machine Learning.
    
    #### 🛠️ Technology Stack
    - **Frontend:** Streamlit
    - **Backend:** Python (Scikit-Learn, Pandas, NumPy)
    - **Visualization:** Plotly, Matplotlib
    - **Models:** Logistic Regression, KNN, Decision Trees
    
    #### 📝 Data Attribution
    The models are trained on a cardiovascular disease dataset containing over 70,000 patient records.
    
    #### ⚠️ Disclaimer
    *This tool is for educational and research purposes only. It is not a substitute for professional medical advice, diagnosis, or treatment.*
    
    #### 👨‍💻 Developed By

    Namra Dhol
    """)
    
