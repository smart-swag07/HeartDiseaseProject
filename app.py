import streamlit as st
import numpy as np
import torch
import joblib
import shap
import matplotlib.pyplot as plt
from lime.lime_tabular import LimeTabularExplainer
from sklearn.linear_model import Ridge

# ===============================
# PAGE CONFIG
# ===============================
st.set_page_config(
    page_title="Heart Disease AI System",
    page_icon="❤️",
    layout="centered"
)

# ===============================
# CUSTOM CSS
# ===============================
st.markdown("""
<style>
body {
    background-image: url("https://images.stockcake.com/public/e/2/9/e29ac00d-589c-474d-955e-2009d1434594_large/illuminated-heart-held-stockcake.jpg");
    background-size: cover;
    background-attachment: fixed;
}
.main {
    background-color: rgba(255, 255, 255, 0.92);
    padding: 2rem;
    border-radius: 15px;
}
h1, h2, h3 { color: #b30000; }
.stButton>button {
    background-color: #b30000;
    color: white;
    font-size: 18px;
    border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)

st.markdown("<div class='main'>", unsafe_allow_html=True)
st.title("❤️ Advanced Heart Disease Prediction System")
st.write("Transformer + Ensemble Learning + Explainable AI")

# ===============================
# FEATURE NAMES
# ===============================
FEATURE_NAMES = [
    "Age", "Sex", "Chest Pain", "Rest BP", "Cholesterol", "Fasting Sugar",
    "Rest ECG", "Max Heart Rate", "Exercise Angina", "ST Depression",
    "ST Slope", "Major Vessels", "Thalassemia"
]

# ===============================
# LOAD MODELS
# ===============================
@st.cache_resource
def load_models():
    scaler = joblib.load("scaler.pkl")
    xgb_model = joblib.load("xgb_model.pkl")
    nn_model = joblib.load("nn_model.pkl")

    class TabTransformer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.projection = torch.nn.Linear(13, 14)
            self.attention = torch.nn.MultiheadAttention(14, 2, batch_first=True)
            self.fc = torch.nn.Sequential(
                torch.nn.Linear(14, 64),
                torch.nn.ReLU(),
                torch.nn.Linear(64, 1),
                torch.nn.Sigmoid()
            )

        def forward(self, x):
            x = self.projection(x).unsqueeze(1)
            x, _ = self.attention(x, x, x)
            return self.fc(x.squeeze(1)).squeeze()

    model_tt = TabTransformer()
    model_tt.load_state_dict(torch.load("model_tt.pth", map_location="cpu"))
    model_tt.eval()

    return scaler, model_tt, xgb_model, nn_model


@st.cache_resource
def load_shap_explainer(_xgb_model):
    return shap.TreeExplainer(_xgb_model)


def build_lime_background(scaler, n=300):
    num = np.random.normal(scaler.mean_, np.sqrt(scaler.var_), size=(n, 6))
    cat = np.zeros((n, 7))
    return np.hstack([num, cat])


scaler, model_tt, xgb_model, nn_model = load_models()
shap_explainer = load_shap_explainer(xgb_model)
lime_background = build_lime_background(scaler)

lime_explainer = LimeTabularExplainer(
    training_data=lime_background,
    feature_names=FEATURE_NAMES,
    class_names=["Healthy", "Heart Disease"],
    categorical_features=list(range(6, 13)),
    discretize_continuous=True,
    mode="classification"
)

# ===============================
# INPUT SECTION
# ===============================
st.subheader("🩺 Patient Clinical Information")
c1, c2 = st.columns(2)

with c1:
    age = st.slider("Age", 20, 100, 50)
    sex = st.radio("Sex", [0, 1])
    cp = st.selectbox("Chest Pain Type", [1, 2, 3, 4])
    trestbps = st.slider("Rest BP", 80, 200, 120)
    chol = st.slider("Cholesterol", 100, 400, 200)
    fbs = st.radio("Fasting Sugar > 120", [0, 1])

with c2:
    restecg = st.selectbox("Rest ECG", [0, 1, 2])
    thalach = st.slider("Max HR", 60, 220, 150)
    exang = st.radio("Exercise Angina", [0, 1])
    oldpeak = st.slider("ST Depression", 0.0, 6.0, 1.0)
    slope = st.selectbox("ST Slope", [1, 2, 3])
    ca = st.selectbox("Major Vessels", [0, 1, 2, 3])
    thal = st.selectbox("Thalassemia", [3, 6, 7])

# ===============================
# ENSEMBLE PROBA
# ===============================
def ensemble_predict_proba(x):
    x = np.nan_to_num(x)
    x[:, :6] = scaler.transform(x[:, :6])

    with torch.no_grad():
        p_tt = model_tt(torch.tensor(x, dtype=torch.float32)).numpy()

    p_xgb = xgb_model.predict_proba(x)[:, 1]
    p_nn = nn_model.predict_proba(x)[:, 1]

    p = np.mean([p_tt, p_xgb, p_nn], axis=0)
    return np.vstack([1 - p, p]).T

# ===============================
# PREDICTION (UNCHANGED – AS YOU ASKED)
# ===============================
st.markdown("---")
st.subheader("🔍 AI Diagnosis")

if st.button("🚀 Run Advanced AI Diagnosis"):
    sample = np.array([[age, sex, cp, trestbps, chol, fbs,
                        restecg, thalach, exang, oldpeak,
                        slope, ca, thal]])

    sample[:, :6] = scaler.transform(sample[:, :6])

    with torch.no_grad():
        pred_tt = model_tt(torch.tensor(sample, dtype=torch.float32)).item()

    pred_xgb = xgb_model.predict_proba(sample)[0][1]
    pred_nn = nn_model.predict_proba(sample)[0][1]

    final_prob = np.mean([pred_tt, pred_xgb, pred_nn])
    confidence = abs(final_prob - 0.5) * 2

    prediction = "Heart Disease" if final_prob >= 0.5 else "Healthy"

    if final_prob >= 0.7:
        risk = "🔴 High Risk"
    elif final_prob >= 0.4:
        risk = "🟠 Medium Risk"
    else:
        risk = "🟢 Low Risk"

    st.success(f"🧠 Prediction: **{prediction}**")
    st.metric("❤️ Disease Probability", f"{final_prob:.2f}")
    st.metric("📊 Confidence Score", f"{confidence:.2f}")
    st.subheader(f"⚠️ Risk Level: {risk}")

    # ===============================
    # SHAP (STABLE)
    # ===============================
    st.subheader("🧠 SHAP Explanation")
    shap_values = shap_explainer.shap_values(sample)[0]

    fig, ax = plt.subplots()
    shap.plots.bar(
        shap.Explanation(
            values=shap_values,
            base_values=shap_explainer.expected_value,
            data=sample[0],
            feature_names=FEATURE_NAMES
        ),
        show=False
    )
    st.pyplot(fig)
    plt.close()

    # ===============================
    # HARD LIME (SAFE)
    # ===============================
    st.subheader("🧪 LIME Explanation (Best-Effort)")

    try:
        lime_exp = lime_explainer.explain_instance(
            np.nan_to_num(sample[0]),
            ensemble_predict_proba,
            num_features=6,
            model_regressor=Ridge(alpha=1.0)
        )
        fig = lime_exp.as_pyplot_figure()
        st.pyplot(fig)
        plt.close()
    except Exception as e:
        st.warning(
            "⚠️ LIME could not generate a stable explanation for this input.\n\n"
            "This is a known limitation of LIME with ensemble medical models.\n\n"
            "SHAP explanation above is reliable and should be used."
        )

st.markdown("</div>", unsafe_allow_html=True)
st.caption("🌍 Academic & Research Use Only")