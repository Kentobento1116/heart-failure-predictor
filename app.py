import streamlit as st
import joblib
import pandas as pd

st.set_page_config(page_title="Heart Failure Risk Predictor", page_icon="❤️")

@st.cache_resource
def load_model():
    return joblib.load("model.joblib")

model = load_model()

st.title("Heart Failure Risk Predictor")
st.write(
    "Educational project built on 299 real heart-failure patient records. "
    "**This is not medical advice and must never be used for real clinical decisions.**"
)

age = st.slider("Age (years)", min_value=40, max_value=95, value=60, step=1)
ejection_fraction = st.slider("Ejection fraction (%)", min_value=14, max_value=80, value=38, step=1)
serum_creatinine = st.number_input("Serum creatinine (mg/dL)", min_value=0.1, max_value=10.0, value=1.1, step=0.1)

if st.button("Predict Risk", type="primary"):
    patient_data = pd.DataFrame([{
        "age": age,
        "ejection_fraction": ejection_fraction,
        "serum_creatinine": serum_creatinine
    }])
    prob = model.predict_proba(patient_data)[0][1]
    if prob >= 0.5:
        st.error(f"**Higher Risk** ({prob:.1%} estimated risk of death recorded during follow-up)")
    else:
        st.success(f"**Lower Risk** ({prob:.1%} estimated risk of death recorded during follow-up)")