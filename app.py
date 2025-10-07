# app.py
import streamlit as st
import joblib
import numpy as np
import shap
import matplotlib.pyplot as plt
import pandas as pd
from preprocess import clean_text
import plotly.graph_objects as go

# --- Load Model & Vectorizer (Cached) ---
@st.cache_resource
def load_model():
    """Loads the saved model, vectorizer, and class names."""
    with open("mental_health_model.pkl", "rb") as f:
        saved_artifacts = joblib.load(f)
    model = saved_artifacts["model"]
    vectorizer = saved_artifacts["vectorizer"]
    classes = saved_artifacts.get("classes", model.classes_)
    return model, vectorizer, classes

model, vectorizer, classes = load_model()

# --- Page Configuration ---
st.set_page_config(
    page_title="PlayLit - Mental Health Insights",
    page_icon="🎭",
    layout="centered"
)

# --- Theme Management ---
if 'theme' not in st.session_state:
    st.session_state.theme = 'Dark'

with st.sidebar:
    st.header("Settings")
    is_light_mode = st.toggle(
        "Switch to Light Mode",
        value=(st.session_state.theme == 'Light')
    )
    if is_light_mode:
        st.session_state.theme = 'Light'
    else:
        st.session_state.theme = 'Dark'
    
    st.write("---") 

    st.header("❤️ Get Help")
    st.markdown("""
    If you or someone you know is struggling, please reach out. You are not alone.
    
    **Crisis Hotlines (India):**
    - **Vandrevala Foundation:** 9999666555
    - **iCALL Psychosocial Helpline:** 022-25521111
    
    **Online Resources:**
    - [The Live Love Laugh Foundation](https://www.thelovelivelaughfoundation.org/)
    - [NIMHANS](https://nimhans.ac.in/well-being-centre/)
    """)


# --- CSS Definitions ---
animation_keyframes = """
<style>
@keyframes moveShape {
    0% { transform: translate(0, 0) scale(1); } 25% { transform: translate(120px, -80px) scale(1.2); }
    50% { transform: translate(-100px, 150px) scale(0.8); } 75% { transform: translate(80px, -120px) scale(1.1); }
    100% { transform: translate(0, 0) scale(1); }
}
@keyframes moveSunbeam {
    0% { transform: translate(-20%, -20%) rotate(0deg); opacity: 0; }
    50% { opacity: 0.8; }
    100% { transform: translate(120%, 120%) rotate(45deg); opacity: 0; }
}
</style>
"""

css_dark = """
<style>
    body { background-color: #0A2D4F; }
    .stApp { background: transparent; color: #FFFFFF; font-family: 'Segoe UI', sans-serif; }
    .st-emotion-cache-1r6slb0 { background-color: rgba(10, 45, 79, 0.75); backdrop-filter: blur(10px); border-radius: 15px; padding: 2rem; box-shadow: 0 4px 15px rgba(0,0,0,0.4); border: 1px solid rgba(255, 255, 255, 0.2); }
    .title { color: #FFFFFF; font-size: 48px; font-weight: bold; text-align: center; text-shadow: 2px 2px 6px rgba(0,0,0,0.6); }
    .subtitle { color: #F0F2F6; font-size: 22px; text-align: center; margin-bottom: 2rem; text-shadow: 1px 1px 3px rgba(0,0,0,0.5); }
    h2, h3 { color: #FFFFFF; } .stMetric { background-color: rgba(255,255,255,0.1); border-radius: 10px; padding: 10px; } .stButton>button { background-color: #FE5F55; color: white; border-radius: 8px; border: none; font-weight: bold; } .stButton>button:hover { background-color: #e5534b; } .disclaimer { background-color: rgba(254, 95, 85, 0.2); border-left: 5px solid #FE5F55; color: #F0D5BB; }
    .animation-container { position: fixed; top: 0; left: 0; width: 100%; height: 100%; z-index: -1; overflow: hidden; }
    .shape { position: absolute; border-radius: 50%; filter: blur(150px); animation: moveShape 30s infinite ease-in-out alternate; opacity: 0.6; }
    .shape1 { background: #087E8B; width: 500px; height: 500px; top: -10%; left: -10%; } .shape2 { background: #FE5F55; width: 400px; height: 400px; top: 70%; left: 30%; animation-delay: 5s; } .shape3 { background: #087E8B; width: 350px; height: 350px; top: 20%; left: 80%; animation-delay: 10s; }
</style>
"""

css_light = """
<style>
    body { background-color: #F0F2F6; }
    .stApp { background: transparent; color: #0A2D4F; font-family: 'Segoe UI', sans-serif; }
    .st-emotion-cache-1r6slb0 { background-color: rgba(255, 255, 255, 0.7); backdrop-filter: blur(10px); border-radius: 15px; padding: 2rem; box-shadow: 0 4px 15px rgba(0,0,0,0.1); border: 1px solid #E0E0E0; }
    .title { color: #0A2D4F; font-size: 48px; font-weight: bold; text-align: center; }
    .subtitle { color: #4F6A87; font-size: 22px; text-align: center; margin-bottom: 2rem; }
    h2, h3 { color: #0A2D4F; }
    .stMetric { background-color: #FFFFFF; border: 1px solid #E0E0E0; border-radius: 10px; padding: 10px; }
    .stButton>button { background-color: #087E8B; color: white; border-radius: 8px; border: none; font-weight: bold; } .stButton>button:hover { background-color: #06656f; } .disclaimer { background-color: rgba(10, 45, 79, 0.1); border-left: 5px solid #0A2D4F; color: #4F6A87; }
    .animation-container { position: fixed; top: 0; left: 0; width: 100vw; height: 100vh; z-index: -1; overflow: hidden; }
    .shape { position: absolute; border-radius: 50%; filter: blur(100px); }
    .shape1 { background: #FFDAB9; width: 800px; height: 800px; animation: moveSunbeam 25s infinite linear; animation-delay: 0s; }
    .shape2 { background: #FFFACD; width: 600px; height: 600px; animation: moveSunbeam 25s infinite linear; animation-delay: 8s; }
    .shape3 { background: #ffefc1; width: 700px; height: 700px; animation: moveSunbeam 25s infinite linear; animation-delay: 16s; }
</style>
"""

# --- Inject HTML & CSS ---
st.markdown("""
<div class="animation-container">
    <div class="shape shape1"></div> <div class="shape shape2"></div> <div class="shape shape3"></div>
</div>
""", unsafe_allow_html=True)
st.markdown(animation_keyframes, unsafe_allow_html=True)

if st.session_state.theme == 'Dark':
    st.markdown(css_dark, unsafe_allow_html=True)
else:
    st.markdown(css_light, unsafe_allow_html=True)

# --- CORRECTED Function to display word influence ---
def display_word_influence(explainer, X_input_vectorized, feature_names):
    """Calculates and displays SHAP values from a 2D array in styled tables."""
    shap_values = explainer(X_input_vectorized)
    
    present_indices = X_input_vectorized.nonzero()[1]
    
    # --- BUG FIX STARTS HERE ---
    # The new shap_values.values is 2D (samples, features). We slice it accordingly.
    # The class_index is no longer needed because the output is simplified for binary models.
    filtered_shap = shap_values.values[0, present_indices].flatten()
    # --- BUG FIX ENDS HERE ---

    filtered_names = feature_names[present_indices]

    if len(filtered_names) == 0:
        st.info("No influential words were identified for this text.")
        return

    shap_df = pd.DataFrame({'Word': filtered_names, 'Influence Score': filtered_shap})
    
    # Separate into positive (increases risk) and negative (decreases risk)
    positive_shap = shap_df[shap_df['Influence Score'] > 0].sort_values('Influence Score', ascending=False).head(5)
    negative_shap = shap_df[shap_df['Influence Score'] < 0].sort_values('Influence Score', ascending=True).head(5)

    if not positive_shap.empty:
        st.markdown("##### Words Increasing Risk 📈")
        st.dataframe(positive_shap.style.format({'Influence Score': '{:+.3f}'}), use_container_width=True)

    if not negative_shap.empty:
        st.markdown("##### Words Decreasing Risk 📉")
        st.dataframe(negative_shap.style.format({'Influence Score': '{:+.3f}'}), use_container_width=True)


# --- App Header ---
st.markdown('<div class="title">🎭 PlayLit</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Analyze social media text for mental health risk indicators.</div>', unsafe_allow_html=True)

# --- Main Application Container ---
with st.container():
    st.subheader("✍️ Enter Text for Analysis")
    user_post = st.text_area("Your text goes here...", height=150, label_visibility="collapsed")
    if st.button("🔎 Analyze Text"):
        if not user_post.strip():
            st.warning("⚠️ Please enter some text to analyze.")
        else:
            cleaned_post = clean_text(user_post)
            X_input_vectorized = vectorizer.transform([cleaned_post])
            probs = model.predict_proba(X_input_vectorized)[0]
            suicide_class_index = np.where(classes == "suicide")[0][0]
            suicide_prob = probs[suicide_class_index]
            
            if suicide_prob < 0.3:
                risk_level, severity, explanation = "Low 🟢", "Normal", "Minimal risk indicators found."
            elif suicide_prob < 0.7:
                risk_level, severity, explanation = "Medium ⚠️", "Mild", "Shows some indicators; attention is advised."
            else:
                risk_level, severity, explanation = "High 🔴", "Severe", "Indicates strong risk factors; support may be needed."
            
            st.write("---")
            st.subheader("Analysis Results")
            
            col1, col2 = st.columns(2)
            col1.metric("Risk Level", risk_level)
            col2.metric("Predicted Severity", severity)

            text_color = 'white' if st.session_state.theme == 'Dark' else '#0A2D4F'
            gauge_fig = go.Figure(go.Indicator(
                mode="gauge+number", value=suicide_prob * 100,
                title={'text': "Risk Score", 'font': {'size': 20, 'color': text_color}},
                gauge={'axis': {'range': [None, 100], 'tickwidth': 1}, 'bar': {'color': "#FE5F55"}, 'bgcolor': "rgba(255, 255, 255, 0.1)", 'borderwidth': 2, 'bordercolor': "gray"},
                number={'suffix': "%", 'font': {'color': text_color, 'size': 30}}
            ))
            gauge_fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", height=300)
            st.plotly_chart(gauge_fig, use_container_width=True)

            if suicide_prob < 0.3:
                final_prediction_label = "Prediction: Not Suicidal"
                label_color = "#087E8B"
            else:
                final_prediction_label = "Prediction: Suicidal"
                label_color = "#FE5F55"
            
            st.markdown(
                f'<div style="text-align: center; font-size: 24px; font-weight: bold; color: {label_color}; margin-top: -20px; margin-bottom: 20px;">{final_prediction_label}</div>',
                unsafe_allow_html=True
            )

            st.info(f"**Explanation:** {explanation}")
            
            with st.expander("🔬 See Word-by-Word Analysis"):
                explainer = shap.LinearExplainer(model, vectorizer.transform([""]))
                feature_names = np.array(vectorizer.get_feature_names_out())
                # UPDATED: Call the function without 'probs' as it's no longer needed
                display_word_influence(explainer, X_input_vectorized, feature_names)

# --- Disclaimer ---
st.markdown("""
<div class="disclaimer">
    <p><strong>Disclaimer:</strong> This is an AI-powered tool and not a substitute for professional medical advice. If you or someone you know is in crisis, please seek immediate help from a mental health professional.</p>
</div>
""", unsafe_allow_html=True)