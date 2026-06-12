# app.py
import streamlit as st
import tensorflow as tf
import numpy as np
import pickle
import os
from sklearn.datasets import load_breast_cancer

# 1. Page Config
st.set_page_config(
    page_title="Breast Cancer ANN Diagnostics",
    page_icon="🔬",
    layout="wide"
)

# 2. Custom CSS
st.markdown("""
    <style>
        .stApp {
            background-color: #fafafa;
        }
        
        /* Gradient Heading */
        .gradient-heading {
            font-size: 3.2rem;
            font-weight: 900;
            background: linear-gradient(135deg, #06b6d4 0%, #4f46e5 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin: 0;
            padding-bottom: 10px;
        }
        
        .title-divider {
            height: 4px;
            background: linear-gradient(135deg, #06b6d4 0%, #4f46e5 100%);
            border-radius: 2px;
            margin-bottom: 30px;
        }
        
        /* Vivid Section Subheaders */
        .section-header-left {
            color: #0891b2; /* Teal-Cyan */
            font-weight: 800;
            font-size: 1.5rem;
            margin-bottom: 15px;
            border-left: 5px solid #0891b2;
            padding-left: 10px;
        }
        
        .section-header-right {
            color: #4f46e5; /* Indigo */
            font-weight: 800;
            font-size: 1.5rem;
            margin-bottom: 15px;
            border-left: 5px solid #4f46e5;
            padding-left: 10px;
        }

        /* Metric Dashboard Card */
        .prediction-card {
            background-color: #ffffff;
            border-radius: 12px;
            padding: 25px;
            box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.05);
            border: 2px solid #e2e8f0;
            text-align: center;
            margin-bottom: 25px;
        }
        .prediction-label {
            font-size: 0.9rem;
            color: #6b7280;
            text-transform: uppercase;
            font-weight: 700;
            letter-spacing: 0.05em;
        }
        .prediction-class {
            font-size: 2.6rem;
            font-weight: 900;
            color: #4f46e5; 
            margin: 10px 0;
            text-shadow: 1px 1px 2px rgba(79, 70, 229, 0.1);
        }
        .prediction-confidence {
            font-size: 1.25rem;
            color: #0d9488;
            font-weight: 700;
        }

        /* Sidebar Badge Styling */
        .sidebar-badge {
            background-color: #e0f2fe;
            color: #0369a1;
            padding: 8px 12px;
            border-radius: 20px;
            font-weight: 600;
            font-size: 0.9rem;
            margin-bottom: 8px;
            display: inline-block;
            width: 100%;
            border-left: 4px solid #0284c7;
        }
    </style>
""", unsafe_allow_html=True)

# 3. Load Breast Cancer Base Info
@st.cache_resource
def get_dataset_metadata():
    data = load_breast_cancer()
    # Compute feature means to act as baseline fill values
    feature_means = np.mean(data.data, axis=0)
    return list(data.feature_names), feature_means, list(data.target_names)

FEATURE_NAMES, FEATURE_MEANS, TARGET_NAMES = get_dataset_metadata()

CLASS_MAPPING = {
    'malignant': '🔴 Malignant (Cancerous)',
    'benign': '🟢 Benign (Non-Cancerous)'
}

# Patient Profile Presets (Key values for mean radius, mean texture, mean perimeter, mean area, mean concavity)
PRESETS = {
    "Manual (Tweak with Sliders)": None,
    "Profile A (Likely Benign)": [11.5, 14.2, 73.8, 402.0, 0.03],
    "Profile B (Likely Malignant)": [20.2, 22.4, 135.1, 1275.0, 0.28]
}

# 4. Artifact Loaders
@st.cache_resource
def load_artifacts():
    model_path = 'cancer_model.h5'
    scaler_path = 'cancer_scaler.pkl'
    if os.path.exists(model_path) and os.path.exists(scaler_path):
        model = tf.keras.models.load_model(model_path)
        with open(scaler_path, 'rb') as f:
            scaler = pickle.load(f)
        return model, scaler
    return None, None

model, scaler = load_artifacts()

# 5. Sidebar Navigation
with st.sidebar:
    st.markdown("<h2 style='color: #0891b2; font-weight:800;'>Diagnostics Panel</h2>", unsafe_allow_html=True)
    st.divider()
    st.markdown("<p style='color: #4b5563; font-weight: 600;'>Diagnosis Classes:</p>", unsafe_allow_html=True)
    for category in CLASS_MAPPING.values():
        st.markdown(f'<div class="sidebar-badge">{category}</div>', unsafe_allow_html=True)
    st.divider()
    st.caption("Architecture: 30-Input feedforward ANN")

# 6. Main Header Layout
st.markdown('<h1 class="gradient-heading">Wisconsin Breast Cancer Diagnostics</h1>', unsafe_allow_html=True)
st.markdown('<div class="title-divider"></div>', unsafe_allow_html=True)

if model is None or scaler is None:
    st.error("🚨 **Model or Scaler missing.** Workfile parameters could not be found. Please execute `model_training.py` first.")
else:
    col_left, col_right = st.columns([1, 1], gap="large")

    with col_left:
        st.markdown('<div class="section-header-left">📥 Input Parameters</div>', unsafe_allow_html=True)
        
        preset_choice = st.selectbox(
            "Select a pre-filled patient diagnostic profile:",
            options=list(PRESETS.keys())
        )
        
        # Default starting values based on chosen preset or standard averages
        defaults = PRESETS[preset_choice] if PRESETS[preset_choice] is not None else [14.1, 19.2, 91.9, 654.8, 0.08]
        
        st.markdown("##### Key Nuclei Characteristics")
        m_radius = st.slider("Mean Radius", min_value=6.0, max_value=30.0, value=defaults[0], step=0.1)
        m_texture = st.slider("Mean Texture", min_value=9.0, max_value=40.0, value=defaults[1], step=0.1)
        m_perimeter = st.slider("Mean Perimeter", min_value=43.0, max_value=190.0, value=defaults[2], step=0.1)
        m_area = st.slider("Mean Area", min_value=140.0, max_value=2500.0, value=defaults[3], step=1.0)
        m_concavity = st.slider("Mean Concavity", min_value=0.0, max_value=0.5, value=defaults[4], step=0.01)
        
        # Build features array (substitute key slider features, use average values for the other 25 features)
        input_data = np.copy(FEATURE_MEANS)
        input_data[0] = m_radius
        input_data[1] = m_texture
        input_data[2] = m_perimeter
        input_data[3] = m_area
        input_data[6] = m_concavity
        
        raw_features = np.expand_dims(input_data, axis=0)

    with col_right:
        st.markdown('<div class="section-header-right">📊 Classification Output</div>', unsafe_allow_html=True)
        
        # Scale input vectors
        scaled_features = scaler.transform(raw_features)
        
        # Run inference
        preds = model.predict(scaled_features)[0]
        best_match_idx = np.argmax(preds)
        label_name = TARGET_NAMES[best_match_idx] # 'malignant' or 'benign'
        display_label = CLASS_MAPPING[label_name]
        confidence_score = preds[best_match_idx] * 100
        
        # Primary prediction display card
        st.markdown(f"""
            <div class="prediction-card">
                <div class="prediction-label">Top Predicted Classification</div>
                <div class="prediction-class">{display_label.upper()}</div>
                <div class="prediction-confidence">Confidence Match: {confidence_score:.2f}%</div>
            </div>
        """, unsafe_allow_html=True)
        
        # Category breakdowns
        st.markdown("<h4 style='color: #1f2937; font-weight: 700;'>Probability Distribution</h4>", unsafe_allow_html=True)
        for i, score in enumerate(preds):
            class_name_key = TARGET_NAMES[i]
            class_tag = CLASS_MAPPING[class_name_key]
            col_txt, col_pb = st.columns([2, 5])
            with col_txt:
                if i == best_match_idx:
                    st.markdown(f"<span style='color: #4f46e5; font-weight: 800;'>{class_tag}</span>", unsafe_allow_html=True)
                else:
                    st.markdown(f"<span style='color: #4b5563; font-weight: 500;'>{class_tag}</span>", unsafe_allow_html=True)
            with col_pb:
                if i == best_match_idx:
                    st.progress(float(score), text=f"Match — {score*100:.1f}%")
                else:
                    st.progress(float(score), text=f"{score*100:.1f}%")