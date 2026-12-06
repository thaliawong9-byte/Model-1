from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import xgboost as xgb


# =========================================================
# 1. CONFIGURATION
# =========================================================
ROOT = Path(__file__).parent
BUNDLE_PATH = ROOT / "artifacts" / "model_bundle.joblib"

st.set_page_config(
    page_title="Model 1 | Hospital Readmission Risk",
    page_icon="🏥",
    layout="wide",
)


# =========================================================
# 2. CUSTOM CSS
#    Semua CSS harus berada di dalam satu blok <style>.
# =========================================================
st.markdown(
    """
    <style>
    :root {
        --navy: #102A56;
        --blue: #1E5AA8;
        --yellow: #FFD447;
        --pale: #FFF8DF;
        --text: #172B4D;
    }

    .stApp,
    [data-testid="stAppViewContainer"] {
        background: linear-gradient(135deg, #F5F8FC 0%, #FFFDF5 100%);
        color: var(--text);
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: var(--navy);
    }

    [data-testid="stSidebar"] * {
        color: #FFFFFF !important;
    }

    /* Main content typography */
    h1, h2, h3, h4 {
        color: var(--navy) !important;
    }

    [data-testid="stAppViewContainer"] .main p,
    [data-testid="stAppViewContainer"] .main li {
        color: var(--text);
    }

    /* Widget labels */
    [data-testid="stWidgetLabel"] p,
    [data-testid="stWidgetLabel"] label,
    .stRadio label,
    .stSelectbox label,
    .stNumberInput label,
    .stTextInput label,
    .stFileUploader label {
        color: var(--text) !important;
        font-weight: 600 !important;
    }

    /* Input fields: gunakan background putih dan teks gelap agar terbaca */
    input, textarea,
    [data-testid="stNumberInput"] input,
    [data-testid="stTextInput"] input,
    [data-testid="stDateInput"] input {
        background-color: #FFFFFF !important;
        color: #172B4D !important;
        -webkit-text-fill-color: #172B4D !important;
        border-color: #C9D4E3 !important;
    }

    /* Selectbox: field yang dipilih */
    [data-baseweb="select"] > div {
        background-color: #FFFFFF !important;
        border: 1px solid #C9D4E3 !important;
        color: #172B4D !important;
    }

    [data-baseweb="select"] input,
    [data-baseweb="select"] [role="combobox"],
    [data-baseweb="select"] [data-testid="stMarkdownContainer"],
