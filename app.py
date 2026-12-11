from pathlib import Path
import re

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

    /* CSV uploader: kontras tinggi agar tombol dan teks file terlihat */
    [data-testid="stFileUploaderDropzone"] {
        background-color: #FFFFFF !important;
        border: 2px dashed #1E5AA8 !important;
        border-radius: 12px !important;
    }

    [data-testid="stFileUploaderDropzone"] * {
        color: #172B4D !important;
        -webkit-text-fill-color: #172B4D !important;
    }

    [data-testid="stFileUploaderDropzone"] button {
        background-color: #1E5AA8 !important;
        border: 1px solid #1E5AA8 !important;
        border-radius: 8px !important;
    }

    [data-testid="stFileUploaderDropzone"] button,
    [data-testid="stFileUploaderDropzone"] button * {
        color: #FFFFFF !important;
        -webkit-text-fill-color: #FFFFFF !important;
        font-weight: 700 !important;
    }

    [data-testid="stFileUploader"] small,
    [data-testid="stFileUploader"] [data-testid="stMarkdownContainer"],
    [data-testid="stFileUploader"] span {
        color: #172B4D !important;
        -webkit-text-fill-color: #172B4D !important;
    }

    [data-testid="stFileUploader"] section {
        background-color: #FFFFFF !important;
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
    [data-baseweb="select"] span {
        color: #172B4D !important;
        -webkit-text-fill-color: #172B4D !important;
    }

    /* Dropdown menu dan semua pilihan saat dibuka */
    [data-baseweb="popover"],
    [data-baseweb="menu"],
    [role="listbox"] {
        background-color: #FFFFFF !important;
    }

    [role="option"] {
        background-color: #FFFFFF !important;
        color: #172B4D !important;
        -webkit-text-fill-color: #172B4D !important;
    }

    [role="option"]:hover,
    [role="option"][aria-selected="true"] {
        background-color: #EAF1FF !important;
        color: #102A56 !important;
    }

    /* Number input +/- dan border */
    [data-testid="stNumberInput"] [data-baseweb="input"],
    [data-testid="stTextInput"] [data-baseweb="input"] {
        background-color: #FFFFFF !important;
        border-color: #C9D4E3 !important;
    }

    [data-testid="stNumberInput"] button {
        background-color: #F1F5FA !important;
        color: #102A56 !important;
    }

    /* Hero */
    .hero {
        background: linear-gradient(110deg, #102A56, #1E5AA8);
        padding: 1.45rem 1.7rem;
        border-radius: 18px;
        margin-bottom: 1rem;
    }

    .hero h1 {
        color: #FFFFFF !important;
        margin: 0;
        font-size: 2rem;
    }

    .hero p {
        color: #EAF1FF !important;
        margin: .45rem 0 0 0;
    }

    /* KPI cards */
    .kpi {
        background: #FFFFFF;
        border: 1px solid #E5EAF2;
        border-left: 5px solid var(--yellow);
        border-radius: 14px;
        padding: 1rem;
    }

    .kpi .label {
        color: #61718A;
        font-size: .83rem;
    }

    .kpi .value {
        color: var(--navy);
        font-size: 1.5rem;
        font-weight: 750;
    }

    /* Buttons */
    .stButton > button,
    .stFormSubmitButton > button,
    .stDownloadButton > button {
        background: var(--blue);
        color: #FFFFFF !important;
        border: 0;
        border-radius: 10px;
        font-weight: 650;
    }

    .stButton > button:hover,
    .stFormSubmitButton > button:hover,
    .stDownloadButton > button:hover {
        background: var(--navy);
        color: #FFFFFF !important;
    }

    /* Note box */
    .note {
        background: var(--pale);
        border-left: 4px solid var(--yellow);
        padding: .8rem 1rem;
        border-radius: 8px;
        color: #4D4A3C !important;
    }

    /* Dataframe */
    [data-testid="stDataFrame"] {
        border: 1px solid #E5EAF2;
        border-radius: 10px;
    }

    /* Hasil prediksi: pastikan label dan angka KPI kontras di light/dark theme */
    [data-testid="stMetric"],
    [data-testid="stMetricLabel"],
    [data-testid="stMetricValue"],
    [data-testid="stMetricDelta"] {
        color: #102A56 !important;
        -webkit-text-fill-color: #102A56 !important;
        opacity: 1 !important;
    }

    [data-testid="stMetricLabel"] *,
    [data-testid="stMetricValue"] *,
    [data-testid="stMetricDelta"] * {
        color: #102A56 !important;
        -webkit-text-fill-color: #102A56 !important;
        opacity: 1 !important;
    }

    .result-kpi {
        background: #FFFFFF !important;
        border: 1px solid #D8E1EF;
        border-left: 5px solid #FFD447;
        border-radius: 13px;
        padding: 15px 18px;
        min-height: 108px;
        box-shadow: 0 2px 8px rgba(16, 42, 86, .06);
    }

    .result-kpi-label {
        color: #52647D !important;
        font-size: 14px;
        font-weight: 650;
        margin-bottom: 8px;
    }

    .result-kpi-value {
        color: #102A56 !important;
        -webkit-text-fill-color: #102A56 !important;
        font-size: 30px;
        line-height: 1.2;
        font-weight: 800;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# 3. LOAD MODEL BUNDLE
# =========================================================
@st.cache_resource
def load_bundle(bundle_path: str):
    path = Path(bundle_path)
    if not path.exists():
        return None
    return joblib.load(path)


try:
    bundle = load_bundle(str(BUNDLE_PATH))
except Exception as exc:
    st.error("Model bundle ditemukan, tetapi gagal dimuat.")
    st.exception(exc)
    st.stop()

st.markdown(
    """
    <div class="hero">
        <h1>Hospital Readmission Risk Prediction</h1>
        <p>
            Model 1 · Prediksi readmisi 30 dan 90 hari menggunakan informasi
            klinis, riwayat pemanfaatan layanan, dan survival analysis.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

if bundle is None:
    st.error(
        "Model artifacts belum tersedia. Pastikan file "
        "`artifacts/model_bundle.joblib` sudah ada di repository."
    )
    st.stop()


# Check essential bundle keys before using them.
required_bundle_keys = [
    "FEATURES", "C_NUM", "C_CAT", "U", "R", "CATEGORIES", "DEFAULTS",
    "LR_MODELS", "XGB_MODELS", "CALIBRATORS", "prep_cox", "cols_cox",
    "cox_columns", "cph", "xgb_cox", "xgb_cox_best_iteration",
    "t_sorted", "e_sorted", "risk_set",
]
missing_bundle_keys = [key for key in required_bundle_keys if key not in bundle]

if missing_bundle_keys:
    st.error(
        "Model bundle belum lengkap. Key yang tidak ditemukan: "
        + ", ".join(missing_bundle_keys)
    )
    st.stop()

FEATURES = bundle["FEATURES"]
C_NUM = bundle["C_NUM"]
C_CAT = bundle["C_CAT"]
U = bundle["U"]
R = bundle["R"]
CATEGORIES = bundle["CATEGORIES"]
DEFAULTS = bundle["DEFAULTS"]


# =========================================================
# 4. MODEL HELPER FUNCTIONS
# =========================================================
def to_xgb_categories(frame: pd.DataFrame, model_bundle: dict) -> pd.DataFrame:
    """Apply the category definitions saved with the XGBoost model."""
    output = frame.copy()

    for column, categories in model_bundle.get("XGB_CATEGORIES", {}).items():
        if column in output.columns:
            output[column] = pd.Categorical(
                output[column],
                categories=categories,
            )

    return output


def baseline_h0(time_horizon: int, model_bundle: dict) -> float:
    """Calculate cumulative baseline hazard up to the selected horizon."""
    times = np.asarray(model_bundle["t_sorted"])
    events = np.asarray(model_bundle["e_sorted"])
    risk_set = np.asarray(model_bundle["risk_set"])

    if not (len(times) == len(events) == len(risk_set)):
        raise ValueError("Komponen baseline hazard pada bundle memiliki panjang berbeda.")

    mask = times <= time_horizon
    return float(np.sum((events[mask] / risk_set[mask])))


def predict(
    frame: pd.DataFrame,
    model_name: str,
    horizon: int,
    model_bundle: dict,
) -> np.ndarray:
    """Generate readmission-risk predictions from the selected model."""
    missing_features = [
        column for column in model_bundle["FEATURES"]
        if column not in frame.columns
    ]
    if missing_features:
        raise ValueError(
            "Fitur input belum lengkap: " + ", ".join(missing_features[:20])
        )

    X = frame[model_bundle["FEATURES"]].copy()

    if model_name == "Logistic Regression":
        model = model_bundle["LR_MODELS"][horizon]
        probabilities = model.predict_proba(X)[:, 1]

    elif model_name == "XGBoost terkalibrasi":
        X_xgb = to_xgb_categories(X, model_bundle)
        raw_probabilities = model_bundle["XGB_MODELS"][horizon].predict_proba(
            X_xgb
        )[:, 1]
        probabilities = model_bundle["CALIBRATORS"][horizon].predict(
            raw_probabilities
        )

    elif model_name == "Cox Proportional Hazards":
        transformed = pd.DataFrame(
            model_bundle["prep_cox"].transform(X),
            columns=model_bundle["cols_cox"],
            index=X.index,
        )
        transformed = transformed[model_bundle["cox_columns"]]

        survival_function = model_bundle["cph"].predict_survival_function(
            transformed,
            times=[horizon],
        )
        probabilities = 1 - survival_function.loc[horizon].to_numpy()

    elif model_name == "XGBoost-Cox":
        X_xgb = to_xgb_categories(X, model_bundle)
        dmatrix = xgb.DMatrix(X_xgb, enable_categorical=True)

        linear_predictor = model_bundle["xgb_cox"].predict(
            dmatrix,
            iteration_range=(
                0,
                int(model_bundle["xgb_cox_best_iteration"]) + 1,
            ),
            output_margin=True,
        )

        cumulative_baseline_hazard = baseline_h0(horizon, model_bundle)
        probabilities = 1 - np.exp(
            -cumulative_baseline_hazard * np.exp(linear_predictor)
        )

    else:
        raise ValueError(f"Model tidak dikenali: {model_name}")

    return np.clip(np.asarray(probabilities, dtype=float), 0, 1)


def readable_feature_name(column: str) -> str:
    """
    Tampilkan nama fitur yang lebih sederhana dalam Bahasa Indonesia.
    Nama kolom asli tetap dipakai untuk proses prediksi/model.
    """
    key = str(column).strip().lower()
    key = re.sub(r"[^a-z0-9]+", "_", key).strip("_")

    friendly_names = {
        # Clinical & comorbidity
        "age": "Usia (tahun)",
        "los_days": "Lama rawat inap (hari)",
        "icu_flag": "Pernah dirawat di ICU",
        "has_procedure": "Ada tindakan medis",
        "has_hcpcs": "Ada prosedur HCPCS",
        "charlson_index": "Indeks komorbiditas",
        "n_diagnoses": "Jumlah diagnosis",
        "diagnosis_count": "Jumlah diagnosis",
        "transfer_count": "Jumlah perpindahan ruang",
        "n_careunit": "Jumlah unit perawatan",
        "careunit_count": "Jumlah unit perawatan",
        "ed_visit": "Pernah ke IGD",
        "rx_count": "Jumlah resep obat",
        "n_drug_distinct": "Jumlah jenis obat",
        "lab_count": "Jumlah pemeriksaan lab",
        "lab_abnormal_count": "Jumlah hasil lab abnormal",
        "lab_last_hgb": "Hemoglobin terakhir",
        "lab_last_sodium": "Natrium terakhir",
        "lab_last_creatinine": "Kreatinin terakhir",
        "lab_last_bun": "BUN terakhir",
        "lab_last_wbc": "Sel darah putih terakhir",
        "lab_last_potassium": "Kalium terakhir",
        "micro_specimen_count": "Jumlah sampel mikrobiologi",
        "micro_positive_count": "Jumlah hasil mikrobiologi positif",
        "micro_resistant": "Ada bakteri resisten",
        "vital_last_hr": "Detak jantung terakhir",
        "vital_last_sbp": "Tekanan darah sistolik terakhir",
        "vital_last_rr": "Frekuensi napas terakhir",
        "vital_last_spo2": "Kadar oksigen terakhir (SpO₂)",
        "vital_last_temp": "Suhu tubuh terakhir",
        "vital_last_gcs": "Skor kesadaran terakhir (GCS)",
        "bmi": "Indeks massa tubuh (BMI)",
        "gender": "Jenis kelamin",
        "insurance": "Jenis asuransi",
        "admission_type": "Jenis masuk rumah sakit",
        "admission_location": "Asal pasien saat masuk",
        "discharge_location": "Tujuan pasien setelah pulang",
        "service": "Layanan perawatan",
        "drg": "Kelompok diagnosis (DRG)",
        "comorb_level": "Tingkat komorbiditas",

        # Previous healthcare utilization
        "prior_admissions": "Jumlah rawat inap sebelumnya",
        "prior_adm_30d": "Rawat inap sebelumnya (30 hari)",
        "prior_adm_90d": "Rawat inap sebelumnya (90 hari)",
        "prior_adm_180d": "Rawat inap sebelumnya (180 hari)",
        "prior_adm_365d": "Rawat inap sebelumnya (1 tahun)",
        "prior_los_total": "Total lama rawat inap sebelumnya",
        "prior_icu_total": "Total perawatan ICU sebelumnya",
        "prior_readmit30_total": "Total readmisi sebelumnya (30 hari)",
        "prior_mcc_total": "Total komorbiditas utama sebelumnya",
        "prior_charlson_max": "Skor komorbiditas tertinggi sebelumnya",
        "has_prior_admission": "Memiliki riwayat rawat inap",

        # Temporal pattern
        "days_since_last_discharge": "Jarak dari pulang terakhir (hari)",
        "accel_90": "Percepatan rawat inap dalam 90 hari",
    }

    if key in friendly_names:
        return friendly_names[key]

    # Fallback untuk nama fitur lain yang belum tercantum.
    token_names = {
        "age": "Usia",
        "los": "Lama rawat",
        "days": "Hari",
        "icu": "ICU",
        "flag": "Status",
        "has": "Memiliki",
        "procedure": "Tindakan medis",
        "hcpcs": "HCPCS",
        "charlson": "Charlson",
        "index": "Indeks",
        "n": "Jumlah",
        "diagnoses": "diagnosis",
        "diagnosis": "diagnosis",
        "transfer": "perpindahan",
        "count": "jumlah",
        "careunit": "unit perawatan",
        "ed": "IGD",
        "visit": "kunjungan",
        "rx": "resep",
        "drug": "obat",
        "distinct": "jenis",
        "lab": "laboratorium",
        "abnormal": "abnormal",
        "last": "terakhir",
        "hgb": "hemoglobin",
        "sodium": "natrium",
        "creatinine": "kreatinin",
        "bun": "BUN",
        "wbc": "sel darah putih",
        "potassium": "kalium",
        "micro": "mikrobiologi",
        "specimen": "sampel",
        "positive": "positif",
        "resistant": "resisten",
        "vital": "tanda vital",
        "hr": "detak jantung",
        "sbp": "tekanan sistolik",
        "rr": "frekuensi napas",
        "spo2": "SpO₂",
        "temp": "suhu",
        "gcs": "GCS",
        "bmi": "BMI",
        "gender": "jenis kelamin",
        "insurance": "asuransi",
        "admission": "rawat inap",
        "adm": "rawat inap",
        "type": "jenis",
        "location": "lokasi",
        "discharge": "pulang",
        "service": "layanan",
        "drg": "DRG",
        "comorb": "komorbiditas",
        "level": "tingkat",
        "prior": "sebelumnya",
        "readmit": "readmisi",
        "total": "total",
        "max": "tertinggi",
        "since": "sejak",
        "accel": "percepatan",
        "30d": "30 hari",
        "90d": "90 hari",
        "180d": "180 hari",
        "365d": "1 tahun",
    }
    parts = [token_names.get(part, part.replace("_", " ")) for part in key.split("_")]
    return " ".join(parts).strip().capitalize()


def safe_numeric_default(value) -> float:
    """Return a finite numeric default for Streamlit number inputs."""
    try:
        number = float(value)
        if np.isfinite(number):
            return number
    except (TypeError, ValueError):
        pass
    return 0.0


# Contoh profil simulasi berdasarkan rentang dan statistik fitur pada notebook.
# Ini bukan satu rekam medis pasien asli dan bukan data untuk validasi klinis.
SAMPLE_PROFILES = {
    "Nilai tipikal (default data training)": {},
    "Contoh: pasien dengan rawat inap berulang": {
        "age": 68, "los_days": 5.5, "icu_flag": 0, "has_procedure": 1,
        "has_hcpcs": 0, "charlson_index": 3, "n_diagnoses": 14,
        "transfer_count": 2, "n_careunit": 2, "ed_visit": 1,
        "rx_count": 32, "n_drug_distinct": 21, "lab_count": 95,
        "lab_abnormal_count": 28, "lab_last_hgb": 10.2,
        "lab_last_sodium": 137, "lab_last_creatinine": 1.2,
        "lab_last_bun": 22, "lab_last_wbc": 9.8,
        "lab_last_potassium": 4.3, "micro_specimen_count": 1,
        "micro_positive_count": 0, "micro_resistant": 0,
        "vital_last_hr": 88, "vital_last_sbp": 118,
        "vital_last_rr": 20, "vital_last_spo2": 96,
        "vital_last_temp": 37.0, "vital_last_gcs": 15, "bmi": 27.0,
        "prior_admissions": 3, "prior_adm_30d": 1,
        "prior_adm_90d": 2, "prior_adm_180d": 2,
        "prior_adm_365d": 3, "prior_los_total": 12,
        "prior_icu_total": 0, "prior_readmit30_total": 1,
        "prior_mcc_total": 1, "prior_charlson_max": 3,
        "has_prior_admission": 1,
        "days_since_last_discharge": 18, "accel_90": 1.5,
    },
    "Contoh: kondisi klinis lebih kompleks": {
        "age": 74, "los_days": 7.0, "icu_flag": 1, "has_procedure": 1,
        "has_hcpcs": 1, "charlson_index": 5, "n_diagnoses": 18,
        "transfer_count": 3, "n_careunit": 3, "ed_visit": 1,
        "rx_count": 48, "n_drug_distinct": 27, "lab_count": 150,
        "lab_abnormal_count": 45, "lab_last_hgb": 9.6,
        "lab_last_sodium": 135, "lab_last_creatinine": 1.6,
        "lab_last_bun": 29, "lab_last_wbc": 11.0,
        "lab_last_potassium": 4.5, "micro_specimen_count": 2,
        "micro_positive_count": 1, "micro_resistant": 0,
        "vital_last_hr": 98, "vital_last_sbp": 108,
        "vital_last_rr": 22, "vital_last_spo2": 94,
        "vital_last_temp": 37.8, "vital_last_gcs": 14, "bmi": 26.0,
        "prior_admissions": 2, "prior_adm_30d": 0,
        "prior_adm_90d": 1, "prior_adm_180d": 2,
        "prior_adm_365d": 2, "prior_los_total": 9,
        "prior_icu_total": 1, "prior_readmit30_total": 0,
        "prior_mcc_total": 1, "prior_charlson_max": 5,
        "has_prior_admission": 1,
        "days_since_last_discharge": 45, "accel_90": 1.0,
    },
}

INTEGER_FEATURES = {
    "age", "icu_flag", "has_procedure", "has_hcpcs", "n_diagnoses",
    "transfer_count", "n_careunit", "ed_visit", "rx_count",
    "n_drug_distinct", "lab_count", "lab_abnormal_count",
    "micro_specimen_count", "micro_positive_count", "micro_resistant",
    "vital_last_hr", "vital_last_sbp", "vital_last_rr",
    "vital_last_spo2", "vital_last_gcs", "prior_admissions",
    "prior_adm_30d", "prior_adm_90d", "prior_adm_180d",
    "prior_adm_365d", "prior_icu_total", "prior_readmit30_total",
    "prior_mcc_total", "prior_charlson_max", "has_prior_admission",
}


# =========================================================
# 5. SIDEBAR NAVIGATION
# =========================================================
with st.sidebar:
    st.markdown("## MODEL 1")
    page = st.radio(
        "Navigasi",
        [
            "Dashboard",
            "Prediksi Risiko",
            "Perbandingan Model",
            "Tentang Penelitian",
        ],
    )
    st.markdown("---")
    st.caption("Research prototype · MIMIC-IV")


# =========================================================
# 6. DASHBOARD PAGE
# =========================================================
if page == "Dashboard":
    st.subheader("Research dashboard")

    metrics = bundle.get("research_metrics", {})
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown(
            f"""
            <div class="kpi">
                <div class="label">Kohort rawat inap</div>
                <div class="value">{metrics.get("cohort", "533,874")}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col2:
        st.markdown(
            f"""
            <div class="kpi">
                <div class="label">Jumlah pasien</div>
                <div class="value">{metrics.get("patients", "218,078")}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col3:
        st.markdown(
            """
            <div class="kpi">
                <div class="label">Prediction horizon</div>
                <div class="value">30 &amp; 90 hari</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("### Ringkasan penelitian")
    st.write(
        "Model menggabungkan fitur klinis dan komorbiditas (C), riwayat "
        "pemanfaatan layanan (U), serta pola waktu (R) untuk memperkirakan "
        "readmisi pascapulang."
    )

    st.info(
        "Angka kohort pada dashboard berasal dari ringkasan penelitian. "
        "Hasil prediksi pada halaman Prediksi dihitung menggunakan model "
        "artifacts yang diekspor dari notebook."
    )

    st.markdown("### Model yang tersedia")
    model_overview = pd.DataFrame(
        {
            "Model": [
                "Logistic Regression",
                "XGBoost terkalibrasi",
                "Cox Proportional Hazards",
                "XGBoost-Cox",
            ],
            "Pendekatan": [
                "Binary classification",
                "Gradient boosting + isotonic calibration",
                "Survival analysis",
                "Gradient boosting survival",
            ],
        }
    )
    st.dataframe(
        model_overview,
        hide_index=True,
        use_container_width=True,
    )


# =========================================================
# 7. PREDICTION PAGE
# =========================================================
elif page == "Prediksi Risiko":
    st.subheader("Prediksi risiko readmisi")

    st.markdown(
        """
        <div class="note">
            Masukkan fitur yang sudah melalui proses feature engineering
            sesuai notebook. File CSV harus berisi kolom fitur model,
            bukan raw data MIMIC-IV.
        </div>
        """,
        unsafe_allow_html=True,
    )

    mode = st.radio(
        "Metode input",
        ["Manual Input", "Upload CSV"],
        horizontal=True,
    )

    model_choice = st.selectbox(
        "Pilih model",
        [
            "Logistic Regression",
            "XGBoost terkalibrasi",
            "Cox Proportional Hazards",
            "XGBoost-Cox",
        ],
    )

    horizon = st.selectbox(
        "Prediction horizon",
        [30, 90],
        format_func=lambda value: f"{value} hari",
    )

    decision_threshold = st.slider(
        "Batas klasifikasi risiko",
        min_value=0.05,
        max_value=0.95,
        value=0.50,
        step=0.05,
        format="%.2f",
        help=(
            "Probabilitas sama dengan atau di atas batas ini menghasilkan "
            "prediksi YA (berpotensi readmisi). Di bawah batas menghasilkan "
            "prediksi TIDAK. Ambang ini hanya untuk demonstrasi, bukan ambang "
            "klinis yang tervalidasi."
        ),
    )

    input_df = None

    if mode == "Manual Input":
        st.markdown("#### Contoh data pasien")
        selected_profile = st.selectbox(
            "Pilih contoh pengisian",
            list(SAMPLE_PROFILES.keys()),
            help=(
                "Contoh ini merupakan simulasi berdasarkan rentang/statistik fitur "
                "pada notebook, bukan rekam medis pasien asli."
            ),
        )
        profile_values = SAMPLE_PROFILES[selected_profile]
        profile_key = str(list(SAMPLE_PROFILES.keys()).index(selected_profile))
        st.caption(
            "Pilih contoh sebagai titik awal, lalu ubah nilainya sesuai skenario "
            "yang ingin diuji."
        )

        with st.form("manual_prediction"):
            values = {}
            st.markdown("#### Kondisi klinis dan penyakit penyerta (C)")
            clinical_columns = st.columns(2)

            for index, column in enumerate(C_NUM):
                chosen_value = profile_values.get(column, DEFAULTS.get(column, 0.0))
                default_value = safe_numeric_default(chosen_value)
                input_format = "%.0f" if column in INTEGER_FEATURES else "%.2f"
                with clinical_columns[index % 2]:
                    values[column] = st.number_input(
                        readable_feature_name(column),
                        value=default_value,
                        format=input_format,
                        key=f"manual_{profile_key}_{column}",
                    )

            for column in C_CAT:
                options = list(CATEGORIES.get(column, []))
                default_value = DEFAULTS.get(column, "Unknown")
                if options:
                    selected_index = options.index(default_value) if default_value in options else 0
                    values[column] = st.selectbox(
                        readable_feature_name(column),
                        options,
                        index=selected_index,
                        key=f"manual_{profile_key}_{column}",
                    )
                else:
                    values[column] = st.text_input(
                        readable_feature_name(column),
                        value=str(default_value),
                        key=f"manual_{profile_key}_{column}",
                    )

            st.markdown("#### Riwayat penggunaan layanan kesehatan (U)")
            utilization_columns = st.columns(2)
            for index, column in enumerate(U):
                chosen_value = profile_values.get(column, DEFAULTS.get(column, 0.0))
                default_value = safe_numeric_default(chosen_value)
                input_format = "%.0f" if column in INTEGER_FEATURES else "%.2f"
                with utilization_columns[index % 2]:
                    values[column] = st.number_input(
                        readable_feature_name(column),
                        value=default_value,
                        format=input_format,
                        key=f"manual_{profile_key}_{column}",
                    )

            st.markdown("#### Pola waktu rawat inap (R)")
            temporal_columns = st.columns(2)
            for index, column in enumerate(R):
                chosen_value = profile_values.get(column, DEFAULTS.get(column, 0.0))
                default_value = safe_numeric_default(chosen_value)
                with temporal_columns[index % 2]:
                    values[column] = st.number_input(
                        readable_feature_name(column),
                        value=default_value,
                        format="%.2f",
                        key=f"manual_{profile_key}_{column}",
                    )

            submitted = st.form_submit_button(
                "Prediksi risiko readmisi",
                use_container_width=True,
            )

        if submitted:
            input_df = pd.DataFrame(
                [
                    {
                        column: values.get(column, DEFAULTS.get(column, np.nan))
                        for column in FEATURES
                    }
                ]
            )


    else:
        uploaded_file = st.file_uploader(
            "Upload CSV",
            type=["csv"],
            help=(
                "CSV harus berisi seluruh kolom fitur hasil feature engineering "
                "yang digunakan saat training."
            ),
        )

        if uploaded_file is not None:
            try:
                raw_df = pd.read_csv(uploaded_file)
                missing_columns = [
                    column for column in FEATURES
                    if column not in raw_df.columns
                ]

                if missing_columns:
                    st.error(
                        f"Kolom fitur belum lengkap ({len(missing_columns)}): "
                        + ", ".join(missing_columns[:20])
                    )
                elif raw_df.empty:
                    st.warning("CSV tidak memiliki baris data.")
                else:
                    input_df = raw_df[FEATURES].copy()
                    st.success(
                        f"CSV berhasil dibaca: {len(input_df):,} baris."
                    )
                    preview_df = input_df.head(10).copy()
                    preview_df.columns = [
                        readable_feature_name(column)
                        for column in preview_df.columns
                    ]
                    st.dataframe(
                        preview_df,
                        use_container_width=True,
                    )

            except Exception as exc:
                st.error("File CSV gagal dibaca. Pastikan format file valid.")
                st.exception(exc)

    if input_df is not None:
        if input_df.empty:
            st.warning("Tidak ada baris data untuk diprediksi.")
        else:
            try:
                predictions = predict(
                    input_df,
                    model_choice,
                    horizon,
                    bundle,
                )

                result_df = input_df.copy()
                result_df["predicted_readmission_risk"] = predictions
                result_df["risk_percent"] = (
                    predictions * 100
                ).round(2)

                st.markdown("### Hasil prediksi")

                metric_col1, metric_col2 = st.columns(2)
                with metric_col1:
                    st.markdown(
                        f"""
                        <div class="result-kpi">
                            <div class="result-kpi-label">
                                Risiko readmisi {horizon} hari · data pertama
                            </div>
                            <div class="result-kpi-value">
                                {predictions[0] * 100:.2f}%
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                with metric_col2:
                    st.markdown(
                        f"""
                        <div class="result-kpi">
                            <div class="result-kpi-label">
                                Jumlah data diprediksi
                            </div>
                            <div class="result-kpi-value">
                                {len(result_df):,}
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                # -------------------------------------------------
                # Keputusan estimasi untuk horizon 30 dan 90 hari
                # -------------------------------------------------
                st.markdown("#### Estimasi kemungkinan readmisi")
                st.caption(
                    "YA/TIDAK adalah keputusan klasifikasi berdasarkan probabilitas "
                    "model dan batas yang dipilih. Persentase menunjukkan estimasi "
                    "probabilitas, bukan kepastian pasien akan kembali dirawat."
                )

                decision_columns = st.columns(2)
                for decision_col, decision_horizon in zip(
                    decision_columns, [30, 90]
                ):
                    with decision_col:
                        horizon_probabilities = predict(
                            input_df,
                            model_choice,
                            decision_horizon,
                            bundle,
                        )
                        first_probability = float(horizon_probabilities[0])
                        predicted_yes = first_probability >= decision_threshold
                        decision_title = "YA — diprediksi berpotensi readmisi" if predicted_yes else "TIDAK — tidak terklasifikasi berisiko readmisi"
                        decision_color = "#b42318" if predicted_yes else "#067647"
                        st.markdown(
                            f"""
                            <div class="result-kpi">
                                <div class="result-kpi-label">
                                    Prediksi readmisi dalam {decision_horizon} hari
                                </div>
                                <div class="result-kpi-value">
                                    {first_probability * 100:.2f}%
                                </div>
                                <div style="font-size: 1.05rem; font-weight: 800; margin-top: 8px; color: {decision_color};">
                                    {decision_title}
                                </div>
                                <div style="font-size: 0.82rem; margin-top: 7px;">
                                    Batas keputusan: {decision_threshold * 100:.0f}%
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

                # Tampilkan metrik evaluasi yang memang tersedia.
                # AUROC bukan accuracy, sehingga tidak diberi label akurasi.
                evaluation_data = bundle.get("evaluation_table")
                if evaluation_data is not None and len(evaluation_data) > 0:
                    prediction_eval = pd.DataFrame(evaluation_data).copy()
                    if {"Model", "Horizon"}.issubset(prediction_eval.columns):
                        model_rows = prediction_eval[
                            prediction_eval["Model"].astype(str) == model_choice
                        ].copy()
                        model_rows["_horizon_num"] = (
                            model_rows["Horizon"].astype(str)
                            .str.extract(r"(30|90)", expand=False)
                        )
                        st.markdown("**Performa model pada data test**")
                        eval_cols = st.columns(2)
                        for eval_col, eval_horizon in zip(eval_cols, [30, 90]):
                            with eval_col:
                                matching = model_rows[
                                    model_rows["_horizon_num"] == str(eval_horizon)
                                ]
                                if matching.empty:
                                    st.caption(
                                        f"Metrik evaluasi {eval_horizon} hari "
                                        "tidak tersedia untuk model ini."
                                    )
                                    continue
                                eval_row = matching.iloc[0]
                                accuracy_column = next(
                                    (
                                        col for col in prediction_eval.columns
                                        if str(col).strip().lower()
                                        in ["accuracy", "akurasi", "accuracy_score"]
                                    ),
                                    None,
                                )
                                if accuracy_column is not None:
                                    accuracy_value = pd.to_numeric(
                                        pd.Series([eval_row[accuracy_column]]),
                                        errors="coerce",
                                    ).iloc[0]
                                    if pd.notna(accuracy_value):
                                        if accuracy_value <= 1:
                                            accuracy_value *= 100
                                        st.metric(
                                            f"Akurasi data test · {eval_horizon} hari",
                                            f"{accuracy_value:.2f}%",
                                        )
                                    else:
                                        st.caption(
                                            f"Akurasi {eval_horizon} hari "
                                            "tidak tersedia."
                                        )
                                elif "AUROC" in prediction_eval.columns:
                                    auroc_value = pd.to_numeric(
                                        pd.Series([eval_row["AUROC"]]),
                                        errors="coerce",
                                    ).iloc[0]
                                    if pd.notna(auroc_value):
                                        st.metric(
                                            f"AUROC data test · {eval_horizon} hari",
                                            f"{auroc_value:.4f}",
                                        )
                                        st.caption(
                                            "AUROC bukan persentase akurasi; "
                                            "metrik ini mengukur kemampuan "
                                            "model membedakan kelompok readmisi "
                                            "dan non-readmisi."
                                        )
                                    else:
                                        st.caption(
                                            f"AUROC {eval_horizon} hari "
                                            "tidak tersedia."
                                        )
                                else:
                                    st.caption(
                                        "Tabel evaluasi belum menyediakan "
                                        "nilai akurasi maupun AUROC."
                                    )

                display_result_df = result_df.copy()
                display_result_df.columns = [
                    readable_feature_name(column)
                    if column not in ["predicted_readmission_risk", "risk_percent"]
                    else (
                        "Prediksi risiko (0–1)"
                        if column == "predicted_readmission_risk"
                        else "Risiko readmisi (%)"
                    )
                    for column in display_result_df.columns
                ]
                st.dataframe(
                    display_result_df,
                    use_container_width=True,
                    hide_index=True,
                )

                csv_data = result_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "Download hasil prediksi CSV",
                    data=csv_data,
                    file_name="model1_prediction_results.csv",
                    mime="text/csv",
                    use_container_width=True,
                )

                st.caption(
                    "Interpretasi risiko merupakan estimasi model, bukan "
                    "diagnosis atau rekomendasi klinis. Aplikasi ini hanya "
                    "untuk demonstrasi/penelitian dan memerlukan validasi "
                    "lebih lanjut sebelum penggunaan klinis."
                )

            except Exception as exc:
                st.error(
                    "Prediksi gagal dijalankan. Periksa kesesuaian fitur "
                    "input dan model bundle."
                )
                st.exception(exc)


# =========================================================
# 8. MODEL COMPARISON PAGE
# =========================================================
elif page == "Perbandingan Model":
    st.subheader("Perbandingan performa pada data test")

    evaluation_results = bundle.get("evaluation_table")

    if evaluation_results is not None and len(evaluation_results) > 0:
        evaluation_df = pd.DataFrame(evaluation_results)

        st.dataframe(
            evaluation_df,
            use_container_width=True,
            hide_index=True,
        )

        metric_candidates = ["AUROC", "AUPRC", "Brier", "ECE"]
        available_metrics = [
            metric for metric in metric_candidates
            if metric in evaluation_df.columns
        ]

        required_chart_columns = {"Model", "Horizon"}

        if available_metrics and required_chart_columns.issubset(
            evaluation_df.columns
        ):
            selected_metric = st.selectbox(
                "Pilih metrik evaluasi",
                available_metrics,
            )

            chart_df = evaluation_df[
                ["Model", "Horizon", selected_metric]
            ].copy()

            chart_df[selected_metric] = pd.to_numeric(
                chart_df[selected_metric],
                errors="coerce",
            )
            chart_df = chart_df.dropna(subset=[selected_metric])

            if not chart_df.empty:
                chart_df["Horizon"] = chart_df["Horizon"].astype(str)
                chart_df["Horizon"] = chart_df["Horizon"].apply(
                    lambda value: (
                        f"{value} hari"
                        if value.isdigit()
                        else value
                    )
                )

                fig = px.bar(
                    chart_df,
                    x="Model",
                    y=selected_metric,
                    color="Horizon",
                    barmode="group",
                    text=selected_metric,
                    title=f"Perbandingan {selected_metric} antar-model",
                    labels={
                        "Model": "Model prediksi",
                        selected_metric: selected_metric,
                        "Horizon": "Prediction horizon",
                    },
                )

                fig.update_traces(
                    texttemplate="%{text:.3f}",
                    textposition="outside",
                    cliponaxis=False,
                )

                if selected_metric in ["AUROC", "AUPRC"]:
                    fig.update_yaxes(
                        range=[0, 1],
                        title=selected_metric,
                    )
                else:
                    fig.update_yaxes(
                        rangemode="tozero",
                        title=selected_metric,
                    )

                fig.update_layout(
                    template="plotly_white",
                    height=520,
                    legend_title="Prediction horizon",
                    margin=dict(t=80, b=100),
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True,
                )

                if selected_metric in ["AUROC", "AUPRC"]:
                    st.caption(
                        "Untuk AUROC dan AUPRC, nilai yang lebih tinggi "
                        "menunjukkan performa diskriminasi yang lebih baik."
                    )
                else:
                    st.caption(
                        "Untuk Brier Score dan ECE, nilai yang lebih rendah "
                        "umumnya menunjukkan performa yang lebih baik."
                    )
            else:
                st.warning(
                    f"Tidak ada nilai numerik yang valid untuk {selected_metric}."
                )

        elif not available_metrics:
            st.warning(
                "Kolom metrik AUROC, AUPRC, Brier, atau ECE tidak ditemukan "
                "pada evaluation_table."
            )
        else:
            st.warning(
                "Grafik memerlukan kolom 'Model' dan 'Horizon' pada "
                "evaluation_table."
            )

        # -------------------------------------------------
        # Kesimpulan otomatis berdasarkan evaluation_table
        # -------------------------------------------------
        st.divider()
        st.subheader("Kesimpulan perbandingan model")
        st.write(
            "Bagian ini merangkum model dengan hasil terbaik berdasarkan "
            "metrik evaluasi pada data test. AUROC dan AUPRC menilai kemampuan "
            "model membedakan pasien yang mengalami readmisi dan yang tidak, "
            "sedangkan Brier Score dan ECE membantu menilai kualitas "
            "probabilitas prediksi."
        )

        summary_df = evaluation_df.copy()
        for metric_name in ["AUROC", "AUPRC", "Brier", "ECE"]:
            if metric_name in summary_df.columns:
                summary_df[metric_name] = pd.to_numeric(
                    summary_df[metric_name], errors="coerce"
                )

        if {"Model", "Horizon"}.issubset(summary_df.columns):
            best_rows = []
            for horizon_value, horizon_df in summary_df.groupby(
                "Horizon", dropna=True
            ):
                row_result = {"Horizon": str(horizon_value)}
                for metric_name, direction in [
                    ("AUROC", "max"),
                    ("AUPRC", "max"),
                    ("Brier", "min"),
                    ("ECE", "min"),
                ]:
                    if metric_name not in horizon_df.columns:
                        continue
                    valid_rows = horizon_df.dropna(subset=[metric_name])
                    if valid_rows.empty:
                        continue
                    best_index = (
                        valid_rows[metric_name].idxmax()
                        if direction == "max"
                        else valid_rows[metric_name].idxmin()
                    )
                    best_row = valid_rows.loc[best_index]
                    row_result[f"Terbaik {metric_name}"] = (
                        f"{best_row['Model']} ({best_row[metric_name]:.4f})"
                    )
                best_rows.append(row_result)

            if best_rows:
                st.dataframe(
                    pd.DataFrame(best_rows),
                    use_container_width=True,
                    hide_index=True,
                )

            if "AUROC" in summary_df.columns:
                valid_auroc = summary_df.dropna(subset=["AUROC"])
                if not valid_auroc.empty:
                    overall_best_index = valid_auroc["AUROC"].idxmax()
                    overall_best = valid_auroc.loc[overall_best_index]
                    best_model_name = str(overall_best["Model"])
                    best_horizon_name = str(overall_best["Horizon"])
                    best_auroc_value = float(overall_best["AUROC"])

                    st.markdown("**Interpretasi hasil:**")
                    st.markdown(
                        f"Berdasarkan nilai AUROC tertinggi pada tabel, "
                        f"**{best_model_name}** menunjukkan kemampuan "
                        f"diskriminasi terbaik pada horizon **{best_horizon_name}** "
                        f"dengan AUROC **{best_auroc_value:.4f}**."
                    )

                    same_model_rows = summary_df[
                        summary_df["Model"].astype(str) == best_model_name
                    ]
                    if "AUPRC" in same_model_rows.columns:
                        valid_auprc = same_model_rows.dropna(subset=["AUPRC"])
                        if not valid_auprc.empty:
                            best_auprc = float(valid_auprc["AUPRC"].mean())
                            st.write(
                                f"Model tersebut juga memiliki rata-rata "
                                f"AUPRC **{best_auprc:.4f}** pada horizon yang "
                                f"tersedia, sehingga performanya juga dapat "
                                f"dilihat dari kemampuannya mengidentifikasi "
                                f"kasus readmisi."
                            )

                    st.info(
                        "Kesimpulan: model dengan AUROC/AUPRC lebih tinggi "
                        "lebih baik dalam membedakan risiko readmisi pada data "
                        "uji. Namun, pemilihan model akhir juga perlu "
                        "mempertimbangkan Brier Score dan ECE karena kedua "
                        "metrik tersebut menilai ketepatan probabilitas "
                        "prediksi. Hasil ini merupakan evaluasi internal pada "
                        "data test, bukan bukti bahwa model siap digunakan "
                        "untuk keputusan klinis."
                    )
        else:
            st.caption(
                "Kesimpulan otomatis memerlukan kolom Model dan Horizon."
            )

    else:
        st.info(
            "Tabel evaluasi belum dimasukkan ke model bundle. Pastikan cell "
            "export model dijalankan setelah seluruh evaluasi notebook selesai."
        )


# =========================================================
# 9. ABOUT RESEARCH PAGE
# =========================================================
elif page == "Tentang Penelitian":
    st.subheader("Tentang penelitian")

    st.write(
        "Penelitian mengembangkan dan membandingkan model prediksi readmisi "
        "rumah sakit 30 dan 90 hari berdasarkan data MIMIC-IV."
    )

    st.markdown("### Kelompok fitur")
    st.markdown(
        """
        - **C — Clinical & comorbidity:** karakteristik klinis, komorbiditas,
          pemeriksaan laboratorium, dan tanda vital yang tersedia.
        - **U — Utilization history:** riwayat rawat inap dan pemanfaatan
          layanan sebelumnya.
        - **R — Temporal pattern:** jarak sejak discharge sebelumnya dan
          percepatan pola readmisi.
        """
    )

    st.markdown("### Model yang dibandingkan")
    st.markdown(
        """
        1. Logistic Regression
        2. XGBoost dengan isotonic calibration
        3. Cox Proportional Hazards
        4. XGBoost-Cox
        """
    )

    st.warning(
        "Aplikasi ini merupakan research prototype. Model dikembangkan "
        "menggunakan data retrospektif MIMIC-IV dan belum merupakan "
        "clinical decision support system yang tervalidasi secara eksternal."
    )
