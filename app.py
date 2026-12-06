from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import xgboost as xgb

ROOT = Path(__file__).parent
BUNDLE_PATH = ROOT / "artifacts" / "model_bundle.joblib"

st.set_page_config(page_title="Model 1 | Hospital Readmission Risk", page_icon="🏥", layout="wide")

st.markdown("""
<style>

/* Fix text visibility - main content */
.stApp,
[data-testid="stAppViewContainer"] {
    background-color: #F8FAFC !important;
}

[data-testid="stAppViewContainer"] .main,
[data-testid="stAppViewContainer"] .main p,
[data-testid="stAppViewContainer"] .main label,
[data-testid="stAppViewContainer"] .main span,
[data-testid="stAppViewContainer"] .main h1,
[data-testid="stAppViewContainer"] .main h2,
[data-testid="stAppViewContainer"] .main h3,
[data-testid="stAppViewContainer"] .main li {
    color: #172B4D !important;
}

/* Input labels */
[data-testid="stWidgetLabel"] p {
    color: #172B4D !important;
    font-weight: 600 !important;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #102F5C !important;
}

[data-testid="stSidebar"] * {
    color: #FFFFFF !important;
}

:root { --navy:#102A56; --blue:#1E5AA8; --yellow:#FFD447; --pale:#FFF8DF; }
.stApp { background: linear-gradient(135deg,#F5F8FC 0%,#FFFDF5 100%); color:#172B4D; }
[data-testid="stSidebar"] { background: #102A56; }
[data-testid="stSidebar"] * { color: #FFFFFF !important; }
h1,h2,h3 { color:#102A56; }
.hero { background:linear-gradient(110deg,#102A56,#1E5AA8); padding:1.45rem 1.7rem; border-radius:18px; color:white; margin-bottom:1rem; }
.hero h1 { color:white; margin:0; font-size:2rem; }
.hero p { color:#EAF1FF; margin:.45rem 0 0 0; }
.kpi { background:white; border:1px solid #E5EAF2; border-left:5px solid #FFD447; border-radius:14px; padding:1rem; }
.kpi .label { color:#61718A; font-size:.83rem; }
.kpi .value { color:#102A56; font-size:1.5rem; font-weight:750; }
.stButton>button { background:#1E5AA8; color:white; border:0; border-radius:10px; font-weight:650; }
.stButton>button:hover { background:#102A56; color:white; }
div[data-testid="stTabs"] button[aria-selected="true"] { color:#102A56; border-bottom-color:#FFD447; }
.note { background:#FFF8DF; border-left:4px solid #FFD447; padding:.8rem 1rem; border-radius:8px; color:#4D4A3C; }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_bundle():
    if not BUNDLE_PATH.exists():
        return None
    return joblib.load(BUNDLE_PATH)

bundle = load_bundle()

st.markdown("""
<div class="hero">
  <h1>Hospital Readmission Risk Prediction</h1>
  <p>Model 1 · Prediksi readmisi 30 dan 90 hari menggunakan informasi klinis, riwayat pemanfaatan layanan, dan survival analysis.</p>
</div>
""", unsafe_allow_html=True)

if bundle is None:
    st.error("Model artifacts belum tersedia. Jalankan seluruh notebook Model_1_Finalll.ipynb, lalu jalankan cell EXPORT MODEL yang ditambahkan pada bagian akhir.")
    st.stop()

FEATURES = bundle["FEATURES"]
C_NUM, C_CAT, U, R = bundle["C_NUM"], bundle["C_CAT"], bundle["U"], bundle["R"]
NUMERIC = bundle["NUMERIC"]
CATEGORIES = bundle["CATEGORIES"]
DEFAULTS = bundle["DEFAULTS"]

with st.sidebar:
    st.markdown("## MODEL 1")
    page = st.radio("Navigasi", ["Dashboard", "Prediksi Risiko", "Perbandingan Model", "Tentang Penelitian"])
    st.markdown("---")
    st.caption("Research prototype · MIMIC-IV")

def predict(frame, model_name, horizon, b):
    X = frame[b["FEATURES"]].copy()
    if model_name == "Logistic Regression":
        return b["LR_MODELS"][horizon].predict_proba(X)[:, 1]
    if model_name == "XGBoost terkalibrasi":
        xx = to_xgb_categories(X, b)
        raw = b["XGB_MODELS"][horizon].predict_proba(xx)[:, 1]
        return np.clip(b["CALIBRATORS"][horizon].predict(raw), 0, 1)
    if model_name == "Cox Proportional Hazards":
        transformed = pd.DataFrame(b["prep_cox"].transform(X), columns=b["cols_cox"], index=X.index)
        transformed = transformed[b["cox_columns"]]
        sf = b["cph"].predict_survival_function(transformed, times=[horizon])
        return np.clip(1 - sf.loc[horizon].to_numpy(), 0, 1)
    if model_name == "XGBoost-Cox":
        xx = to_xgb_categories(X, b)
        dm = xgb.DMatrix(xx, enable_categorical=True)
        eta = b["xgb_cox"].predict(dm, iteration_range=(0, b["xgb_cox_best_iteration"] + 1), output_margin=True)
        h0 = baseline_h0(horizon, b)
        return np.clip(1 - np.exp(-h0 * np.exp(eta)), 0, 1)
    raise ValueError("Unknown model")


def to_xgb_categories(frame, b):
    out = frame.copy()
    for col, cats in b["XGB_CATEGORIES"].items():
        out[col] = pd.Categorical(out[col], categories=cats)
    return out


def baseline_h0(t, b):
    mask = b["t_sorted"] <= t
    return float(np.sum((b["e_sorted"] / b["risk_set"])[mask]))


if page == "Dashboard":
    st.subheader("Research dashboard")
    a,b,c = st.columns(3)
    metrics = bundle.get("research_metrics", {})
    with a: st.markdown(f'<div class="kpi"><div class="label">Kohort rawat inap</div><div class="value">{metrics.get("cohort", "533,874")}</div></div>', unsafe_allow_html=True)
    with b: st.markdown(f'<div class="kpi"><div class="label">Jumlah pasien</div><div class="value">{metrics.get("patients", "218,078")}</div></div>', unsafe_allow_html=True)
    with c: st.markdown('<div class="kpi"><div class="label">Prediction horizon</div><div class="value">30 & 90 hari</div></div>', unsafe_allow_html=True)
    st.markdown("### Ringkasan penelitian")
    st.write("Model menggabungkan fitur klinis dan komorbiditas (C), riwayat pemanfaatan layanan (U), serta pola waktu (R) untuk memperkirakan readmisi pascapulang.")
    st.info("Angka kohort pada dashboard berasal dari ringkasan artikel. Hasil prediksi pada halaman Prediksi dihitung dari model artifacts yang diekspor dari notebook.")
    st.markdown("### Model yang tersedia")
    st.dataframe(pd.DataFrame({"Model": ["Logistic Regression", "XGBoost terkalibrasi", "Cox Proportional Hazards", "XGBoost-Cox"], "Pendekatan": ["Binary classification", "Gradient boosting + isotonic calibration", "Survival analysis", "Gradient boosting survival"]}), hide_index=True, use_container_width=True)

elif page == "Prediksi Risiko":
    st.subheader("Prediksi risiko readmisi")
    st.markdown('<div class="note">Masukkan fitur yang sudah melalui proses feature engineering sesuai notebook. CSV harus berisi kolom fitur model (bukan raw MIMIC-IV).</div>', unsafe_allow_html=True)
    mode = st.radio("Metode input", ["Manual Input", "Upload CSV"], horizontal=True)
    model_choice = st.selectbox("Pilih model", ["Logistic Regression", "XGBoost terkalibrasi", "Cox Proportional Hazards", "XGBoost-Cox"])
    horizon = st.selectbox("Prediction horizon", [30, 90], format_func=lambda x: f"{x} hari")
    input_df = None

    if mode == "Manual Input":
        with st.form("manual_prediction"):
            st.markdown("#### Clinical & comorbidity features (C)")
            values = {}
            cols = st.columns(2)
            for i, col in enumerate(C_NUM):
                with cols[i % 2]:
                    default = DEFAULTS.get(col, 0.0)
                    values[col] = st.number_input(col, value=float(default) if pd.notna(default) else 0.0, format="%.4f", key=f"manual_{col}")
            for col in C_CAT:
                opts = CATEGORIES.get(col, [])
                if opts:
                    values[col] = st.selectbox(col, opts, index=0, key=f"manual_{col}")
                else:
                    values[col] = st.text_input(col, value=str(DEFAULTS.get(col, "Unknown")), key=f"manual_{col}")
            st.markdown("#### Previous healthcare utilization (U)")
            cols = st.columns(2)
            for i, col in enumerate(U):
                with cols[i % 2]:
                    values[col] = st.number_input(col, value=float(DEFAULTS.get(col, 0.0) or 0.0), format="%.4f", key=f"manual_{col}")
            st.markdown("#### Temporal pattern (R)")
            cols = st.columns(2)
            for i, col in enumerate(R):
                with cols[i % 2]:
                    values[col] = st.number_input(col, value=float(DEFAULTS.get(col, 0.0) or 0.0), format="%.4f", key=f"manual_{col}")
            submitted = st.form_submit_button("Predict readmission risk")
        if submitted:
            input_df = pd.DataFrame([{c: values.get(c, DEFAULTS.get(c, np.nan)) for c in FEATURES}])

    else:
        uploaded = st.file_uploader("Upload CSV", type=["csv"])
        if uploaded is not None:
            raw = pd.read_csv(uploaded)
            missing = [c for c in FEATURES if c not in raw.columns]
            if missing:
                st.error(f"Kolom fitur belum lengkap ({len(missing)} kolom): {', '.join(missing[:20])}{' ...' if len(missing)>20 else ''}")
            else:
                input_df = raw[FEATURES].copy()
                st.success(f"CSV terbaca: {len(input_df):,} baris.")
                st.dataframe(input_df.head(10), use_container_width=True)

    if input_df is not None:
        if input_df.empty:
            st.warning("Tidak ada baris data untuk diprediksi.")
        else:
            try:
                pred = predict(input_df, model_choice, horizon, bundle)
                result = input_df.copy()
                result["predicted_readmission_risk"] = pred
                result["risk_percent"] = (pred * 100).round(2)
                st.markdown("### Hasil prediksi")
                st.metric(f"Risiko readmisi {horizon} hari · baris pertama", f"{pred[0]*100:.2f}%")
                st.dataframe(result[["predicted_readmission_risk", "risk_percent"]], use_container_width=True)
                st.download_button("Download hasil prediksi CSV", result.to_csv(index=False).encode("utf-8"), file_name="model1_prediction_results.csv", mime="text/csv")
                st.caption("Interpretasi risiko adalah estimasi model, bukan diagnosis atau rekomendasi klinis. Gunakan hanya untuk demonstrasi/penelitian dan validasi lebih lanjut.")
            except Exception as exc:
                st.exception(exc)

elif page == "Perbandingan Model":
    st.subheader("Perbandingan performa pada data test")
    results = bundle.get("evaluation_table")
    if results is not None and len(results):
        df = pd.DataFrame(results)
        st.dataframe(df, use_container_width=True, hide_index=True)
        numeric_cols = [c for c in ["AUROC", "AUPRC", "Brier", "ECE"] if c in df.columns]
        if numeric_cols and {"Model", "Horizon"}.issubset(df.columns):
            metric = st.selectbox("Metrik visualisasi", numeric_cols)
            pivot = df.pivot_table(index="Horizon", columns="Model", values=metric)
            st.bar_chart(pivot)
    else:
        st.info("Tabel evaluasi belum dimasukkan ke model bundle. Pastikan cell export dijalankan setelah seluruh evaluasi notebook selesai.")

elif page == "Tentang Penelitian":
    st.subheader("Tentang penelitian")
    st.write("Penelitian mengembangkan dan membandingkan model prediksi readmisi rumah sakit 30 dan 90 hari berdasarkan data MIMIC-IV.")
    st.markdown("**Kelompok fitur**")
    st.markdown("- **C — Clinical & comorbidity:** karakteristik klinis, komorbiditas, pemeriksaan laboratorium, dan tanda vital yang tersedia.\n- **U — Utilization history:** riwayat rawat inap dan pemanfaatan layanan sebelumnya.\n- **R — Temporal pattern:** jarak sejak discharge sebelumnya dan percepatan pola readmisi.")
    st.markdown("**Model**")
    st.markdown("Logistic Regression, XGBoost dengan isotonic calibration, Cox Proportional Hazards, dan XGBoost-Cox.")
    st.warning("Aplikasi ini merupakan research prototype. Model dikembangkan menggunakan data retrospektif MIMIC-IV dan belum merupakan clinical decision support system yang tervalidasi secara eksternal.")

