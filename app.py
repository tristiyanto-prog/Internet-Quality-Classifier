import os
import joblib
import pandas as pd
import streamlit as st
import plotly.express as px

st.set_page_config(
    page_title="Internet Quality Classifier",
    page_icon="📶",
    layout="wide"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model_random_forest_internet.pth")
DATA_PATH = os.path.join(BASE_DIR, "dataset_preprocessing.csv")

FEATURES = [
    "Wilayah_1", "Wilayah_2", "Wilayah_3",
    "Wilayah_4", "Bulan", "Upload_Mbps"
]

@st.cache_resource
def load_model():
    # Memuat model Random Forest yang dibuat pada Part 2.
    return joblib.load(MODEL_PATH)

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

st.title("📶 Internet Quality Classifier")
st.caption(
    "Sistem Klasifikasi Kualitas Kecepatan Internet "
    "Mobile Broadband di Indonesia"
)

if not os.path.exists(MODEL_PATH):
    st.error("File model tidak ditemukan. Pastikan model_random_forest_internet.pkl ada di folder aplikasi.")
    st.stop()

if not os.path.exists(DATA_PATH):
    st.error("File dataset_preprocessing.csv tidak ditemukan.")
    st.stop()

try:
    model = load_model()
    data = load_data()
except Exception as e:
    st.error(f"Gagal memuat model atau dataset: {e}")
    st.stop()

# Dashboard
st.subheader("Dashboard Dataset Part 2")
c1, c2, c3 = st.columns(3)
c1.metric("Jumlah Data", f"{len(data):,}")
c2.metric("Jumlah Fitur Model", "6")
c3.metric("Jumlah Kelas", str(data["Kualitas"].nunique()))

left, right = st.columns(2)
with left:
    counts = data["Kualitas"].value_counts().reindex(
        ["Rendah", "Sedang", "Tinggi"], fill_value=0
    ).reset_index()
    counts.columns = ["Kualitas", "Jumlah"]
    fig = px.bar(
        counts, x="Kualitas", y="Jumlah", color="Kualitas",
        title="Distribusi Kualitas Internet"
    )
    st.plotly_chart(fig, use_container_width=True)

with right:
    fig2 = px.histogram(
        data, x="Download_Mbps", nbins=20,
        title="Distribusi Kecepatan Download (Mbps)"
    )
    st.plotly_chart(fig2, use_container_width=True)

st.divider()
st.subheader("Prediksi Kualitas Internet")
st.write(
    "Masukkan enam fitur yang digunakan oleh model Part 2. "
    "Nilai Download_Mbps tidak menjadi input model ini; "
    "fitur numerik yang digunakan adalah Upload_Mbps."
)

col1, col2 = st.columns(2)

with col1:
    wilayah1 = st.selectbox(
        "Wilayah_1 (Provinsi)",
        sorted(data["Wilayah_1"].dropna().astype(str).unique())
    )
    wilayah2 = st.selectbox(
        "Wilayah_2",
        sorted(data["Wilayah_2"].dropna().astype(str).unique())
    )
    wilayah3 = st.selectbox(
        "Wilayah_3",
        sorted(data["Wilayah_3"].dropna().astype(str).unique())
    )

with col2:
    wilayah4 = st.selectbox(
        "Wilayah_4",
        sorted(data["Wilayah_4"].dropna().astype(str).unique())
    )
    bulan_order = [
        "Januari", "Februari", "Maret", "April", "Mei", "Juni",
        "Juli", "Agustus", "September", "Oktober", "November", "Desember"
    ]
    bulan_tersedia = data["Bulan"].dropna().astype(str).unique().tolist()
    bulan_options = [b for b in bulan_order if b in bulan_tersedia]
    bulan = st.selectbox("Bulan", bulan_options or sorted(bulan_tersedia))
    upload = st.number_input(
        "Upload (Mbps)",
        min_value=0.0,
        max_value=1000.0,
        value=float(data["Upload_Mbps"].median()),
        step=0.1
    )

if st.button("🔍 Prediksi Kualitas Internet", type="primary", use_container_width=True):
    input_data = pd.DataFrame([{
        "Wilayah_1": wilayah1,
        "Wilayah_2": wilayah2,
        "Wilayah_3": wilayah3,
        "Wilayah_4": wilayah4,
        "Bulan": bulan,
        "Upload_Mbps": upload
    }], columns=FEATURES)

    try:
        prediction = model.predict(input_data)[0]
        st.success(f"Hasil klasifikasi kualitas internet: **{prediction}**")

        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(input_data)[0]
            probability_df = pd.DataFrame({
                "Kelas": model.classes_,
                "Probabilitas (%)": probabilities * 100
            }).sort_values("Probabilitas (%)", ascending=False)
            st.subheader("Probabilitas Prediksi")
            st.dataframe(
                probability_df.style.format({"Probabilitas (%)": "{:.2f}%"}),
                use_container_width=True,
                hide_index=True
            )
            fig3 = px.bar(
                probability_df, x="Kelas", y="Probabilitas (%)",
                color="Kelas", title="Probabilitas Setiap Kelas"
            )
            st.plotly_chart(fig3, use_container_width=True)
    except Exception as e:
        st.error(f"Prediksi gagal. Periksa input dan kompatibilitas model: {e}")

st.divider()
st.subheader("Hasil Analisis Model Part 2")
st.info(
    "Berdasarkan laporan Part 2, akurasi training adalah 99,46% "
    "dan akurasi testing adalah 46,24%. Terdapat indikasi overfitting, "
    "sehingga hasil prediksi aplikasi perlu ditafsirkan dengan hati-hati."
)

for image_name, caption in [
    ("confusion_matrix.png", "Confusion Matrix"),
    ("grafik_akurasi.png", "Grafik Akurasi"),
    ("feature_importance.png", "Feature Importance")
]:
    image_path = os.path.join(BASE_DIR, image_name)
    if os.path.exists(image_path):
        st.image(image_path, caption=caption, use_container_width=True)

st.caption("Proyek Tugas Besar Machine Learning — Tristiyanto | 202343501602")
