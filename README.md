# Internet Quality Classifier

Aplikasi Streamlit untuk proyek Tugas Besar Machine Learning:
Sistem Klasifikasi Kualitas Kecepatan Internet Mobile Broadband di Indonesia.

## File utama
- `app.py`: source code aplikasi.
- `model_random_forest_internet.pkl`: model Random Forest dari Part 2.
- `dataset_preprocessing.csv`: data hasil preprocessing Part 2.
- `requirements.txt`: dependensi aplikasi.
- File PNG: visualisasi hasil evaluasi Part 2.

## Menjalankan aplikasi
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Fitur model
Model menggunakan enam fitur:
`Wilayah_1`, `Wilayah_2`, `Wilayah_3`, `Wilayah_4`, `Bulan`, dan `Upload_Mbps`.

Target kelas: Rendah, Sedang, Tinggi.

## Catatan evaluasi
Laporan Part 2 mencatat akurasi training 99,46% dan testing 46,24%,
yang menunjukkan indikasi overfitting. Hasil prediksi perlu ditafsirkan
dengan hati-hati.


## Format file model (.pth)
File `model_random_forest_internet.pth` berisi model Scikit-learn Random Forest yang diserialisasi menggunakan Joblib. Ekstensi `.pth` digunakan untuk menyesuaikan nama file yang diminta pada instruksi tugas; file ini bukan checkpoint PyTorch. Aplikasi memuatnya menggunakan `joblib.load`.
