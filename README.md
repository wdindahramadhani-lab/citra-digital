# 🧵 Klasifikasi Motif Tenun Buton dan Muna

**Sistem Klasifikasi Motif Tenun Buton dan Muna Menggunakan Fitur LBP, GLCM, dan HSV Berbasis SVM**

Aplikasi web berbasis [Streamlit](https://streamlit.io/) untuk mengenali asal motif kain tenun (**Buton** atau **Muna**, Sulawesi Tenggara) dari sebuah foto. Foto diolah menjadi fitur tekstur dan warna, lalu diklasifikasikan oleh model **Support Vector Machine (SVM)**.

---

## 🔗 Tautan Proyek

- **Aplikasi Web Live (Streamlit Cloud):** [Buka Aplikasi](https://citra-digital-klasifikasi-citra-tenun.streamlit.app/) 
- **Notebook Eksperimen (Google Colab):** [Buka Notebook](https://colab.research.google.com/drive/10LWA5gQyKqg9ViZ5fBm7ckELOi64lEch?usp=sharing) 
- **Sumber Dataset Asli (Google Drive):** [Folder](https://drive.google.com/drive/folders/1JhJa8TMIGu-L6hgGYJkcHLjcUvJJggjw) 
- **Repositori GitHub:** [wdindahramadhani-lab](https://github.com/wdindahramadhani-lab/citra-digital)

---

## ✨ Fitur Aplikasi

| Halaman | Fungsi |
|---|---|
| 🏠 **Beranda** | Ringkasan proyek, statistik dataset, dan alur kerja sistem |
| 🔍 **Klasifikasi** | Unggah satu atau beberapa foto sekaligus, lalu lihat kelas motif, tingkat keyakinan, ringkasan warna HSV, warna dominan, sebaran hue, dan nilai tekstur GLCM |
| 🧪 **Visualisasi Fitur** | Melihat tiap tahap pengolahan citra: Asli, Grayscale, CLAHE, peta LBP, serta kanal Hue, Saturation, dan Value |
| ℹ️ **Tentang** | Penjelasan fitur yang dipakai beserta pengaturan dan dimensinya |

---

## 🔬 Metode

### Alur pemrosesan

```
Foto → Resize 256×256 → Grayscale → CLAHE → Ekstraksi fitur (LBP + GLCM + HSV) → StandardScaler → SVM → Kelas motif
```

### Fitur yang diekstraksi (total 152 dimensi)

| Fitur | Yang diukur | Pengaturan | Dimensi |
|---|---|---|---|
| **LBP** (Local Binary Pattern) | Pola tekstur lokal | Multi-skala `(P=8, R=1)`, `(16, 2)`, `(24, 3)`, metode *uniform* | 54 |
| **GLCM** (Gray-Level Co-occurrence Matrix) | contrast, dissimilarity, homogeneity, energy, correlation, ASM | Jarak 1, 2, 4 · 4 sudut (0°, 45°, 90°, 135°) · 32 level abu-abu | 72 |
| **HSV** | Rata-rata dan simpangan baku H, S, V, plus histogram hue dan saturasi | Histogram hue 12 bin, saturasi 8 bin | 26 |

### Model

- Algoritma: `Pipeline(StandardScaler → SVC)`
- Kernel RBF, `C=1`, `gamma=0.01`, `class_weight='balanced'`
- Fitur terpilih: **Tekstur + Warna** (LBP + GLCM + HSV)
- Kelas: `Buton`, `Muna`

---

## 📊 Hasil Evaluasi

Dataset berisi **5.011 citra** (Buton: 2.509 · Muna: 2.502), dievaluasi dengan **nested cross-validation 5-fold**.

### Rata-rata 5 fold

| Metrik | Rata-rata |
|---|---|
| Accuracy | **78,88%** (± 2,90) |
| Precision | 80,39% (± 2,64) |
| Recall | 78,89% (± 2,82) |
| F1-Score | 78,60% (± 3,02) |

### Per fold

| Fold | Accuracy | Precision | Recall | F1-Score |
|:-:|:-:|:-:|:-:|:-:|
| 1 | 0,7490 | 0,7773 | 0,7518 | 0,7438 |
| 2 | 0,8192 | 0,8405 | 0,8191 | 0,8163 |
| 3 | 0,7805 | 0,7871 | 0,7787 | 0,7784 |
| 4 | 0,7797 | 0,7925 | 0,7796 | 0,7772 |
| 5 | 0,8156 | 0,8220 | 0,8155 | 0,8146 |

### Perbandingan 4 skenario fitur

| Peringkat | Fitur | Jumlah Fitur | Accuracy (mean ± SD) | F1-Score (mean) |
|:-:|---|:-:|:-:|:-:|
| 1 | MobileNetV2 + Tekstur + Warna | 1.432 | 79,20% ± 2,95 | 78,62% |
| 2 | **Tekstur + Warna** *(dipakai di aplikasi)* | 152 | 78,88% ± 2,90 | 78,60% |
| 3 | MobileNetV2 saja | 1.280 | 77,46% ± 2,92 | 76,82% |
| 4 | LBP + GLCM | 126 | 71,27% ± 1,87 | 70,93% |

> Tekstur + Warna dipilih untuk aplikasi karena selisih akurasinya hanya sekitar 0,3 poin dari kombinasi dengan MobileNetV2, sementara fiturnya jauh lebih ringan (152 vs 1.432 dimensi). Menambahkan warna HSV menaikkan akurasi sekitar 7,6 poin dibanding LBP + GLCM saja.

### Confusion matrix (prediksi out-of-fold)

| Aktual \ Prediksi | Buton | Muna |
|---|:-:|:-:|
| **Buton** | 2.249 | 260 |
| **Muna** | 799 | 1.703 |

Model lebih sering salah menebak motif **Muna sebagai Buton** (799 kasus) daripada sebaliknya (260 kasus).

---

## 📁 Struktur Berkas

```
.
├── app.py                              # Aplikasi Streamlit
├── model_tenun_final.pkl               # Model SVM terlatih (joblib)
├── images.jpg                          # Gambar latar halaman Beranda
├── requirements.txt                    # Dependensi Python
├── evaluasi_svm_nested_per_fold.csv    # Hasil evaluasi per fold
├── perbandingan_final_4_metode.csv     # Perbandingan 4 skenario fitur
└── prediksi_oof_svm.csv                # Prediksi out-of-fold (label aktual vs prediksi)
```

---

## 🚀 Cara Menjalankan

### 1. Prasyarat

- Python 3.10 atau lebih baru

### 2. Instal dependensi

```bash
# (opsional) buat virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

### 3. Jalankan aplikasi

```bash
streamlit run app.py
```

Buka `http://localhost:8501` di browser.

> ⚠️ **Penting:** model dilatih dengan `scikit-learn==1.6.1`. Gunakan versi yang sama (sudah diatur di `requirements.txt`) agar model dapat dimuat tanpa peringatan atau hasil yang berbeda.

---

## ☁️ Deploy ke Streamlit Community Cloud

1. Unggah semua berkas di atas ke repositori GitHub (`app.py`, `model_tenun_final.pkl`, `images.jpg`, `requirements.txt`).
2. Buka [share.streamlit.io](https://share.streamlit.io), pilih repositori, dan arahkan *main file* ke `app.py`.
3. Klik **Deploy**.

---

## 📝 Catatan

- **Tingkat keyakinan** di halaman Klasifikasi dihitung dari `decision_function` SVM, jadi nilainya **perkiraan**, bukan probabilitas yang sudah dikalibrasi.
- Jika skor keputusan sangat dekat dengan batas kelas, aplikasi menampilkan peringatan agar pengguna memakai foto yang lebih dekat dan terang.
- Konstanta praproses dan ekstraksi fitur di `app.py` (`IMG_SIZE`, `JARAK`, `SUDUT`, `LBP_MULTI`, `BIN_H`, `BIN_S`) **harus sama** dengan yang dipakai saat pelatihan model.
- Untuk hasil terbaik, gunakan foto kain tenun yang jelas, dekat, dan pencahayaan cukup.

---

## 🧰 Teknologi

Python · Streamlit · scikit-learn · scikit-image · OpenCV · NumPy · Pandas · Pillow · joblib

---

## 📄 Lisensi

Tambahkan lisensi proyek Anda di sini (misalnya MIT).
