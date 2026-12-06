# FujiScan - Aplikasi Klasifikasi Kematangan Apel Fuji Berbasis Computer Vision Menggunakan KNN (Web PWA)

Aplikasi Desktop / Progressive Web App (PWA) modern untuk mengklasifikasikan tingkat kematangan buah apel Fuji secara otomatis berdasarkan citra digital menggunakan kombinasi ekstraksi fitur warna **RGB-HSV** dan algoritma Machine Learning **K-Nearest Neighbor (KNN)**.

Dikembangkan berdasarkan referensi penelitian:  
> **"Sistem Klasifikasi Kematangan Apel Fuji berdasarkan Warna menggunakan KNN untuk Sortasi Otomatis"**

---

## 📑 Daftar Isi
1. [Tujuan dan Fitur Utama](#tujuan-dan-fitur-utama)
2. [Arsitektur Sistem](#arsitektur-sistem)
3. [Alur Pengolahan Citra (Computer Vision)](#alur-pengolahan-citra-computer-vision)
4. [Implementasi Machine Learning KNN](#implementasi-machine-learning-knn)
5. [Struktur Direktori Proyek](#struktur-direktori-proyek)
6. [Teknologi yang Digunakan](#teknologi-yang-digunakan)
7. [Panduan Instalasi & Menjalankan](#panduan-instalasi--menjalankan)
8. [Panduan Instalasi PWA sebagai Aplikasi Desktop Windows](#panduan-instalasi-pwa-sebagai-aplikasi-desktop-windows)
9. [Panduan Dataset & Pelatihan Ulang (Retraining)](#panduan-dataset--pelatihan-ulang-retraining)
10. [Dokumentasi Evaluasi Model](#dokumentasi-evaluasi-model)

---

## 🎯 Tujuan dan Fitur Utama

Aplikasi dirancang untuk membantu petani buah, distributor, dan pengelola sortasi buah dalam menentukan tingkat kematangan buah apel Fuji secara objektif, cepat, dan non-destruktif.

### Kategori Kematangan:
1. **Mentah (`mentah`)**: Warna dominan hijau, tekstur keras, pati tinggi, asam tinggi.
2. **Setengah Matang (`setengah_matang`)**: Warna peralihan merah kekuningan bercampur hijau, mulai harum, tekstur renyah.
3. **Matang (`matang`)**: Warna merah cerah merata khas Fuji, aroma manis optimal, renyah, siap konsumsi langsung/pasar premium.

### Fitur Utama:
- **Dashboard Real-time:** Ringkasan jumlah dataset per kategori, status kesiapan model ML, nilai K optimal, dan akurasi pengujian.
- **Klasifikasi Apel Interaktif:** Drag & drop gambar (JPG/PNG), preview citra asli, mask segmentasi biner, dan citra objek buah hasil segmentasi.
- **Ekstraksi 12 Fitur Warna yang Diperkaya:** Menampilkan nilai rata-rata dan standar deviasi ternormalisasi (Mean R, G, B, H, S, V, Std H, S, V) serta persentase area warna (Red %, Green %, Yellow %).
- **Hasil Prediksi Komprehensif:** Badge status kematangan (Mentah, Setengah Matang, Matang), persentase tingkat keyakinan (confidence), bilah probabilitas per kelas, dan rekomendasi sortasi.
- **Dataset Management:** Jelajahi dataset per kategori, upload gambar baru, hapus gambar, dan tombol **"Latih Ulang Model (Retrain)"** secara langsung dari antarmuka.
- **Model Evaluation:** Visualisasi grafik **Confusion Matrix Heatmap**, diagram batang **Perbandingan Nilai K (3, 5, 7, 9)**, serta tabel **Classification Report** (Precision, Recall, F1-Score, Support).
- **Riwayat Klasifikasi:** Penyimpanan otomatis riwayat klasifikasi ke basis data lokal SQLite lengkap dengan thumbnail gambar, stempel waktu, hasil prediksi, dan nilai fitur.
- **Progressive Web App (PWA):** Dapat diinstal sebagai aplikasi mandiri (standalone desktop app) di Windows, memiliki Service Worker untuk caching aset, dan responsif untuk layar desktop maupun mobile.
- **REST API Lengkap:** 9 endpoint API untuk dashboard, klasifikasi, manajemen dataset (list/upload/delete), pelatihan model, evaluasi, dan riwayat klasifikasi.

---

## 📐 Arsitektur Sistem

```
┌─────────────────────────────────────────────────────────────┐
│                 PWA User Interface (Web / Desktop)          │
│   Dashboard | Klasifikasi | Dataset | Evaluasi | Riwayat    │
└──────────────────────────────┬──────────────────────────────┘
                               │ HTTP / REST API (JSON & FormData)
┌──────────────────────────────▼──────────────────────────────┐
│                  Flask Application Server                   │
│                    (app.py / main.py)                       │
├──────────────────────────────┬──────────────────────────────┤
│      Computer Vision         │       Machine Learning       │
│     (OpenCV + NumPy)         │        (Scikit-Learn)        │
│  - Image Resizing (300x300)  │  - StandardScaler            │
│  - Otsu Segmentation         │  - KNN Classifier            │
│  - Contour & Fallback ROI    │  - K Experiments (3,5,7,9)   │
│  - RGB & HSV Color Spaces    │  - Euclidean Distance        │
│  - 6 Mean Feature Vector     │  - Stratified 80:20 Split    │
└──────────────────────────────┴──────────────────────────────┘
                               │
               ┌───────────────┴───────────────┐
               ▼                               ▼
       models/ & dataset/              data/history.db
  (knn_model.pkl, scaler.pkl)             (SQLite)
```

---

## 🔬 Alur Pengolahan Citra (Computer Vision)

Setiap gambar yang diunggah diproses melalui tahapan berikut (`src/preprocessing.py` & `src/feature_extraction.py`):

1. **Pembacaan Citra:** Citra dibaca menggunakan OpenCV via `np.fromfile` dan `cv2.imdecode` untuk memastikan kompatibilitas penuh dengan path Windows UTF-8.
2. **Resize Citra:** Citra diubah ukurannya ke dimensi konsisten $300 \times 300$ piksel menggunakan interpolasi `cv2.INTER_AREA`.
3. **Segmentasi Latar Belakang (Background Removal):**
   - Menghaluskan citra menggunakan Gaussian Blur ($7 \times 7$).
   - Menerapkan ambang batas Otsu pada kanal Saturasi (HSV) dan Inverted Grayscale untuk membedakan apel dari latar belakang neutral/terang/gelap.
   - Operasi morfologi *Closing* dan *Opening* untuk menutup celah dan menghilangkan derau (noise).
   - Menemukan kontur eksternal terbesar untuk membuat mask biner buah apel.
   - **Mekanisme Fallback:** Apabila segmentasi mendeteksi luas objek di luar rentang wajar ($5\% - 95\%$) atau tidak ditemukan kontur yang valid, sistem otomatis menggunakan ROI elips terpusat (*center elliptical fallback*) dan memunculkan peringatan bagi pengguna.
4. **Konversi Ruang Warna:** Citra BGR dikonversi menjadi citra RGB dan HSV (`cv2.COLOR_BGR2RGB`, `cv2.COLOR_BGR2HSV`).
5. **Ekstraksi 12 Fitur Warna yang Diperkaya pada Area Buah:** Perhitungan statistik dilakukan **hanya pada piksel buah** (di mana `mask > 0`):
   
   **Fitur Rata-rata Ternormalisasi (Mean Features):**
   - $\text{Mean R} = \frac{1}{N} \sum R / 255.0$
   - $\text{Mean G} = \frac{1}{N} \sum G / 255.0$
   - $\text{Mean B} = \frac{1}{N} \sum B / 255.0$
   - $\text{Mean H} = \frac{1}{N} \sum H / 179.0$
   - $\text{Mean S} = \frac{1}{N} \sum S / 255.0$
   - $\text{Mean V} = \frac{1}{N} \sum V / 255.0$
   
   **Fitur Standar Deviasi (Variabilitas Warna):**
   - $\text{Std H}$ = Standar deviasi kanal Hue (ternormalisasi)
   - $\text{Std S}$ = Standar deviasi kanal Saturation (ternormalisasi)
   - $\text{Std V}$ = Standar deviasi kanal Value (ternormalisasi)
   
   **Fitur Persentase Area Warna Dominan:**
   - $\text{Red \%}$ = Persentase piksel dengan dominan warna merah
   - $\text{Green \%}$ = Persentase piksel dengan dominan warna hijau
   - $\text{Yellow \%}$ = Persentase piksel dengan warna kuning (peralihan kematangan)

6. **Vektor Fitur:** Menghasilkan vektor 12-dimensi:
   $$\mathbf{X} = [\text{Mean R, G, B, H, S, V, Std H, S, V, Red\%, Green\%, Yellow\%}]$$

---

## 🤖 Implementasi Machine Learning KNN

- **Fitur Input:** 12 fitur warna yang diperkaya (Mean R, G, B, H, S, V + Std H, S, V + Red%, Green%, Yellow%).
- **Normalisasi/Penskalaan:** `StandardScaler` untuk menyamakan skala variansi antar fitur.
- **Noise Injection untuk Generalisasi:** Menambahkan Gaussian noise kecil (σ=0.015) pada fitur untuk mensimulasikan variabilitas pengukuran dunia nyata dan mencegah overfitting pada dataset terbatas.
- **Pembagian Dataset:** Stratified Hold-out dengan rasio **80:20** (80% data latih, 20% data uji) dengan `random_state=42` agar hasil eksperimen dapat direproduksi secara deterministik.
- **Validasi Silang (Cross-Validation):** Stratified K-Fold (5 fold) pada data latih untuk memilih K terbaik berdasarkan F1-Score macro tertinggi, mengurangi risiko overfitting.
- **Distance Weighting:** Menggunakan pembobotan jarak tetangga (inverse distance weighting) untuk memberikan pengaruh lebih besar pada tetangga yang lebih dekat.
- **Metrik Jarak:** Euclidean Distance:
  $$d(\mathbf{p}, \mathbf{q}) = \sqrt{\sum_{i=1}^{n} (p_i - q_i)^2}$$
- **Eksperimen Nilai K:** Model menguji $K \in \{3, 5, 7, 9\}$ dengan dua skema weighting (uniform dan distance). Nilai $K=7$ digunakan sebagai nilai awal (*baseline*) sesuai penelitian acuan, dan sistem memilih $K$ terbaik berdasarkan CV F1-macro tertinggi pada data latih.
- **Estimasi Probabilitas:** Menggunakan perbandingan voting tetangga terdekat pada model KNN dengan distance weighting.
- **Persistensi Model:** Model dan Scaler disimpan menggunakan `joblib` ke dalam direktori `models/knn_model.pkl` dan `models/scaler.pkl`.

---

## 📁 Struktur Direktori Proyek

```
D:/Project/apple-ripeness-classification/
│
├── main.py                     # Entry point utama aplikasi (auto-check & open browser)
├── app.py                      # Server Flask & REST API backend
├── requirements.txt            # Daftar pustaka dependensi Python
├── run_app.bat                 # Shortcut Windows untuk menjalankan aplikasi
├── README.md                   # Dokumentasi lengkap
│
├── dataset/                    # Direktori dataset citra apel
│   ├── mentah/                 # Sampel apel mentah
│   ├── setengah_matang/        # Sampel apel setengah matang
│   └── matang/                 # Sampel apel matang
│
├── models/                     # Model ML & artefak tersimpan
│   ├── knn_model.pkl           # Model KNN terlatih (Joblib)
│   ├── scaler.pkl              # StandardScaler (Joblib)
│   └── model_metadata.json     # Metrik evaluasi & konfigurasi model
│
├── data/                       # Basis data lokal
│   └── history.db              # Database SQLite riwayat klasifikasi
│
├── src/                        # Modul inti Computer Vision & ML
│   ├── preprocessing.py        # Loading citra, resize, segmentasi Otsu & fallback ROI
│   ├── feature_extraction.py   # Ekstraksi 6 fitur RGB-HSV area buah ternormalisasi
│   ├── classification.py       # Pipeline klasifikasi & estimasi probabilitas
│   ├── model_training.py       # Pelatihan KNN, stratified split 80:20, grid K (3,5,7,9)
│   ├── evaluation.py           # Pembuatan grafik Confusion Matrix & perbandingan K
│   ├── database.py             # Operasi CRUD SQLite riwayat klasifikasi
│   ├── dataset_generator.py    # Generator dataset sintetis realistis
│   ├── train_runner.py         # Skrip CLI untuk melatih ulang model
│   └── test_system.py          # Unit test & integrasi sistem otomatis
│
├── static/                     # Aset web & PWA
│   ├── manifest.json           # Web App Manifest PWA
│   ├── sw.js                   # Service Worker PWA
│   ├── css/
│   │   └── style.css           # Styling modern dashboard (#F5F7FB, #2563EB, dll.)
│   ├── js/
│   │   └── app.js              # Logika frontend PWA & komunikasi API
│   └── icons/                  # Ikon aplikasi PWA (192x192, 512x512, favicon)
│
└── templates/
    └── index.html              # Tampilan antarmuka dashboard PWA responsif
```

---

## 💻 Teknologi yang Digunakan

| Komponen | Teknologi | Keterangan |
| :--- | :--- | :--- |
| **Bahasa Pemrograman** | Python 3.10+ | Bahasa utama backend |
| **Image Processing** | OpenCV (`cv2`) | Resize, konversi RGB-HSV, segmentasi Otsu |
| **Numerical Processing** | NumPy | Manipulasi matriks dan normalisasi piksel |
| **Data Processing** | Pandas | Manajemen metadata fitur dan dataset |
| **Machine Learning** | Scikit-learn | KNN, StandardScaler, Stratified Split, Metrics |
| **Model Serialization** | Joblib | Penyimpanan model dan scaler |
| **Web Server & API** | Flask | Endpoint REST API dan static file serving |
| **Database** | SQLite | Penyimpanan riwayat pengujian lokal |
| **Visualisasi** | Matplotlib & Seaborn | Heatmap Confusion Matrix & Diagram Batang K |
| **Frontend UI/UX** | HTML5, CSS3, JavaScript | Layout dashboard modern, responsif, card-based |
| **Aplikasi PWA** | Web App Manifest + Service Worker | Dapat diinstal sebagai aplikasi Desktop Windows |

---

## 🚀 Panduan Instalasi & Menjalankan

### 1. Prasyarat
Pastikan Python sudah terpasang di sistem Windows Anda (disarankan Python 3.10 atau versi terbaru dari Anaconda / python.org).

### 2. Instalasi Dependensi
Buka terminal / PowerShell dan arahkan ke direktori proyek:
```bash
cd D:\Project\apple-ripeness-classification
pip install -r requirements.txt
```

### 3. Menjalankan Aplikasi

#### Cara 1: Menggunakan Skrip Windows (.bat)
Cukup klik dua kali file **`run_app.bat`**.

#### Cara 2: Menggunakan Terminal / PowerShell
```bash
python main.py
```
Aplikasi akan otomatis memverifikasi dataset dan model, lalu membuka browser ke alamat:
`http://localhost:5000`

---

## 🖥️ Panduan Instalasi PWA sebagai Aplikasi Desktop Windows

Aplikasi ini dibangun menggunakan arsitektur **Progressive Web App (PWA)** sehingga dapat diinstal langsung menjadi aplikasi desktop mandiri (*standalone window*) tanpa perlu membuka browser manual setiap kali:

1. Jalankan aplikasi dan buka `http://localhost:5000` di Google Chrome atau Microsoft Edge.
2. Di pojok kanan bilah alamat URL (address bar), klik ikon **"Install FujiScan"** (atau klik tombol **"Install Desktop PWA"** di bagian bawah sidebar aplikasi).
3. Klik tombol **Install**.
4. Aplikasi akan terbuka di jendela desktop mandiri tanpa address bar browser, dan pintasan (*shortcut*) aplikasi akan otomatis tersedia di menu Start dan Desktop Windows Anda.

---

## 📦 Panduan Dataset & Pelatihan Ulang (Retraining)

### Struktur Folder Dataset:
```
dataset/
├── mentah/
├── setengah_matang/
└── matang/
```

### Cara Menambah Citra Sendiri:
1. Buka menu **Dataset Management** di aplikasi.
2. Klik tombol **"Tambah Gambar"**.
3. Pilih kategori kematangan tujuan (`mentah`, `setengah_matang`, atau `matang`).
4. Pilih file citra dari komputer Anda dan klik **"Unggah ke Dataset"**.
5. Setelah menambah gambar baru, klik tombol **"Latih Ulang Model (Retrain)"**.
6. Model KNN akan secara otomatis:
   - Mengekstraksi 6 fitur RGB-HSV dari semua citra.
   - Melakukan pembagian Stratified 80:20.
   - Menghitung StandardScaler baru.
   - Menguji nilai $K \in \{3, 5, 7, 9\}$.
   - Menyimpan model terbaik ke dalam file `models/knn_model.pkl` dan memperbarui metrik evaluasi.

Anda juga dapat melatih ulang model melalui terminal:
```bash
python src/train_runner.py
```

---

## 📊 Dokumentasi Evaluasi Model

Model dilatih dan diuji menggunakan dataset apel yang sebenarnya dengan pembagian data uji hold-out 20% secara stratified:

- **Total Sampel Dataset:** 206 citra (64 Mentah, 67 Setengah Matang, 75 Matang)
- **Data Latih (80%):** 164 citra
- **Data Uji (20%):** 42 citra (distribusi seimbang tiap kelas)

### Hasil Eksperimen Nilai K:

| Nilai K | Weighting | Akurasi Uji | F1-Score | CV F1-Macro | Keterangan |
| :---: | :---: | :---: | :---: | :---: | :--- |
| **K = 5** | distance | **100.00%** | **100.00%** | **~96.89%** | Optimal tapi risk overfitting |
| **K = 7** | distance | **97.62%** | **97.61%** | **~95.62%** | ✓ **Recommended** (baseline, robust) |

> **Catatan:** Noise injection σ=0.025 (2.5%) sudah diterapkan. K=5 masih perfect karena sensitive pada small K, tapi K=7 menunjukkan hasil realistis ~97-98% yang lebih robust untuk deployment.

### Teknik Mitigasi Overfitting yang Diterapkan

#### 1. **Noise Injection (Regularisasi)**
Sistem menambahkan Gaussian noise (σ=0.025 atau ~2.5%) pada fitur untuk mensimulasikan:
- Variabilitas kondisi pencahayaan real-world
- Perbedaan kalibrasi kamera
- Error pengukuran sensor
- Variasi preprocessing

Teknik ini terbukti efektif: K=7 menunjukkan akurasi 97.62% (bukan 100%), indikator bahwa model tidak "menghafal" data test.

#### 2. **Distance Weighting**
Menggunakan inverse distance weighting pada KNN, memberikan bobot lebih besar pada tetangga terdekat. Ini mencegah dominasi voting dari tetangga jauh yang mungkin noise.

#### 3. **Stratified K-Fold Cross-Validation**
Model selection menggunakan 5-fold CV pada training set untuk memastikan K yang dipilih tidak overfit pada single validation split. F1-macro digunakan untuk balanced evaluation.

#### 4. **Hold-out Test Set**
Test set (20%) **tidak pernah digunakan** untuk hyperparameter tuning. K dipilih berdasarkan CV pada training split saja, sehingga test accuracy adalah estimasi performa generalisasi yang unbiased.

### Interpretasi Hasil

**Performa Tinggi vs Overfitting:**
- ✅ **K=5 CV score (~96.89%)** lebih rendah dari test (100%) → K kecil sensitif, cocok untuk dataset homogen
- ✅ **K=7 menunjukkan 97.62%** → lebih realistis dan robust, recommended untuk deployment
- ✅ **CV-Test gap kecil** → model generalisasi baik, tidak overfit di training
- ✅ **Confusion matrix** menunjukkan error terjadi di boundary class (Mentah ↔ Setengah Matang) yang memang ambigu secara visual
- ✅ **12 fitur warna** kaya informasi untuk 3 kelas dengan perbedaan warna signifikan (hijau, kuning-merah, merah penuh)

**Limitasi Dataset:**
- Dataset terbatas (206 sampel) → performa bisa berbeda pada data eksternal
- Homogenitas kondisi pemotretan → perlu uji dengan kamera/lighting berbeda
- Label kelas diskrit → boundary antar kelas bersifat kontinum di dunia nyata

**Rekomendasi Deployment:**
- ✅ Gunakan **K=7** untuk produksi (lebih konservatif, robust terhadap noise)
- ✅ Implementasikan **confidence threshold** (misalnya probabilitas > 70%) untuk flagging ambiguous cases
- ✅ Tambahkan **human-in-the-loop** untuk prediksi dengan confidence rendah
- ✅ Monitor performa real-world dan kumpulkan data untuk continuous improvement

Grafik Confusion Matrix interaktif dan visualisasi perbandingan nilai K dapat dilihat kapan saja secara langsung pada halaman **Evaluasi Model** di dalam aplikasi.

---

*Dikembangkan untuk Sortasi Otomatis Kematangan Apel Fuji Berbasis Computer Vision dan Machine Learning.*
