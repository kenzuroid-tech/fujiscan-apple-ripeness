# Panduan Deployment ke Pythonware

## 📦 File ZIP Deployment

**Nama File:** `apple-ripeness-classification-deploy.zip`  
**Ukuran:** ~9.97 MB  
**Lokasi:** `d:\Project\apple-ripeness-classification\apple-ripeness-classification-deploy.zip`

---

## ✅ Isi ZIP

ZIP deployment mencakup:
- ✅ **app.py** - Flask server utama
- ✅ **requirements.txt** - Dependencies Python
- ✅ **src/** - Semua module Python (preprocessing, classification, training, database, evaluation)
- ✅ **static/** - Aset web (HTML, CSS, JS, manifest, service worker, icons)
- ✅ **templates/** - Template HTML (index.html)
- ✅ **dataset/** - Dataset training (mentah, setengah_matang, matang)

---

## 🚀 Instruksi Deployment ke Pythonware

### 1. Upload ZIP ke Pythonware
- Masuk ke dashboard Pythonware
- Upload file `apple-ripeness-classification-deploy.zip`
- Extract di server

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Jalankan Aplikasi
```bash
python app.py
```

Atau dengan Gunicorn:
```bash
gunicorn -w 4 -b 0.0.0.0:5000 app.py
```

### 4. Akses Aplikasi
Buka browser ke:
```
http://your-pythonware-domain.com:5000
```

---

## 📋 Requirements

Aplikasi memerlukan:
- Python 3.10+
- Semua dependencies listed di `requirements.txt`:
  - opencv-python-headless
  - numpy
  - pandas
  - scikit-learn
  - joblib
  - matplotlib
  - seaborn
  - flask
  - werkzeug
  - gunicorn

---

## ⚙️ Konfigurasi Environment Variables (Opsional)

```bash
export PORT=5000              # Port default
export FLASK_ENV=production   # Production mode
```

---

## 📂 Struktur Folder di Server

```
apple-ripeness-classification/
├── app.py                    # Entry point Flask
├── requirements.txt
├── src/                      # Module Python
│   ├── classification.py
│   ├── model_training.py
│   ├── feature_extraction.py
│   ├── preprocessing.py
│   ├── evaluation.py
│   ├── database.py
│   └── ...
├── static/                   # Aset web
│   ├── manifest.json
│   ├── sw.js
│   ├── css/
│   ├── js/
│   └── icons/
├── templates/
│   └── index.html
├── dataset/                  # Dataset training
│   ├── mentah/
│   ├── setengah_matang/
│   └── matang/
├── models/                   # Model ML (akan dibuat saat training)
│   ├── knn_model.pkl
│   └── scaler.pkl
└── data/                     # Database lokal
    └── history.db
```

---

## 🔄 Pelatihan Ulang Model (Retraining)

Setelah deployment, Anda dapat melatih ulang model melalui:

**Metode 1: API Endpoint**
```bash
curl -X POST http://localhost:5000/api/train
```

**Metode 2: Terminal**
```bash
python src/train_runner.py
```

---

## 🌐 API Endpoints

| Endpoint | Metode | Deskripsi |
| --- | --- | --- |
| `/` | GET | Dashboard utama |
| `/api/dashboard` | GET | Data dashboard (jumlah dataset, status model) |
| `/api/classify` | POST | Klasifikasi apel dari image |
| `/api/dataset/list` | GET | List dataset per kategori |
| `/api/dataset/upload` | POST | Upload dataset baru |
| `/api/dataset/delete` | DELETE | Hapus dataset |
| `/api/train` | POST | Latih ulang model |
| `/api/evaluation` | GET | Evaluasi & grafik model |
| `/api/history` | GET | Riwayat klasifikasi |
| `/api/history/<id>` | DELETE | Hapus riwayat |
| `/api/history/clear` | DELETE | Bersihkan semua riwayat |

---

## 🛡️ Catatan Keamanan

- Aplikasi dirancang untuk penggunaan internal/lokal
- Untuk production, tambahkan:
  - HTTPS/SSL
  - Authentication & Authorization
  - Rate limiting
  - Input validation lebih ketat
  - Security headers

---

## 🐛 Troubleshooting

### Error: Module not found
```bash
pip install -r requirements.txt
```

### Error: Port already in use
```bash
# Gunakan port berbeda:
PORT=8080 python app.py
```

### Error: OpenCV headless issue
```bash
pip install opencv-python-headless
```

---

## 📞 Support

Untuk pertanyaan atau issue, silakan hubungi tim development.

---

**Last Updated:** December 7, 2026  
**Version:** 1.0
