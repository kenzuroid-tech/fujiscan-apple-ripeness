# Pythonware Quick Start - Apple Ripeness Classification

## 🚀 5 Menit Setup

### Step 1: Upload & Extract (1 menit)
```bash
# Di Pythonware console/terminal:
cd /path/to/app
unzip apple-ripeness-classification-deploy.zip
```

### Step 2: Install Dependencies (2 menit)
```bash
pip install -r requirements.txt
```

### Step 3: Run Application (1 menit)
```bash
# Option A: Direct
python app.py

# Option B: Gunicorn (Recommended for production)
gunicorn -w 4 -b 0.0.0.0:5000 app.py

# Option C: With custom port
PORT=8000 python app.py
```

### Step 4: Access & Test (1 menit)
- Open browser: `http://your-pythonware-domain.com:5000`
- Dashboard should show dataset counts
- Try uploading an apple image to test classification

---

## 📋 System Files Overview

```
📦 apple-ripeness-classification-deploy.zip
│
├── 🔵 app.py                          # Main Flask server
├── 📄 requirements.txt                # Install: pip install -r requirements.txt
│
├── 📂 src/                            # Core Python modules
│   ├── classification.py              # Main classification pipeline
│   ├── model_training.py              # KNN model training
│   ├── feature_extraction.py          # 12 color features extraction
│   ├── preprocessing.py               # Image processing & segmentation
│   ├── evaluation.py                  # Model evaluation & charts
│   └── database.py                    # SQLite history database
│
├── 📂 static/                         # Web application files
│   ├── manifest.json                  # PWA configuration
│   ├── sw.js                          # Service worker (offline support)
│   ├── css/style.css                 # Dashboard styling
│   ├── js/app.js                     # Frontend logic & API calls
│   └── icons/                        # App icons
│
├── 📂 templates/
│   └── index.html                    # Main dashboard HTML
│
└── 📂 dataset/                        # Pre-loaded training data
    ├── mentah/ (64 images)           # Unripe/Green apples
    ├── setengah_matang/ (67 images)  # Semi-ripe apples
    └── matang/ (75 images)           # Ripe/Red apples
```

---

## 🌐 API Endpoints Reference

### Dashboard
```bash
GET /                              # Main web interface
GET /api/dashboard                 # Dashboard data (dataset counts, model status)
```

### Image Classification
```bash
POST /api/classify                 # Classify single apple image
# Body: FormData with 'image' file
# Returns: prediction, confidence, probabilities, features, images
```

### Dataset Management
```bash
GET /api/dataset/list              # List images in category
# Query: ?category=mentah|setengah_matang|matang

POST /api/dataset/upload           # Upload new dataset images
# Body: FormData with 'category' and 'files'

DELETE /api/dataset/delete         # Delete image
# Query: ?category=...&filename=...

GET /api/dataset/image/:category/:filename  # Serve dataset image
```

### Model Training & Evaluation
```bash
POST /api/train                    # Train/retrain KNN model
GET /api/evaluation                # Get model evaluation & charts
```

### Classification History
```bash
GET /api/history                   # Get all classifications
DELETE /api/history/:id            # Delete single entry
DELETE /api/history/clear          # Clear all history
```

---

## ⚙️ Configuration Examples

### Basic Setup
```bash
python app.py
# Output: Running on http://0.0.0.0:5000
```

### Production Setup
```bash
gunicorn -w 4 -b 0.0.0.0:5000 app.py
# 4 workers for handling concurrent requests
```

### Custom Port
```bash
PORT=8080 python app.py
# Output: Running on http://0.0.0.0:8080
```

### With Environment Variables
```bash
export FLASK_ENV=production
export PORT=5000
export DEBUG=False
python app.py
```

---

## 📊 Expected Dashboard Output

When you first access the app, dashboard should show:

```
Dataset Summary:
├── Mentah (Unripe): 64 images
├── Setengah Matang (Semi-ripe): 67 images
└── Matang (Ripe): 75 images
Total: 206 images

Model Status:
├── Is Trained: false (initially)
├── Best K: - (not trained yet)
└── Accuracy: - (not trained yet)
```

After first training:
```
Model Status:
├── Is Trained: true ✓
├── Best K: 7
└── Accuracy: 97.62%
```

---

## 🔄 Training the Model

The model trains automatically when dataset is updated. You can also trigger manually:

```bash
# Via API
curl -X POST http://localhost:5000/api/train

# Via Python
python src/train_runner.py
```

Training output:
```
[*] Loading dataset...
[*] Extracting features...
[*] Training KNN with K=3,5,7,9...
[*] Best K: 7 (CV F1-macro: 95.62%)
[*] Test Accuracy: 97.62%
[*] Model saved: models/knn_model.pkl
```

---

## 🧪 Quick Test

### Test 1: Check API is responding
```bash
curl http://localhost:5000/api/dashboard
# Should return: {"status": "success", "dataset": {...}, "model": {...}}
```

### Test 2: Upload an apple image
- Go to `http://localhost:5000`
- Click "Upload Gambar"
- Select any JPG/PNG apple image
- System will classify and show results

### Test 3: Check Classification History
```bash
curl http://localhost:5000/api/history
# Should return: {"status": "success", "history": [...]}
```

---

## 🔍 Monitoring

### Check if app is running
```bash
curl http://localhost:5000/
# If running: Returns HTML content
# If not: Connection refused
```

### View logs
```bash
# App logs (if running directly):
# Output in terminal

# System logs (if using systemd):
journalctl -u apple-ripeness -f

# Gunicorn logs:
gunicorn ... --access-logfile -  # stdout
gunicorn ... --error-logfile -   # stderr
```

### Check server status
```bash
ps aux | grep python           # See if process running
lsof -i :5000                 # Check port 5000 usage
```

---

## 🆘 Common Issues & Solutions

| Issue | Solution |
|-------|----------|
| **ModuleNotFoundError** | `pip install -r requirements.txt` |
| **Port 5000 already in use** | `PORT=8080 python app.py` or `lsof -i :5000` to find process |
| **OpenCV error** | `pip install opencv-python-headless` |
| **Dataset not loading** | Verify `dataset/` folder exists with subdirectories |
| **Model not training** | Check dataset has ≥10 images per class |
| **Slow classification** | Normal for first run; subsequent runs cached |
| **Database locked** | Restart application |

---

## 📱 Accessing as PWA (Desktop App)

1. Open app in Chrome/Edge: `http://localhost:5000`
2. Click **Install** button in address bar OR bottom toolbar
3. App installs as standalone desktop application
4. Accessible from Start Menu & Desktop shortcuts

---

## 🛠️ Advanced: Kubernetes Deployment

If using Pythonware with Kubernetes:

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: apple-ripeness
spec:
  replicas: 2
  selector:
    matchLabels:
      app: apple-ripeness
  template:
    metadata:
      labels:
        app: apple-ripeness
    spec:
      containers:
      - name: app
        image: python:3.11
        workDir: /app
        command: ["gunicorn", "-w", "4", "-b", "0.0.0.0:5000", "app.py"]
        ports:
        - containerPort: 5000
        resources:
          requests:
            memory: "512Mi"
            cpu: "250m"
          limits:
            memory: "1Gi"
            cpu: "500m"
---
apiVersion: v1
kind: Service
metadata:
  name: apple-ripeness-service
spec:
  selector:
    app: apple-ripeness
  ports:
  - protocol: TCP
    port: 80
    targetPort: 5000
  type: LoadBalancer
```

---

## 📝 Notes

- **First training**: ~5-10 seconds
- **Image classification**: ~50-100ms per image
- **Concurrent users**: 4 workers support ~10-20 simultaneous requests
- **Database**: SQLite (suitable for <1000 classifications/day)
- **Storage**: ~1GB for dataset + models + database

---

## 🎯 Next Steps

1. ✅ Deploy ZIP file
2. ✅ Install dependencies
3. ✅ Run application
4. ✅ Access dashboard
5. ✅ Test with sample image
6. ✅ Monitor logs
7. ✅ Setup backup (history.db)
8. ✅ Configure SSL/HTTPS for production

---

**Ready to go! 🚀**

For detailed documentation, see `DEPLOYMENT_GUIDE.md` and `README.md`
