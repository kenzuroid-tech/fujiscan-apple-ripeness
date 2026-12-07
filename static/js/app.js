/**
 * FujiScan - Apple Ripeness Classification Web PWA Frontend
 */

let currentSection = 'dashboard';
let currentDatasetCategory = 'mentah';
let deferredInstallPrompt = null;
let cameraStream = null;
let currentFacingMode = 'environment';

document.addEventListener('DOMContentLoaded', () => {
  initPWA();
  initNavigation();
  initClassification();
  initDatasetManager();
  initPlotFeature();
  initHistory();
  loadDashboardData();
});

// ======================== PWA SUPPORT ========================
function initPWA() {
  if ('serviceWorker' in navigator) {
    window.addEventListener('load', () => {
      navigator.serviceWorker.register('/static/sw.js')
        .then(reg => {
          console.log('ServiceWorker registered:', reg.scope);
          reg.update();
        })
        .catch(err => console.log('ServiceWorker registration failed:', err));
    });
  }

  const installBtn = document.getElementById('pwa-install-btn');
  window.addEventListener('beforeinstallprompt', (e) => {
    e.preventDefault();
    deferredInstallPrompt = e;
    if (installBtn) {
      installBtn.style.display = 'inline-flex';
      installBtn.addEventListener('click', async () => {
        if (deferredInstallPrompt) {
          deferredInstallPrompt.prompt();
          await deferredInstallPrompt.userChoice;
          deferredInstallPrompt = null;
          installBtn.style.display = 'none';
        }
      });
    }
  });

  window.addEventListener('appinstalled', () => {
    showToast('Aplikasi berhasil diinstal di perangkat Anda!', 'success');
    if (installBtn) installBtn.style.display = 'none';
  });
}

// ======================== NAVIGATION ========================
function navigateTo(target) {
  const navItems = document.querySelectorAll('.nav-item');
  const sections = document.querySelectorAll('.page-section');
  const navLinks = document.getElementById('nav-links');

  navItems.forEach(n => {
    n.classList.toggle('active', n.dataset.target === target);
  });

  sections.forEach(s => s.classList.remove('active'));
  const activeSection = document.getElementById(`section-${target}`);
  if (activeSection) activeSection.classList.add('active');

  currentSection = target;

  if (navLinks && navLinks.classList.contains('open')) {
    navLinks.classList.remove('open');
  }

  window.scrollTo({ top: 0, behavior: 'smooth' });

  if (target !== 'classify') {
    stopCameraStream();
  }

  if (target === 'dashboard') loadDashboardData();
  if (target === 'dataset') loadDatasetCategory(currentDatasetCategory);
  if (target === 'evaluation') loadEvaluationData();
  if (target === 'history') loadHistoryData();
}

function openDatasetCategory(category) {
  currentDatasetCategory = category;
  document.querySelectorAll('.tab-btn').forEach(btn => {
    btn.classList.toggle('active', btn.dataset.category === category);
  });
  navigateTo('dataset');
}

function initNavigation() {
  const navItems = document.querySelectorAll('.nav-item');
  const navLinks = document.getElementById('nav-links');
  const toggleBtn = document.getElementById('mobile-toggle');

  if (toggleBtn && navLinks) {
    toggleBtn.addEventListener('click', () => {
      navLinks.classList.toggle('open');
    });
  }

  navItems.forEach(item => {
    item.addEventListener('click', () => {
      const target = item.dataset.target;
      if (target) navigateTo(target);
    });
  });
}

// ======================== DASHBOARD ========================
async function loadDashboardData() {
  try {
    const res = await fetch('/api/dashboard');
    const data = await res.json();

    if (data.status === 'success') {
      document.getElementById('dash-total-dataset').textContent = data.dataset.total;
      document.getElementById('dash-count-mentah').textContent = data.dataset.mentah;
      document.getElementById('dash-count-setengah').textContent = data.dataset.setengah_matang;
      document.getElementById('dash-count-matang').textContent = data.dataset.matang;

      const modelBadge = document.getElementById('model-status-badge');
      const topbarBadge = document.getElementById('topbar-model-badge');

      if (data.model.is_trained) {
        const text = `Model Aktif · K=${data.model.best_k} (${(data.model.accuracy * 100).toFixed(1)}%)`;
        modelBadge.textContent = 'Siap';
        modelBadge.className = 'badge-status ready';
        topbarBadge.innerHTML = `<span class="status-dot"></span> ${text}`;
        topbarBadge.className = 'badge-status ready';

        document.getElementById('dash-model-acc').textContent = `${(data.model.accuracy * 100).toFixed(1)}%`;
        document.getElementById('dash-model-k').textContent = `K = ${data.model.best_k}`;
      } else {
        modelBadge.textContent = 'Belum Dilatih';
        modelBadge.className = 'badge-status not-ready';
        topbarBadge.innerHTML = `<span class="status-dot"></span> Model Belum Dilatih`;
        topbarBadge.className = 'badge-status not-ready';

        document.getElementById('dash-model-acc').textContent = '-';
        document.getElementById('dash-model-k').textContent = '-';
      }
    }
  } catch (err) {
    console.error('Error loading dashboard:', err);
  }
}

// ======================== CAMERA HELPERS ========================
function stopCameraStream() {
  if (cameraStream) {
    cameraStream.getTracks().forEach(track => track.stop());
    cameraStream = null;
  }
  const video = document.getElementById('camera-video');
  const guide = document.getElementById('camera-guide');
  const placeholder = document.getElementById('camera-placeholder');
  const btnCapture = document.getElementById('btn-capture-photo');
  const btnSwitch = document.getElementById('btn-switch-camera');
  const btnStop = document.getElementById('btn-stop-camera');

  if (video) {
    video.srcObject = null;
    video.style.display = 'none';
  }
  if (guide) guide.style.display = 'none';
  if (placeholder) placeholder.style.display = 'flex';
  if (btnCapture) btnCapture.disabled = true;
  if (btnSwitch) btnSwitch.style.display = 'none';
  if (btnStop) btnStop.style.display = 'none';
}

async function startCameraStream() {
  const statusText = document.getElementById('camera-status-text');
  const video = document.getElementById('camera-video');
  const guide = document.getElementById('camera-guide');
  const placeholder = document.getElementById('camera-placeholder');
  const btnCapture = document.getElementById('btn-capture-photo');
  const btnSwitch = document.getElementById('btn-switch-camera');
  const btnStop = document.getElementById('btn-stop-camera');

  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    if (statusText) {
      statusText.innerHTML = 'Browser tidak mendukung kamera langsung. Silakan gunakan tautan <strong>kamera bawaan perangkat</strong> di bawah.';
    }
    showToast('Kamera langsung membutuhkan HTTPS atau browser modern', 'warning');
    return;
  }

  stopCameraStream();
  if (statusText) statusText.textContent = 'Meminta izin akses kamera...';

  try {
    cameraStream = await navigator.mediaDevices.getUserMedia({
      video: {
        facingMode: { ideal: currentFacingMode },
        width: { ideal: 1280 },
        height: { ideal: 960 }
      },
      audio: false
    });

    video.srcObject = cameraStream;
    video.style.display = 'block';
    placeholder.style.display = 'none';
    guide.style.display = 'flex';
    btnCapture.disabled = false;
    btnSwitch.style.display = 'inline-flex';
    btnStop.style.display = 'inline-flex';
  } catch (err) {
    console.error('Camera error:', err);
    let msg = 'Tidak dapat mengakses kamera.';
    if (err.name === 'NotAllowedError' || err.name === 'PermissionDeniedError') {
      msg = 'Izin kamera ditolak. Harap izinkan akses kamera di ikon gembok/pengaturan browser Anda.';
    } else if (err.name === 'NotFoundError' || err.name === 'DevicesNotFoundError') {
      msg = 'Tidak ada kamera yang terdeteksi pada perangkat ini.';
    } else if (err.name === 'NotReadableError') {
      msg = 'Kamera sedang digunakan oleh aplikasi lain.';
    }
    if (statusText) statusText.textContent = msg;
    showToast(msg, 'danger');
  }
}

// ======================== CLASSIFICATION ========================
function initClassification() {
  const dropZone = document.getElementById('drop-zone');
  const fileInput = document.getElementById('file-input');
  const nativeCameraInput = document.getElementById('native-camera-input');
  const btnClassify = document.getElementById('btn-classify');

  const tabUpload = document.getElementById('tab-mode-upload');
  const tabCamera = document.getElementById('tab-mode-camera');
  const cameraPanel = document.getElementById('camera-panel');
  const btnStartCamera = document.getElementById('btn-start-camera');
  const btnCapturePhoto = document.getElementById('btn-capture-photo');
  const btnSwitchCamera = document.getElementById('btn-switch-camera');
  const btnStopCamera = document.getElementById('btn-stop-camera');

  let selectedFile = null;

  // Mode Tabs
  if (tabUpload && tabCamera) {
    tabUpload.addEventListener('click', () => {
      tabUpload.classList.add('active');
      tabCamera.classList.remove('active');
      dropZone.style.display = 'block';
      cameraPanel.classList.remove('active');
      stopCameraStream();
    });

    tabCamera.addEventListener('click', () => {
      tabCamera.classList.add('active');
      tabUpload.classList.remove('active');
      dropZone.style.display = 'none';
      cameraPanel.classList.add('active');
      startCameraStream();
    });
  }

  if (btnStartCamera) {
    btnStartCamera.addEventListener('click', () => startCameraStream());
  }

  if (btnStopCamera) {
    btnStopCamera.addEventListener('click', () => stopCameraStream());
  }

  if (btnSwitchCamera) {
    btnSwitchCamera.addEventListener('click', () => {
      currentFacingMode = currentFacingMode === 'environment' ? 'user' : 'environment';
      startCameraStream();
    });
  }

  if (btnCapturePhoto) {
    btnCapturePhoto.addEventListener('click', () => {
      const video = document.getElementById('camera-video');
      const canvas = document.getElementById('camera-canvas');
      if (!video || !video.videoWidth) {
        showToast('Kamera belum siap, tunggu sebentar.', 'warning');
        return;
      }

      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
      const ctx = canvas.getContext('2d');
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

      canvas.toBlob((blob) => {
        if (!blob) {
          showToast('Gagal mengambil gambar dari kamera.', 'danger');
          return;
        }
        const timestamp = new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19);
        const file = new File([blob], `kamera_apel_${timestamp}.jpg`, { type: 'image/jpeg' });

        stopCameraStream();
        handleImageSelection(file, true);
      }, 'image/jpeg', 0.92);
    });
  }

  dropZone.addEventListener('click', () => fileInput.click());

  fileInput.addEventListener('change', (e) => {
    if (e.target.files.length > 0) {
      handleImageSelection(e.target.files[0]);
    }
  });

  if (nativeCameraInput) {
    nativeCameraInput.addEventListener('change', (e) => {
      if (e.target.files.length > 0) {
        handleImageSelection(e.target.files[0], true);
      }
    });
  }

  dropZone.addEventListener('dragover', (e) => {
    e.preventDefault();
    dropZone.classList.add('dragover');
  });

  dropZone.addEventListener('dragleave', () => {
    dropZone.classList.remove('dragover');
  });

  dropZone.addEventListener('drop', (e) => {
    e.preventDefault();
    dropZone.classList.remove('dragover');
    if (e.dataTransfer.files.length > 0) {
      handleImageSelection(e.dataTransfer.files[0]);
    }
  });

  function handleImageSelection(file, autoClassify = false) {
    if (!file.type.match('image.*')) {
      showToast('Harap pilih file gambar (JPG, JPEG, PNG)', 'danger');
      return;
    }
    selectedFile = file;
    const reader = new FileReader();
    reader.onload = (e) => {
      document.getElementById('preview-original').src = e.target.result;
      document.getElementById('preview-mask').src = '/static/icons/placeholder.png';
      document.getElementById('preview-segmented').src = '/static/icons/placeholder.png';
      document.getElementById('preview-row').style.display = 'flex';
      btnClassify.disabled = false;
      document.getElementById('results-card').style.display = 'none';
      document.getElementById('fallback-alert').style.display = 'none';

      if (autoClassify) {
        runClassification();
      }
    };
    reader.readAsDataURL(file);
  }

  async function runClassification() {
    if (!selectedFile) return;

    const spinner = document.getElementById('classify-spinner');
    spinner.style.display = 'inline-block';
    btnClassify.disabled = true;

    const formData = new FormData();
    formData.append('image', selectedFile);

    try {
      const res = await fetch('/api/classify', {
        method: 'POST',
        body: formData
      });
      const data = await res.json();

      if (data.status === 'success') {
        renderClassificationResults(data.data);
        showToast('Klasifikasi berhasil!', 'success');
      } else {
        showToast(data.message || 'Klasifikasi gagal', 'danger');
      }
    } catch (err) {
      showToast('Terjadi kesalahan saat memproses gambar', 'danger');
      console.error(err);
    } finally {
      spinner.style.display = 'none';
      btnClassify.disabled = false;
    }
  }

  btnClassify.addEventListener('click', runClassification);
}

function renderClassificationResults(res) {
  document.getElementById('preview-mask').src = 'data:image/png;base64,' + res.mask_base64;
  document.getElementById('preview-segmented').src = 'data:image/png;base64,' + res.segmented_base64;

  const fallbackAlert = document.getElementById('fallback-alert');
  if (res.fallback_used && res.warning) {
    fallbackAlert.textContent = 'Peringatan: ' + res.warning;
    fallbackAlert.style.display = 'block';
  } else {
    fallbackAlert.style.display = 'none';
  }

  const badge = document.getElementById('result-badge');
  badge.textContent = res.prediction_display;
  badge.className = 'prediction-badge';

  if (res.prediction_label === 'mentah') {
    badge.classList.add('badge-mentah');
  } else if (res.prediction_label === 'setengah_matang') {
    badge.classList.add('badge-setengah');
  } else {
    badge.classList.add('badge-matang');
  }

  document.getElementById('result-desc').textContent = res.description;
  document.getElementById('result-confidence').textContent = `Tingkat Keyakinan (Confidence): ${(res.confidence * 100).toFixed(1)}%`;

  const probs = res.probabilities || {};
  const pMentah = (probs.mentah || 0) * 100;
  const pSetengah = (probs.setengah_matang || 0) * 100;
  const pMatang = (probs.matang || 0) * 100;

  document.getElementById('prob-val-mentah').textContent = `${pMentah.toFixed(1)}%`;
  document.getElementById('prob-bar-mentah').style.width = `${pMentah}%`;

  document.getElementById('prob-val-setengah').textContent = `${pSetengah.toFixed(1)}%`;
  document.getElementById('prob-bar-setengah').style.width = `${pSetengah}%`;

  document.getElementById('prob-val-matang').textContent = `${pMatang.toFixed(1)}%`;
  document.getElementById('prob-bar-matang').style.width = `${pMatang}%`;

  const feat = res.features_dict || {};
  const fmt = (v) => (typeof v === 'number' ? v.toFixed(4) : '-');
  const fmtPct = (v) => (typeof v === 'number' ? `${(v * 100).toFixed(1)}%` : '-');

  document.getElementById('feat-r').textContent = fmt(feat.mean_r);
  document.getElementById('feat-g').textContent = fmt(feat.mean_g);
  document.getElementById('feat-b').textContent = fmt(feat.mean_b);
  document.getElementById('feat-h').textContent = fmt(feat.mean_h);
  document.getElementById('feat-s').textContent = fmt(feat.mean_s);
  document.getElementById('feat-v').textContent = fmt(feat.mean_v);
  document.getElementById('feat-std-h').textContent = fmt(feat.std_h);
  document.getElementById('feat-std-s').textContent = fmt(feat.std_s);
  document.getElementById('feat-std-v').textContent = fmt(feat.std_v);
  document.getElementById('feat-red-pct').textContent = fmtPct(feat.red_percentage);
  document.getElementById('feat-green-pct').textContent = fmtPct(feat.green_percentage);
  document.getElementById('feat-yellow-pct').textContent = fmtPct(feat.yellow_percentage);

  document.getElementById('results-card').style.display = 'block';
}

// ======================== DATASET MANAGEMENT ========================
function initDatasetManager() {
  const tabBtns = document.querySelectorAll('.tab-btn');
  tabBtns.forEach(btn => {
    btn.addEventListener('click', () => {
      tabBtns.forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      currentDatasetCategory = btn.dataset.category;
      loadDatasetCategory(currentDatasetCategory);
    });
  });

  const btnUploadModal = document.getElementById('btn-open-upload-modal');
  const uploadModal = document.getElementById('dataset-upload-modal');
  const closeModal = document.getElementById('close-upload-modal');
  const formUploadDataset = document.getElementById('form-upload-dataset');

  if (btnUploadModal) {
    btnUploadModal.addEventListener('click', () => {
      document.getElementById('dataset-target-category').value = currentDatasetCategory;
      uploadModal.classList.add('active');
    });
  }
  if (closeModal) {
    closeModal.addEventListener('click', () => uploadModal.classList.remove('active'));
  }

  if (formUploadDataset) {
    formUploadDataset.addEventListener('submit', async (e) => {
      e.preventDefault();
      const files = document.getElementById('dataset-files').files;
      const category = document.getElementById('dataset-target-category').value;

      if (!files.length) {
        showToast('Pilih setidaknya satu file gambar', 'danger');
        return;
      }

      const formData = new FormData();
      formData.append('category', category);
      for (let i = 0; i < files.length; i++) {
        formData.append('files', files[i]);
      }

      try {
        const res = await fetch('/api/dataset/upload', {
          method: 'POST',
          body: formData
        });
        const data = await res.json();
        if (data.status === 'success') {
          showToast(data.message, 'success');
          uploadModal.classList.remove('active');
          formUploadDataset.reset();
          loadDatasetCategory(currentDatasetCategory);
          loadDashboardData();
        } else {
          showToast(data.message, 'danger');
        }
      } catch (err) {
        showToast('Gagal mengunggah gambar ke dataset', 'danger');
      }
    });
  }

  const btnRetrain = document.getElementById('btn-retrain-model');
  const retrainModal = document.getElementById('retrain-modal');
  const closeRetrainModal = document.getElementById('close-retrain-modal');
  const retrainLog = document.getElementById('retrain-log');

  if (btnRetrain) {
    btnRetrain.addEventListener('click', async () => {
      retrainModal.classList.add('active');
      retrainLog.textContent = 'Memulai proses ekstraksi fitur RGB-HSV dari seluruh dataset...\n';

      try {
        const res = await fetch('/api/train', { 
          method: 'POST',
          headers: {
            'Content-Type': 'application/json'
          },
          body: JSON.stringify({
            add_noise: true,
            noise_std: 0.025  // 2.5% noise
          })
        });
        const data = await res.json();

        if (data.status === 'success') {
          const evalRes = data.data;
          retrainLog.textContent += `[✓] Ekstraksi fitur selesai.\n`;
          retrainLog.textContent += `[✓] Noise injection aktif (σ=0.015) untuk mencegah overfitting.\n`;
          retrainLog.textContent += `[✓] Total Sampel: ${evalRes.total_samples} (Train: ${evalRes.train_samples}, Test: ${evalRes.test_samples})\n`;
          retrainLog.textContent += `[✓] Nilai K Terbaik Terpilih: K=${evalRes.best_k} (weights: ${evalRes.best_weights || 'distance'})\n`;
          retrainLog.textContent += `[✓] Akurasi Uji: ${(evalRes.best_evaluation.accuracy * 100).toFixed(2)}%\n`;
          retrainLog.textContent += `[✓] CV F1-Macro: ${(evalRes.cv_best_f1_macro * 100).toFixed(2)}%\n`;
          retrainLog.textContent += `[✓] Model dan Scaler berhasil disimpan di folder models/!\n`;
          showToast('Pelatihan ulang model berhasil!', 'success');
          loadDashboardData();
        } else {
          retrainLog.textContent += `[X] Gagal melatih model: ${data.message}\n`;
          if (data.detail) {
            retrainLog.textContent += `\nDetail Error:\n${data.detail}\n`;
          }
          showToast(data.message, 'danger');
        }
      } catch (err) {
        retrainLog.textContent += `[X] Terjadi kesalahan: ${err.message}\n`;
        showToast('Terjadi kesalahan saat melatih model', 'danger');
        console.error('Training error:', err);
      }
    });
  }

  if (closeRetrainModal) {
    closeRetrainModal.addEventListener('click', () => retrainModal.classList.remove('active'));
  }
}

async function loadDatasetCategory(category) {
  const gallery = document.getElementById('dataset-gallery');
  gallery.innerHTML = '<p style="color: var(--ink-muted); padding: 20px;">Memuat data gambar...</p>';

  try {
    const res = await fetch(`/api/dataset/list?category=${category}`);
    const data = await res.json();

    if (data.status === 'success') {
      const items = data.images;
      document.getElementById('dataset-category-count').textContent = `Total: ${items.length} gambar`;

      if (items.length === 0) {
        gallery.innerHTML = '<p style="color: var(--ink-muted); padding: 20px;">Belum ada gambar dalam kategori ini.</p>';
        return;
      }

      gallery.innerHTML = items.map(img => `
        <div class="dataset-item">
          <img src="/api/dataset/image/${category}/${encodeURIComponent(img.filename)}" alt="${img.filename}" loading="lazy">
          <div class="dataset-item-meta">
            <span title="${img.filename}">${img.filename}</span>
            <button class="btn-del-img" onclick="deleteDatasetImage('${category}', '${img.filename}')" title="Hapus Gambar">
              <svg width="14" height="14" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24"><path d="M19 7l-.867 12.142A2 2 0 0116.138 21H7.862a2 2 0 01-1.995-1.858L5 7m5 4v6m4-6v6m1-10V4a1 1 0 00-1-1h-4a1 1 0 00-1 1v3M4 7h16"/></svg>
            </button>
          </div>
        </div>
      `).join('');
    }
  } catch (err) {
    gallery.innerHTML = '<p style="color: var(--danger); padding: 20px;">Gagal memuat dataset.</p>';
  }
}

async function deleteDatasetImage(category, filename) {
  if (!confirm(`Yakin ingin menghapus ${filename} dari dataset ${category}?`)) return;

  try {
    const res = await fetch(`/api/dataset/delete?category=${category}&filename=${encodeURIComponent(filename)}`, {
      method: 'DELETE'
    });
    const data = await res.json();
    if (data.status === 'success') {
      showToast('Gambar berhasil dihapus', 'success');
      loadDatasetCategory(category);
      loadDashboardData();
    } else {
      showToast(data.message, 'danger');
    }
  } catch (err) {
    showToast('Gagal menghapus gambar', 'danger');
  }
}

// ======================== PLOT GRAFIK & SAMPEL TERBAIK ========================
function initPlotFeature() {
  const btnPlot = document.getElementById('btn-plot-samples');
  if (btnPlot) {
    btnPlot.addEventListener('click', runPlotAnalysis);
  }
}

function openPlotAndRun() {
  navigateTo('plot');
  runPlotAnalysis();
}

async function runPlotAnalysis() {
  const btnPlot = document.getElementById('btn-plot-samples');
  const spinner = document.getElementById('plot-spinner');
  const emptyState = document.getElementById('plot-empty-state');
  const resultsWrap = document.getElementById('plot-results');

  if (btnPlot) btnPlot.disabled = true;
  if (spinner) spinner.style.display = 'inline-block';

  try {
    const res = await fetch('/api/dataset/plot-samples');
    const data = await res.json();

    if (data.status === 'success') {
      renderPlotResults(data);
      if (emptyState) emptyState.style.display = 'none';
      if (resultsWrap) resultsWrap.style.display = 'block';
      showToast('Plot grafik & 3 sampel terbaik per label berhasil dimuat!', 'success');
    } else {
      showToast(data.message || 'Gagal memuat grafik plot', 'danger');
    }
  } catch (err) {
    console.error('Error loading plot samples:', err);
    showToast('Terjadi kesalahan saat memproses grafik plot', 'danger');
  } finally {
    if (spinner) spinner.style.display = 'none';
    if (btnPlot) btnPlot.disabled = false;
  }
}

function renderPlotResults(data) {
  const scatterImg = document.getElementById('img-plot-scatter');
  const profileImg = document.getElementById('img-plot-profile');
  const totalBadge = document.getElementById('plot-total-badge');
  const container = document.getElementById('plot-samples-container');

  if (scatterImg && data.scatter_plot_img) {
    scatterImg.src = 'data:image/png;base64,' + data.scatter_plot_img;
  }
  if (profileImg && data.profile_plot_img) {
    profileImg.src = 'data:image/png;base64,' + data.profile_plot_img;
  }
  if (totalBadge && data.total_analyzed !== undefined) {
    totalBadge.textContent = `${data.total_analyzed} Citra Dianalisis`;
  }

  if (!container) return;

  const labelConfig = [
    {
      key: 'mentah',
      title: 'Label: Mentah',
      subtitle: '3 citra apel mentah dengan warna hijau paling mencolok & kulit paling mulus',
      badgeClass: 'badge-mentah'
    },
    {
      key: 'setengah_matang',
      title: 'Label: Setengah Matang',
      subtitle: '3 citra apel transisi dengan warna kuning-merah paling mencolok & kulit paling mulus',
      badgeClass: 'badge-setengah'
    },
    {
      key: 'matang',
      title: 'Label: Matang',
      subtitle: '3 citra apel matang dengan warna merah paling mencolok & kulit paling mulus',
      badgeClass: 'badge-matang'
    }
  ];

  const samplesByLabel = data.samples || {};
  const classTotals = data.class_totals || {};

  container.innerHTML = labelConfig.map(cfg => {
    const items = samplesByLabel[cfg.key] || [];
    const totalCount = classTotals[cfg.key] || items.length;

    const cardsHtml = items.length
      ? items.map(item => {
          const f = item.features || {};
          const imgUrl = `/api/dataset/image/${cfg.key}/${encodeURIComponent(item.filename)}`;
          return `
            <div class="plot-sample-card">
              <div class="plot-sample-img-wrap">
                <img src="${imgUrl}" alt="${item.filename}" loading="lazy" onerror="this.src='/static/icons/placeholder.png'">
                <span class="plot-code-badge ${cfg.badgeClass}">${item.plot_code}</span>
                <span class="plot-rank-badge">#${item.rank} Terbaik</span>
              </div>
              <div class="plot-sample-body">
                <div class="plot-sample-title">
                  <span class="plot-sample-filename" title="${item.filename}">${item.filename}</span>
                  <span class="plot-sample-total">Skor ${item.total_score}</span>
                </div>
                <div class="plot-metrics-row">
                  <div class="plot-metric-chip">
                    <span>Warna Mencolok</span>
                    <strong>${item.vivid_score}%</strong>
                  </div>
                  <div class="plot-metric-chip">
                    <span>Kehalusan (Mulus)</span>
                    <strong>${item.smooth_score}%</strong>
                  </div>
                </div>
                <div class="plot-color-meta">
                  <div><strong>Dominasi Warna:</strong> Merah ${((f.red_percentage || 0) * 100).toFixed(0)}% · Kuning ${((f.yellow_percentage || 0) * 100).toFixed(0)}% · Hijau ${((f.green_percentage || 0) * 100).toFixed(0)}%</div>
                  <div><strong>RGB:</strong> (${(f.mean_r || 0).toFixed(2)}, ${(f.mean_g || 0).toFixed(2)}, ${(f.mean_b || 0).toFixed(2)}) · <strong>Sat:</strong> ${((f.mean_s || 0) * 100).toFixed(0)}%</div>
                </div>
              </div>
            </div>
          `;
        }).join('')
      : '<p style="color: var(--ink-muted); font-size: 0.85rem;">Belum ada sampel gambar pada label ini.</p>';

    return `
      <div class="card plot-label-card">
        <div class="card-header" style="flex-wrap: wrap;">
          <div>
            <h4 class="card-title">${cfg.title}</h4>
            <p class="card-subtitle">${cfg.subtitle}</p>
          </div>
          <span class="prediction-badge ${cfg.badgeClass}" style="font-size: 0.78rem; padding: 5px 14px; margin: 0;">
            ${items.length} Sampel Pilihan (dari ${totalCount})
          </span>
        </div>
        <div class="plot-samples-grid">
          ${cardsHtml}
        </div>
      </div>
    `;
  }).join('');
}

// ======================== MODEL EVALUATION ========================
async function loadEvaluationData() {
  try {
    const res = await fetch('/api/evaluation');
    const data = await res.json();

    if (data.status === 'success' && data.evaluation) {
      const ev = data.evaluation;
      const best = ev.best_evaluation;

      document.getElementById('eval-k-best').textContent = `K = ${ev.best_k}`;
      document.getElementById('eval-acc').textContent = `${(best.accuracy * 100).toFixed(1)}%`;
      document.getElementById('eval-prec').textContent = `${(best.precision_weighted * 100).toFixed(1)}%`;
      document.getElementById('eval-rec').textContent = `${(best.recall_weighted * 100).toFixed(1)}%`;
      document.getElementById('eval-f1').textContent = `${(best.f1_weighted * 100).toFixed(1)}%`;

      if (data.confusion_matrix_img) {
        document.getElementById('img-confusion-matrix').src = 'data:image/png;base64,' + data.confusion_matrix_img;
      }
      if (data.k_comparison_img) {
        document.getElementById('img-k-comparison').src = 'data:image/png;base64,' + data.k_comparison_img;
      }

      const reportTbody = document.getElementById('tbody-classification-report');
      const rep = best.classification_report;
      const rows = [];

      for (const [key, val] of Object.entries(rep)) {
        if (typeof val === 'object' && val.precision !== undefined) {
          rows.push(`
            <tr>
              <td style="font-weight: 700;">${key}</td>
              <td>${(val.precision * 100).toFixed(1)}%</td>
              <td>${(val.recall * 100).toFixed(1)}%</td>
              <td>${(val['f1-score'] * 100).toFixed(1)}%</td>
              <td>${val.support}</td>
            </tr>
          `);
        }
      }
      reportTbody.innerHTML = rows.join('');
    } else {
      showToast('Belum ada data evaluasi. Silakan latih model terlebih dahulu.', 'warning');
    }
  } catch (err) {
    console.error('Error loading evaluation:', err);
  }
}

// ======================== HISTORY ========================
function initHistory() {
  const btnClear = document.getElementById('btn-clear-history');
  if (btnClear) {
    btnClear.addEventListener('click', async () => {
      if (!confirm('Hapus seluruh riwayat klasifikasi?')) return;
      try {
        const res = await fetch('/api/history/clear', { method: 'DELETE' });
        const data = await res.json();
        if (data.status === 'success') {
          showToast('Riwayat klasifikasi berhasil dibersihkan', 'success');
          loadHistoryData();
        }
      } catch (err) {
        showToast('Gagal membersihkan riwayat', 'danger');
      }
    });
  }
}

async function loadHistoryData() {
  const tbody = document.getElementById('tbody-history');
  tbody.innerHTML = '<tr><td colspan="6" style="text-align:center; padding: 20px; color: var(--ink-muted);">Memuat riwayat...</td></tr>';

  try {
    const res = await fetch('/api/history');
    const data = await res.json();

    if (data.status === 'success') {
      const list = data.history;
      if (!list.length) {
        tbody.innerHTML = '<tr><td colspan="6" style="text-align:center; padding: 24px; color: var(--ink-muted);">Belum ada riwayat klasifikasi tersimpan.</td></tr>';
        return;
      }

      tbody.innerHTML = list.map(item => `
        <tr>
          <td>
            ${item.thumbnail_base64
              ? `<img src="data:image/jpeg;base64,${item.thumbnail_base64}" class="table-thumb" alt="${item.filename}">`
              : `<div class="table-thumb" style="background:var(--surface-soft);display:flex;align-items:center;justify-content:center;font-size:10px;">IMG</div>`}
          </td>
          <td>
            <div style="font-weight:700;color:var(--ink);">${item.filename}</div>
            <div style="font-size:0.75rem;color:var(--ink-muted);">${item.timestamp}</div>
          </td>
          <td>
            <span class="prediction-badge ${
              item.prediction === 'mentah' ? 'badge-mentah' :
              item.prediction === 'setengah_matang' ? 'badge-setengah' : 'badge-matang'
            }" style="font-size:0.78rem;padding:4px 12px;margin:0;">
              ${item.prediction.replace('_', ' ').toUpperCase()}
            </span>
          </td>
          <td><strong>${(item.confidence * 100).toFixed(1)}%</strong></td>
          <td>
            <div style="font-size:0.74rem;font-family:monospace;color:var(--ink-muted);line-height:1.45;">
              R:${item.mean_r.toFixed(3)} | G:${item.mean_g.toFixed(3)} | B:${item.mean_b.toFixed(3)}<br>
              H:${item.mean_h.toFixed(3)} | S:${item.mean_s.toFixed(3)} | V:${item.mean_v.toFixed(3)}<br>
              Std(${(item.std_h ?? 0).toFixed(2)}, ${(item.std_s ?? 0).toFixed(2)}, ${(item.std_v ?? 0).toFixed(2)}) |
              M:${((item.red_percentage ?? 0) * 100).toFixed(0)}% H:${((item.green_percentage ?? 0) * 100).toFixed(0)}% K:${((item.yellow_percentage ?? 0) * 100).toFixed(0)}%
            </div>
          </td>
          <td>
            <button class="btn btn-outline btn-sm" onclick="deleteHistoryItem(${item.id})" title="Hapus baris ini">
              <svg width="14" height="14" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24"><path d="M19 7l-.867 12.142A2 2 0 0116.138 21H7.862a2 2 0 01-1.995-1.858L5 7m5 4v6m4-6v6m1-10V4a1 1 0 00-1-1h-4a1 1 0 00-1 1v3M4 7h16"/></svg>
            </button>
          </td>
        </tr>
      `).join('');
    }
  } catch (err) {
    tbody.innerHTML = '<tr><td colspan="6" style="text-align:center; padding: 20px; color: var(--danger);">Gagal memuat riwayat.</td></tr>';
  }
}

async function deleteHistoryItem(id) {
  try {
    const res = await fetch(`/api/history/${id}`, { method: 'DELETE' });
    const data = await res.json();
    if (data.status === 'success') {
      showToast('Baris riwayat berhasil dihapus', 'success');
      loadHistoryData();
    }
  } catch (err) {
    showToast('Gagal menghapus riwayat', 'danger');
  }
}

// ======================== TOAST NOTIFICATION ========================
function showToast(message, type = 'info') {
  let container = document.querySelector('.toast-container');
  if (!container) {
    container = document.createElement('div');
    container.className = 'toast-container';
    document.body.appendChild(container);
  }

  const toast = document.createElement('div');
  toast.className = `toast ${type}`;
  toast.textContent = message;

  container.appendChild(toast);
  setTimeout(() => {
    toast.style.opacity = '0';
    setTimeout(() => toast.remove(), 300);
  }, 3500);
}
