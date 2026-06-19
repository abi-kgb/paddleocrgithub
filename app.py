# -*- coding: utf-8 -*-
"""
PaddleOCR Web App
- Always runs OCR on original image first
- Detects yellow/red dominant color (gold, stamps, warning labels, etc.)
- If yellow/red: applies preprocessing and runs OCR again
- Shows both results side by side
"""
import os
import sys
import base64
import io
import concurrent.futures

# Disable oneDNN to avoid NotImplementedError on Windows
os.environ['PADDLE_PDX_ENABLE_MKLDNN_BYDEFAULT'] = '0'

import cv2
import numpy as np
from flask import Flask, request, jsonify, render_template_string
from PIL import Image

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16 MB max upload

# ── Load OCR once at startup ──────────────────────────────────────────────────
print("Loading PaddleOCR models (please wait)...")
from paddleocr import PaddleOCR
ocr = PaddleOCR(
    use_doc_orientation_classify=False,
    use_doc_unwarping=False,
    use_textline_orientation=False,   # skip 3rd model — big speed boost
    lang='en',
    text_det_thresh=0.2,
    text_det_box_thresh=0.3,
    text_det_unclip_ratio=2.0,
)
print("OCR ready! Visit http://127.0.0.1:5000")


# ── Color Detection ───────────────────────────────────────────────────────────
def detect_dominant_color(img_path, threshold=0.08):
    """
    Returns (is_yellow_or_red, reason) by checking HSV pixel ratios.
    threshold: fraction of image pixels that must be yellow/red (default 8%).
    """
    img = cv2.imread(img_path)
    if img is None:
        pil = Image.open(img_path).convert('RGB')
        img = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    total = hsv.shape[0] * hsv.shape[1]

    # Yellow range in HSV
    yellow_mask = cv2.inRange(hsv,
                              np.array([15,  80,  80]),
                              np.array([40, 255, 255]))
    yellow_ratio = np.count_nonzero(yellow_mask) / total

    # Red range (wraps around 0/180 in HSV)
    red_mask1 = cv2.inRange(hsv, np.array([0,  80,  80]), np.array([10, 255, 255]))
    red_mask2 = cv2.inRange(hsv, np.array([165, 80, 80]), np.array([180, 255, 255]))
    red_ratio  = (np.count_nonzero(red_mask1) + np.count_nonzero(red_mask2)) / total

    reasons = []
    if yellow_ratio >= threshold:
        reasons.append(f"yellow ({yellow_ratio*100:.1f}%)")
    if red_ratio >= threshold:
        reasons.append(f"red ({red_ratio*100:.1f}%)")

    return bool(reasons), ", ".join(reasons) if reasons else None


# ── Preprocessing ─────────────────────────────────────────────────────────────
def preprocess_image(img_path):
    """
    Fast preprocessing: 2x upscale + CLAHE + unsharp mask.
    Bilateral filter removed (too slow); box filter used instead.
    """
    img_cv = cv2.imread(img_path)
    if img_cv is None:
        pil = Image.open(img_path).convert('RGB')
        img_cv = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)

    h, w = img_cv.shape[:2]

    # 1. Upscale 2x (was 4x — much faster, still enough for small text)
    scale = max(2, 400 / min(h, w))
    img_cv = cv2.resize(img_cv, (int(w * scale), int(h * scale)),
                        interpolation=cv2.INTER_CUBIC)

    # 2. Grayscale
    gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)

    # 3. Fast box filter for denoise (replaces slow bilateral)
    gray = cv2.boxFilter(gray, -1, (3, 3))

    # 4. CLAHE — adaptive contrast
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)

    # 5. Unsharp mask — sharpens engraved edges
    blurred = cv2.GaussianBlur(gray, (0, 0), 2)
    gray = cv2.addWeighted(gray, 1.8, blurred, -0.8, 0)

    # 6. Back to BGR
    result = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    pre_path = img_path + '_pre.png'
    cv2.imwrite(pre_path, result)
    return pre_path


# ── OCR Helper ────────────────────────────────────────────────────────────────
def run_ocr_on(img_path):
    """Run OCR and return list of {text, score} dicts with native Python types."""
    result = ocr.predict(img_path)
    lines = []
    if result:
        for res in result:
            try:
                texts  = res.get('rec_texts', []) or []
                scores = res.get('rec_scores', [])
                if hasattr(scores, 'tolist'):
                    scores = scores.tolist()
                elif not isinstance(scores, (list, tuple)):
                    scores = list(scores) if scores is not None else []
                for text, score in zip(texts, scores):
                    lines.append({'text': str(text), 'score': float(score)})
            except Exception as e:
                print(f"[WARN] Skipping result item: {e}")
    full_text = '\n'.join(item['text'] for item in lines)
    avg_score = round(sum(i['score'] for i in lines) / len(lines) * 100, 1) if lines else 0.0
    return lines, full_text, avg_score


def img_to_base64(img_path):
    """Convert image file to base64 string for embedding in JSON."""
    with open(img_path, 'rb') as f:
        return base64.b64encode(f.read()).decode('utf-8')


# ── HTML Template ─────────────────────────────────────────────────────────────
HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1.0"/>
  <title>PaddleOCR - Smart Text Extractor</title>
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap" rel="stylesheet"/>
  <style>
    *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
    :root {
      --bg:       #0d0f1a;
      --surface:  #13162b;
      --card:     #1a1e36;
      --border:   #2a2f52;
      --accent:   #6c63ff;
      --accent2:  #a78bfa;
      --green:    #34d399;
      --yellow:   #fbbf24;
      --red:      #f87171;
      --text:     #e2e8f0;
      --muted:    #7c84b0;
      --radius:   16px;
    }
    body {
      font-family: 'Inter', sans-serif;
      background: var(--bg);
      color: var(--text);
      min-height: 100vh;
      display: flex; flex-direction: column; align-items: center;
    }
    header {
      width: 100%; padding: 24px 40px;
      display: flex; align-items: center; gap: 14px;
      background: linear-gradient(135deg, #1a1e36, #0d0f1a);
      border-bottom: 1px solid var(--border);
    }
    .logo {
      width: 42px; height: 42px; border-radius: 12px; font-size: 22px;
      background: linear-gradient(135deg, var(--accent), var(--accent2));
      display: flex; align-items: center; justify-content: center;
    }
    header h1 { font-size: 1.4rem; font-weight: 700; }
    header span { color: var(--muted); font-size: 0.85rem; margin-left: 4px; }

    main { width: 100%; max-width: 1100px; padding: 40px 24px; display: flex; flex-direction: column; gap: 28px; }

    .hero { text-align: center; }
    .hero h2 {
      font-size: 1.9rem; font-weight: 700;
      background: linear-gradient(90deg, var(--accent), var(--accent2));
      -webkit-background-clip: text; -webkit-text-fill-color: transparent;
      margin-bottom: 8px;
    }
    .hero p { color: var(--muted); }

    #drop-zone {
      border: 2px dashed var(--border); border-radius: var(--radius);
      background: var(--surface); padding: 56px 24px;
      text-align: center; cursor: pointer; transition: all 0.25s; position: relative;
    }
    #drop-zone:hover, #drop-zone.drag-over {
      border-color: var(--accent); background: #1a1e3688;
      box-shadow: 0 0 40px #6c63ff22;
    }
    #drop-zone .icon { font-size: 2.8rem; margin-bottom: 14px; }
    #drop-zone p { color: var(--muted); margin-bottom: 14px; }
    #drop-zone input[type=file] { position: absolute; inset: 0; opacity: 0; cursor: pointer; }
    .btn {
      padding: 10px 28px; border-radius: 50px;
      background: linear-gradient(135deg, var(--accent), var(--accent2));
      color: #fff; font-weight: 600; font-size: 0.9rem; border: none; cursor: pointer;
      transition: transform 0.15s, box-shadow 0.15s;
    }
    .btn:hover { transform: translateY(-2px); box-shadow: 0 6px 24px #6c63ff55; }

    /* Color badge */
    .color-badge {
      display: inline-flex; align-items: center; gap: 8px;
      padding: 8px 18px; border-radius: 50px; font-size: 0.85rem; font-weight: 600;
      margin-bottom: 8px;
    }
    .color-badge.yellow { background: #fbbf2418; border: 1px solid #fbbf2444; color: var(--yellow); }
    .color-badge.red    { background: #f8717118; border: 1px solid #f8717144; color: var(--red); }
    .color-badge.none   { background: #34d39918; border: 1px solid #34d39944; color: var(--green); }

    /* Results layout */
    .results-wrap { display: flex; flex-direction: column; gap: 20px; }
    .results-row { display: grid; grid-template-columns: 1fr 1fr; gap: 20px; }
    @media(max-width: 700px) { .results-row { grid-template-columns: 1fr; } }

    .panel {
      background: var(--card); border: 1px solid var(--border);
      border-radius: var(--radius); overflow: hidden;
    }
    .panel.enhanced { border-color: var(--accent); box-shadow: 0 0 20px #6c63ff22; }

    .panel-header {
      padding: 13px 18px; border-bottom: 1px solid var(--border);
      font-size: 0.78rem; font-weight: 600; color: var(--muted);
      text-transform: uppercase; letter-spacing: 0.05em;
      display: flex; align-items: center; justify-content: space-between;
    }
    .panel.enhanced .panel-header { color: var(--accent2); }
    .panel-body { padding: 18px; }

    .preview-img { width: 100%; border-radius: 10px; object-fit: contain; max-height: 260px; }

    .lines-list { list-style: none; display: flex; flex-direction: column; gap: 8px; max-height: 280px; overflow-y: auto; }
    .lines-list li {
      background: #0d0f1a; border-radius: 10px; padding: 9px 13px;
      display: flex; justify-content: space-between; align-items: center; gap: 10px;
    }
    .line-text { flex: 1; font-size: 0.88rem; }
    .badge {
      font-size: 0.72rem; font-weight: 600; padding: 3px 10px;
      border-radius: 50px; white-space: nowrap;
    }
    .badge.high { background: #34d39922; color: var(--green); }
    .badge.mid  { background: #fbbf2422; color: var(--yellow); }
    .badge.low  { background: #f8717122; color: var(--red); }

    .text-output {
      background: #0d0f1a; border-radius: 10px; padding: 14px;
      font-size: 0.92rem; line-height: 1.8; white-space: pre-wrap;
      word-break: break-word; min-height: 80px; max-height: 200px; overflow-y: auto;
    }
    .copy-btn {
      margin-top: 10px; padding: 7px 18px; border-radius: 50px;
      background: transparent; border: 1px solid var(--border);
      color: var(--muted); font-size: 0.82rem; cursor: pointer; transition: all 0.2s;
    }
    .copy-btn:hover { border-color: var(--accent); color: var(--accent); }

    /* Spinner */
    .spinner-wrap { display: none; flex-direction: column; align-items: center; gap: 14px; padding: 48px; }
    .spinner {
      width: 48px; height: 48px; border: 4px solid var(--border);
      border-top-color: var(--accent); border-radius: 50%;
      animation: spin 0.8s linear infinite;
    }
    @keyframes spin { to { transform: rotate(360deg); } }

    /* Divider label */
    .divider {
      display: flex; align-items: center; gap: 14px; color: var(--muted); font-size: 0.82rem;
    }
    .divider::before, .divider::after { content: ''; flex: 1; height: 1px; background: var(--border); }

    ::-webkit-scrollbar { width: 5px; }
    ::-webkit-scrollbar-thumb { background: var(--border); border-radius: 99px; }

    /* Comparison chart styles */
    .comparison-container {
      display: flex;
      flex-direction: column;
      gap: 15px;
      margin-bottom: 20px;
      background: #0d0f1a;
      padding: 20px;
      border-radius: 12px;
      border: 1px solid var(--border);
    }
    .comparison-title {
      font-size: 0.85rem;
      font-weight: 600;
      color: var(--muted);
      text-transform: uppercase;
      letter-spacing: 0.05em;
    }
    .bar-row {
      display: flex;
      flex-direction: column;
      gap: 6px;
    }
    .bar-label-wrap {
      display: flex;
      justify-content: space-between;
      align-items: center;
      font-size: 0.85rem;
    }
    .bar-label {
      font-weight: 500;
      display: flex;
      align-items: center;
      gap: 6px;
    }
    .bar-value {
      font-weight: 700;
    }
    .bar-track {
      height: 12px;
      background: #1a1e36;
      border-radius: 6px;
      overflow: hidden;
      border: 1px solid var(--border);
    }
    .bar-fill {
      height: 100%;
      width: 0%;
      border-radius: 6px;
      transition: width 1s ease-out;
    }
    .bar-fill.winner {
      background: linear-gradient(90deg, var(--accent), var(--green));
      box-shadow: 0 0 10px rgba(52, 211, 153, 0.4);
    }
    .bar-fill.loser {
      background: linear-gradient(90deg, #3b4260, #555e88);
    }

    /* Winner badge */
    .winner-badge {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      padding: 8px 18px;
      border-radius: 50px;
      font-size: 0.9rem;
      font-weight: 700;
      margin-bottom: 16px;
    }
    .winner-badge.enh {
      background: rgba(167, 139, 250, 0.15);
      border: 1px solid rgba(167, 139, 250, 0.4);
      color: var(--accent2);
      box-shadow: 0 0 15px rgba(167, 139, 250, 0.25);
    }
    .winner-badge.orig {
      background: rgba(108, 99, 255, 0.15);
      border: 1px solid rgba(108, 99, 255, 0.4);
      color: #9f99ff;
    }
  </style>
</head>
<body>

<header>
  <div class="logo">🔍</div>
  <div><h1>PaddleOCR <span>Smart Extractor</span></h1></div>
</header>

<main>
  <div class="hero">
    <h2>Smart Text Extraction</h2>
    <p>OCR runs on original first. If yellow/red colors are detected, preprocessing kicks in automatically.</p>
  </div>

  <!-- Drop Zone -->
  <div id="drop-zone">
    <input type="file" id="file-input" accept="image/*"/>
    <div class="icon">🖼️</div>
    <p>Drag & drop your image here</p>
    <button class="btn" onclick="document.getElementById('file-input').click(); event.stopPropagation()">
      Browse Image
    </button>
  </div>

  <!-- Spinner -->
  <div class="spinner-wrap" id="spinner">
    <div class="spinner"></div>
    <p style="color:var(--muted)">Running OCR, please wait…</p>
  </div>

  <!-- Results -->
  <div class="results-wrap" id="results" style="display:none">

    <!-- Color detection notice -->
    <div id="color-notice" style="text-align:center"></div>

    <!-- Row: Original image | Enhanced image -->
    <div class="results-row" id="img-row">
      <div class="panel">
        <div class="panel-header">🖼 Original Image</div>
        <div class="panel-body" style="display:flex;align-items:center;justify-content:center;">
          <img id="orig-img" class="preview-img" alt="Original"/>
        </div>
      </div>
      <div class="panel enhanced" id="pre-img-panel" style="display:none">
        <div class="panel-header">⚡ Preprocessed Image</div>
        <div class="panel-body" style="display:flex;align-items:center;justify-content:center;">
          <img id="pre-img" class="preview-img" alt="Preprocessed"/>
        </div>
      </div>
    </div>

    <!-- Divider -->
    <div class="divider">OCR Results</div>

    <!-- Row: Original OCR | Enhanced OCR -->
    <div class="results-row">
      <div class="panel">
        <div class="panel-header">📋 Original OCR — Line by Line</div>
        <div class="panel-body">
          <ul class="lines-list" id="orig-lines"></ul>
        </div>
      </div>
      <div class="panel enhanced" id="pre-lines-panel" style="display:none">
        <div class="panel-header">✨ Enhanced OCR — Line by Line</div>
        <div class="panel-body">
          <ul class="lines-list" id="pre-lines"></ul>
        </div>
      </div>
    </div>

    <!-- Full text: Original -->
    <div class="panel">
      <div class="panel-header">📝 Original — Full Text</div>
      <div class="panel-body">
        <div class="text-output" id="orig-full"></div>
        <button class="copy-btn" onclick="copyText('orig-full', this)">📋 Copy</button>
      </div>
    </div>

    <!-- Full text: Enhanced (only if preprocessing happened) -->
    <div class="panel enhanced" id="pre-full-panel" style="display:none">
      <div class="panel-header">✨ Enhanced — Full Text</div>
      <div class="panel-body">
        <div class="text-output" id="pre-full"></div>
        <button class="copy-btn" onclick="copyText('pre-full', this)">📋 Copy</button>
      </div>
    </div>

    <!-- Final Result Panel -->
    <div class="panel" id="final-section" style="display:none; border-color: var(--accent2); box-shadow: 0 0 25px rgba(167, 139, 250, 0.15);">
      <div class="panel-header" style="color: var(--accent2);">🏆 Final OCR Result</div>
      <div class="panel-body">
        
        <!-- Comparison block -->
        <div id="comparison-block" class="comparison-container">
          <div class="comparison-title">Confidence Score Comparison</div>
          
          <!-- Original Bar -->
          <div class="bar-row">
            <div class="bar-label-wrap">
              <span class="bar-label">🖼️ Original OCR</span>
              <span class="bar-value" id="bar-orig-val">0.0%</span>
            </div>
            <div class="bar-track">
              <div class="bar-fill" id="bar-orig-fill"></div>
            </div>
          </div>
          
          <!-- Enhanced Bar -->
          <div class="bar-row">
            <div class="bar-label-wrap">
              <span class="bar-label">⚡ Preprocessed OCR</span>
              <span class="bar-value" id="bar-enh-val">0.0%</span>
            </div>
            <div class="bar-track">
              <div class="bar-fill" id="bar-enh-fill"></div>
            </div>
          </div>
        </div>

        <!-- Winner Badge -->
        <div id="winner-badge"></div>

        <!-- Output Text -->
        <div class="text-output" id="final-output" style="font-size: 1rem; border: 1px solid var(--border); background: #080a12; max-height: 350px;"></div>
        <button class="copy-btn" onclick="copyText('final-output', this)">📋 Copy Final Text</button>
      </div>
    </div>

  </div>
</main>

<script>
  const dropZone  = document.getElementById('drop-zone');
  const fileInput = document.getElementById('file-input');
  const spinner   = document.getElementById('spinner');
  const results   = document.getElementById('results');

  dropZone.addEventListener('dragover', e => { e.preventDefault(); dropZone.classList.add('drag-over'); });
  dropZone.addEventListener('dragleave', () => dropZone.classList.remove('drag-over'));
  dropZone.addEventListener('drop', e => {
    e.preventDefault(); dropZone.classList.remove('drag-over');
    if (e.dataTransfer.files[0]) processFile(e.dataTransfer.files[0]);
  });
  fileInput.addEventListener('change', () => { if (fileInput.files[0]) processFile(fileInput.files[0]); });

  function processFile(file) {
    // Preview original
    const reader = new FileReader();
    reader.onload = e => { document.getElementById('orig-img').src = e.target.result; };
    reader.readAsDataURL(file);

    dropZone.style.display = 'none';
    spinner.style.display  = 'flex';
    results.style.display  = 'none';

    const fd = new FormData();
    fd.append('image', file);

    fetch('/ocr', { method: 'POST', body: fd })
      .then(r => r.json())
      .then(data => {
        spinner.style.display = 'none';
        results.style.display = 'flex';
        dropZone.style.display = 'block';

        if (data.error) {
          document.getElementById('orig-full').textContent = 'Error: ' + data.error;
          return;
        }

        // Color notice
        const notice = document.getElementById('color-notice');
        if (data.preprocessed) {
          const colorType = data.color_reason.includes('yellow') ? 'yellow' : 'red';
          notice.innerHTML = `<span class="color-badge ${colorType}">
            ${colorType === 'yellow' ? '🟡' : '🔴'} ${colorType.charAt(0).toUpperCase()+colorType.slice(1)} dominant (${data.color_reason}) — preprocessing applied
          </span>`;
        } else {
          notice.innerHTML = `<span class="color-badge none">✅ No yellow/red detected — using original OCR only</span>`;
        }

        // Fill original results
        fillLines('orig-lines', data.original_lines);
        document.getElementById('orig-full').textContent = data.original_full_text || '(no text detected)';

        // Fill enhanced results (if applicable)
        const panels = ['pre-img-panel','pre-lines-panel','pre-full-panel'];
        if (data.preprocessed) {
          panels.forEach(id => document.getElementById(id).style.display = '');
          document.getElementById('pre-img').src = 'data:image/png;base64,' + data.preprocessed_img;
          fillLines('pre-lines', data.enhanced_lines);
          document.getElementById('pre-full').textContent = data.enhanced_full_text || '(no text detected)';
        } else {
          panels.forEach(id => document.getElementById(id).style.display = 'none');
        }

        // ── Final Result ──
        const origScore = data.original_avg_score || 0;
        const enhScore  = data.enhanced_avg_score  || 0;
        const winner    = data.final_winner;

        // Comparison bars (only meaningful when preprocessing happened)
        if (data.preprocessed) {
          document.getElementById('final-section').style.display = '';
          document.getElementById('comparison-block').style.display = '';
          document.getElementById('bar-orig-val').textContent  = origScore.toFixed(1) + '%';
          document.getElementById('bar-enh-val').textContent   = enhScore.toFixed(1) + '%';
          document.getElementById('bar-orig-fill').style.width = origScore + '%';
          document.getElementById('bar-enh-fill').style.width  = enhScore  + '%';
          document.getElementById('bar-orig-fill').className   = 'bar-fill ' + (winner === 'original' ? 'winner' : 'loser');
          document.getElementById('bar-enh-fill').className    = 'bar-fill ' + (winner === 'enhanced' ? 'winner' : 'loser');
          document.getElementById('winner-badge').textContent  =
            winner === 'enhanced' ? '✨ Enhanced OCR wins!' : '🖼 Original OCR wins!';
          document.getElementById('winner-badge').className    =
            'winner-badge ' + (winner === 'enhanced' ? 'enh' : 'orig');
        } else {
          document.getElementById('final-section').style.display = '';
          document.getElementById('comparison-block').style.display = 'none';
          document.getElementById('winner-badge').textContent = '🖼 Original OCR result';
          document.getElementById('winner-badge').className   = 'winner-badge orig';
        }
        document.getElementById('final-output').textContent = data.final_text || '(no text detected)';
      })
      .catch(err => {
        spinner.style.display = 'none';
        dropZone.style.display = 'block';
        alert('Error: ' + err.message);
      });
  }

  function fillLines(listId, lines) {
    const ul = document.getElementById(listId);
    ul.innerHTML = '';
    if (!lines || lines.length === 0) {
      ul.innerHTML = '<li style="color:var(--muted);justify-content:center;">(no text detected)</li>';
      return;
    }
    lines.forEach(item => {
      const pct = (item.score * 100).toFixed(1);
      const cls = item.score > 0.85 ? 'high' : item.score > 0.6 ? 'mid' : 'low';
      const li = document.createElement('li');
      li.innerHTML = `<span class="line-text">${escHtml(item.text)}</span><span class="badge ${cls}">${pct}%</span>`;
      ul.appendChild(li);
    });
  }

  function escHtml(s) {
    return s.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
  }

  function copyText(id, btn) {
    const text = document.getElementById(id).textContent;
    navigator.clipboard.writeText(text).then(() => {
      btn.textContent = 'Copied!';
      setTimeout(() => btn.textContent = '📋 Copy', 2000);
    });
  }
</script>
</body>
</html>"""


@app.route('/')
def index():
    return render_template_string(HTML)


@app.route('/ocr', methods=['POST'])
def run_ocr():
    if 'image' not in request.files:
        return jsonify({'error': 'No image uploaded'}), 400
    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': 'Empty filename'}), 400

    # Save uploaded file
    upload_dir = os.path.join(os.path.dirname(__file__), 'uploads')
    os.makedirs(upload_dir, exist_ok=True)
    img_path = os.path.join(upload_dir, file.filename)
    file.save(img_path)

    try:
        # Step 1 & 2 in parallel: color detection + OCR on original
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            orig_future  = ex.submit(run_ocr_on, img_path)
            color_future = ex.submit(detect_dominant_color, img_path)
            orig_lines, orig_full, orig_avg   = orig_future.result()
            is_color, color_reason            = color_future.result()

        response = {
            'original_lines':     orig_lines,
            'original_full_text': orig_full,
            'original_avg_score': orig_avg,
            'preprocessed':       False,
            'color_reason':       color_reason,
            # Default final = original (no preprocessing)
            'final_winner':       'original',
            'final_text':         orig_full,
            'final_avg_score':    orig_avg,
        }

        if is_color:
            # Step 3: preprocess then OCR
            pre_path = preprocess_image(img_path)
            enh_lines, enh_full, enh_avg = run_ocr_on(pre_path)
            pre_b64 = img_to_base64(pre_path)
            try: os.remove(pre_path)
            except: pass

            # Pick winner by avg confidence
            winner = 'enhanced' if enh_avg >= orig_avg else 'original'
            response.update({
                'preprocessed':        True,
                'enhanced_lines':      enh_lines,
                'enhanced_full_text':  enh_full,
                'enhanced_avg_score':  enh_avg,
                'preprocessed_img':    pre_b64,
                'final_winner':        winner,
                'final_text':          enh_full if winner == 'enhanced' else orig_full,
                'final_avg_score':     enh_avg  if winner == 'enhanced' else orig_avg,
            })

        return jsonify(response)

    except Exception as e:
        import traceback
        print(traceback.format_exc())
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    app.run(debug=False, host='127.0.0.1', port=5001)
