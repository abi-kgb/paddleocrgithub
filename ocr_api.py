# -*- coding: utf-8 -*-
"""
PaddleOCR Dedicated API Server
Provides a high-performance, local JSON API endpoint for smart text extraction.
Runs 100% locally on port 5002.
"""
import os
import sys
import base64
import concurrent.futures
from flask import Flask, request, jsonify
import cv2
import numpy as np
from PIL import Image

# Disable oneDNN to avoid NotImplementedError on Windows
os.environ['PADDLE_PDX_ENABLE_MKLDNN_BYDEFAULT'] = '0'

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16 MB max upload

# ── Load OCR once at startup ──────────────────────────────────────────────────
print("Loading PaddleOCR models for API (please wait)...")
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
print("OCR API server ready! Server listening on http://127.0.0.1:5002")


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
    """
    img_cv = cv2.imread(img_path)
    if img_cv is None:
        pil = Image.open(img_path).convert('RGB')
        img_cv = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)

    h, w = img_cv.shape[:2]

    # 1. Upscale 2x
    scale = max(2, 400 / min(h, w))
    img_cv = cv2.resize(img_cv, (int(w * scale), int(h * scale)),
                        interpolation=cv2.INTER_CUBIC)

    # 2. Grayscale
    gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)

    # 3. Fast box filter for denoise
    gray = cv2.boxFilter(gray, -1, (3, 3))

    # 4. CLAHE
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)

    # 5. Unsharp mask
    blurred = cv2.GaussianBlur(gray, (0, 0), 2)
    gray = cv2.addWeighted(gray, 1.8, blurred, -0.8, 0)

    # 6. Back to BGR
    result = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    pre_path = img_path + '_pre.png'
    cv2.imwrite(pre_path, result)
    return pre_path


# ── OCR Helper ────────────────────────────────────────────────────────────────
def run_ocr_on(img_path):
    """Run OCR and return list of lines, full text, and average score."""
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


@app.route('/ocr', methods=['POST'])
def run_ocr():
    if 'image' not in request.files:
        return jsonify({'status': 'error', 'error': 'No image uploaded'}), 400
    file = request.files['image']
    if file.filename == '':
        return jsonify({'status': 'error', 'error': 'Empty filename'}), 400

    # Save uploaded file
    upload_dir = os.path.join(os.path.dirname(__file__), 'uploads')
    os.makedirs(upload_dir, exist_ok=True)
    img_path = os.path.join(upload_dir, file.filename)
    file.save(img_path)

    try:
        # Step 1: Run color detection + original OCR in parallel
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            orig_future  = ex.submit(run_ocr_on, img_path)
            color_future = ex.submit(detect_dominant_color, img_path)
            orig_lines, orig_full, orig_avg   = orig_future.result()
            is_color, color_reason            = color_future.result()

        response = {
            'status':             'success',
            'text':               orig_full,
            'confidence':         orig_avg,
            'winner':             'original',
            'preprocessed':       False,
            'color_detected':     is_color,
            'color_reason':       color_reason,
            'original_text':      orig_full,
            'original_score':     orig_avg,
            'enhanced_text':      '',
            'enhanced_score':     0.0,
        }

        # Step 2: Preprocess and run again if color triggers
        if is_color:
            pre_path = preprocess_image(img_path)
            enh_lines, enh_full, enh_avg = run_ocr_on(pre_path)
            
            try:
                os.remove(pre_path)
            except:
                pass

            winner = 'enhanced' if enh_avg >= orig_avg else 'original'
            
            response.update({
                'text':           enh_full if winner == 'enhanced' else orig_full,
                'confidence':     enh_avg if winner == 'enhanced' else orig_avg,
                'winner':         winner,
                'preprocessed':   True,
                'enhanced_text':  enh_full,
                'enhanced_score': enh_avg,
            })

        # Remove the uploaded file to keep disk clean
        try:
            os.remove(img_path)
        except:
            pass

        return jsonify(response)

    except Exception as e:
        # Cleanup uploaded image on crash
        try:
            if os.path.exists(img_path):
                os.remove(img_path)
        except:
            pass
        return jsonify({'status': 'error', 'error': str(e)}), 500


if __name__ == '__main__':
    # Listen on port 5002 for the dedicated API
    app.run(debug=False, host='127.0.0.1', port=5002)
