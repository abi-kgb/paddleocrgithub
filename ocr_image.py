# -*- coding: utf-8 -*-
"""
PaddleOCR - Extract text from any image
Usage: python ocr_image.py <path_to_image>
"""
import os
import sys

# Force UTF-8 output on Windows
sys.stdout.reconfigure(encoding='utf-8')

# Disable oneDNN to avoid NotImplementedError on Windows
os.environ['PADDLE_PDX_ENABLE_MKLDNN_BYDEFAULT'] = '0'

# ── Check argument ────────────────────────────────────────────────────────────
if len(sys.argv) < 2:
    print("Usage: python ocr_image.py <path_to_image>")
    print("Example: python ocr_image.py C:\\Users\\You\\Desktop\\photo.jpg")
    sys.exit(1)

img_path = sys.argv[1]

if not os.path.exists(img_path):
    print(f"[ERROR] File not found: {img_path}")
    sys.exit(1)

# ── Run OCR ───────────────────────────────────────────────────────────────────
print("=" * 55)
print(f"  PaddleOCR - Text Extraction")
print("=" * 55)
print(f"  Image : {img_path}")
print("-" * 55)

print("\nLoading OCR models (cached after first run)...")
from paddleocr import PaddleOCR

ocr = PaddleOCR(
    use_doc_orientation_classify=False,
    use_doc_unwarping=False,
    lang='en'
)

print(f"Running OCR...\n")
result = ocr.predict(img_path)

# ── Print results ─────────────────────────────────────────────────────────────
print("=" * 55)
print("  EXTRACTED TEXT")
print("=" * 55)

if result:
    all_texts = []
    for res in result:
        texts  = res.get('rec_texts', [])
        scores = res.get('rec_scores', [])
        for text, score in zip(texts, scores):
            print(f"  [{score*100:5.1f}%]  {text}")
            all_texts.append(text)

    print("\n" + "=" * 55)
    print("  FULL TEXT (combined)")
    print("=" * 55)
    print("\n".join(all_texts))
else:
    print("  (no text detected)")

print("\n" + "=" * 55)
print("  Done!")
print("=" * 55)
