# -*- coding: utf-8 -*-
"""
Quick PaddleOCR test script
"""
import os
import sys

# Force UTF-8 output on Windows
sys.stdout.reconfigure(encoding='utf-8')

# Disable oneDNN (MKL-DNN) to avoid NotImplementedError on Windows with PaddlePaddle 3.x
os.environ['PADDLE_PDX_ENABLE_MKLDNN_BYDEFAULT'] = '0'

print("=" * 50)
print("PaddleOCR Quick Test")
print("=" * 50)

# 1. Import check
print("\n[1] Importing paddleocr...")
from paddleocr import PaddleOCR
print("    [OK] paddleocr imported successfully")

# 2. Import paddle
print("\n[2] Importing paddlepaddle...")
import paddle
print(f"    [OK] PaddlePaddle version: {paddle.__version__}")

# 3. Find a sample test image in the repo
print("\n[3] Looking for a sample image...")
sample_paths = [
    r"doc\imgs\11.jpg",
    r"doc\imgs\img_12.jpg",
    r"doc\imgs\ch_doc3.jpg",
    r"doc\imgs_words\ch\word_1.jpg",
]
img_path = None
for p in sample_paths:
    full = os.path.join(os.path.dirname(__file__), p)
    if os.path.exists(full):
        img_path = full
        print(f"    [OK] Found: {p}")
        break

if img_path is None:
    print("    [!] No sample image found, creating a simple test image...")
    from PIL import Image, ImageDraw
    img = Image.new('RGB', (400, 100), color='white')
    draw = ImageDraw.Draw(img)
    draw.text((50, 30), "Hello PaddleOCR!", fill='black')
    img_path = os.path.join(os.path.dirname(__file__), "test_image.png")
    img.save(img_path)
    print(f"    [OK] Created test image: {img_path}")

# 4. Initialize PaddleOCR (English, CPU)
print("\n[4] Initializing PaddleOCR (lang=en, CPU mode)...")
print("    (First run will download models ~10-50MB, please wait...)")
ocr = PaddleOCR(use_doc_orientation_classify=False, use_doc_unwarping=False, lang='en')
print("    [OK] PaddleOCR initialized")

# 5. Run OCR
print(f"\n[5] Running OCR on: {os.path.basename(img_path)}")
result = ocr.predict(img_path)
print("    [OK] OCR completed!")

# 6. Print results
print("\n[6] OCR Results:")
print("-" * 40)
if result:
    for res in result:
        res.print()
else:
    print("    (no text detected)")

print("\n" + "=" * 50)
print("[OK] PaddleOCR is working correctly!")
print("=" * 50)
