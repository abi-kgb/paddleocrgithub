# Local Color-Adaptive PaddleOCR API Server

This folder contains a self-contained local OCR API server. It executes a color-adaptive text extraction pipeline that automatically detects yellow/red dominant stamps, warnings, or engravings, preprocesses the image to increase contrast, and chooses the best text based on line-by-line confidence scores.

## Files Included
1. `ocr_api.py` - The Flask API backend server.
2. `ocr_client.py` - A helper client utility (both Command-Line and importable Python module).
3. `requirements.txt` - Python package dependencies.

---

## 1. Setup & Installation
Ensure you have Python (version 3.8 to 3.11 recommended) installed, then run:

```bash
pip install -r requirements.txt
```

---

## 2. Running the API Server
Start the backend server by running:

```bash
python ocr_api.py
```
The server will boot up and start listening on `http://127.0.0.1:5002`.

---

## 3. Integrating with your Application
You can use `ocr_client.py` to communicate with the server.

### Usage in Python:
Copy `ocr_client.py` to your own application's folder and import it:
```python
from ocr_client import extract_text

# Path to the image file
image = "my_image.jpg"

try:
    # Send image to the API server and get optimal text
    text, details = extract_text(image)
    
    print("--- OCR Result ---")
    print(text)
    print(f"Confidence score: {details['confidence']}%")
    
except Exception as e:
    print(f"OCR failed: {e}")
```

### Usage as CLI:
Run directly from terminal:
```bash
python ocr_client.py my_image.jpg
```
Or retrieve raw JSON details:
```bash
python ocr_client.py my_image.jpg --json
```
