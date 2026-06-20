# -*- coding: utf-8 -*-
"""
PaddleOCR API Client
Share this file with other developers. They can use it to easily communicate 
with your local color-adaptive PaddleOCR API server.

Prerequisites:
  pip install requests

Usage as CLI:
  python ocr_client.py <path_to_image> [--url http://127.0.0.1:5002/ocr] [--json]

Usage in Python Code:
  from ocr_client import extract_text
  
  text, details = extract_text("image.jpg")
  print("Extracted Text:", text)
"""
import sys
import os
import argparse
import json
import requests

DEFAULT_API_URL = "http://127.0.0.1:5002/ocr"

def extract_text(image_path, api_url=DEFAULT_API_URL):
    """
    Sends an image file to the PaddleOCR API server.
    
    Parameters:
      image_path (str): Local path to the image file.
      api_url (str): The URL of the OCR API endpoint.
      
    Returns:
      tuple: (extracted_text, response_details)
        - extracted_text (str): The text returned by the best OCR run.
        - response_details (dict): The complete metadata dictionary (scores, preprocessing status).
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image file not found: {image_path}")
        
    try:
        with open(image_path, 'rb') as f:
            files = {'image': f}
            response = requests.post(api_url, files=files)
            
        if response.status_code == 200:
            data = response.json()
            if data.get('status') == 'success':
                return data.get('text', ''), data
            else:
                raise RuntimeError(data.get('error', 'Unknown API Error'))
        else:
            raise RuntimeError(f"HTTP Error {response.status_code}: {response.text}")
            
    except requests.exceptions.ConnectionError:
        raise ConnectionError(
            f"Could not connect to OCR API server at {api_url}. "
            "Please ensure the Flask ocr_api.py server is running and listening."
        )

def main():
    parser = argparse.ArgumentParser(description="PaddleOCR API Client Utility")
    parser.add_argument("image", help="Path to the image file")
    parser.add_argument("--url", default=DEFAULT_API_URL, help=f"API Server URL (default: {DEFAULT_API_URL})")
    parser.add_argument("--json", action="store_true", help="Output the raw API JSON response instead of plain text")
    
    args = parser.parse_args()
    
    try:
        text, details = extract_text(args.image, api_url=args.url)
        if args.json:
            print(json.dumps(details, indent=2))
        else:
            print(text)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    main()
