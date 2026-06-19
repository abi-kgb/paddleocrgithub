# -*- coding: utf-8 -*-
"""
Batch OCR runner for HUID_Images
Uses the smart adaptive color-preprocessing pipeline.
"""
import os
import sys
import time
from datetime import datetime

# Add current dir to path to import app.py
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from app import detect_dominant_color, preprocess_image, run_ocr_on

def main():
    folder_path = r"C:\Users\Abinaya\Desktop\HUID_Images"
    output_file = os.path.join(folder_path, "ocr_results.txt")
    
    if not os.path.exists(folder_path):
        print(f"Error: Folder {folder_path} does not exist.")
        return

    # List and filter image files
    valid_exts = ('.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.webp')
    images = [f for f in os.listdir(folder_path) if f.lower().endswith(valid_exts)]
    
    if not images:
        print(f"No images found in {folder_path}.")
        return
    
    total_count = len(images)
    print(f"Found {total_count} images in {folder_path}.")
    print(f"Writing results incrementally to: {output_file}")
    
    # Initialize the output file with header
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("====================================================\n")
        f.write("      HUID IMAGES BATCH OCR PROCESSING REPORT       \n")
        f.write("====================================================\n")
        f.write(f"Folder Path: {folder_path}\n")
        f.write(f"Total Images Found: {total_count}\n")
        f.write(f"Started on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("====================================================\n\n")

    start_time = time.time()
    
    for idx, img_name in enumerate(images, 1):
        img_path = os.path.join(folder_path, img_name)
        print(f"[{idx}/{total_count}] Processing {img_name}...")
        
        try:
            # Step 1: Run color check and original OCR
            is_color, color_reason = detect_dominant_color(img_path)
            orig_lines, orig_full, orig_avg = run_ocr_on(img_path)
            
            preprocessed_applied = False
            enh_avg = 0.0
            enh_full = ""
            winner = "original"
            final_text = orig_full
            winner_score = orig_avg
            
            # Step 2: Run preprocessed OCR if yellow/red detected
            if is_color:
                preprocessed_applied = True
                pre_path = preprocess_image(img_path)
                try:
                    enh_lines, enh_full, enh_avg = run_ocr_on(pre_path)
                    if enh_avg >= orig_avg:
                        winner = "enhanced"
                        final_text = enh_full
                        winner_score = enh_avg
                finally:
                    # Clean up temporary preprocessed image file
                    if os.path.exists(pre_path):
                        try:
                            os.remove(pre_path)
                        except Exception as e:
                            print(f"  [WARN] Failed to remove temp file {pre_path}: {e}")
            
            # Formulate result report for this image
            color_status = f"YELLOW/RED ({color_reason})" if is_color else "NORMAL"
            
            report_lines = []
            report_lines.append(f"----------------------------------------------------")
            report_lines.append(f"Image {idx}: {img_name}")
            report_lines.append(f"----------------------------------------------------")
            report_lines.append(f"Color Status:  {color_status}")
            report_lines.append(f"Preprocessing: {'Applied' if preprocessed_applied else 'Skipped'}")
            if preprocessed_applied:
                report_lines.append(f"Confidence:    Original OCR: {orig_avg:.1f}% | Preprocessed OCR: {enh_avg:.1f}%")
                report_lines.append(f"Winner OCR:    {winner.upper()} ({winner_score:.1f}%)")
            else:
                report_lines.append(f"Confidence:    Original OCR: {orig_avg:.1f}%")
                report_lines.append(f"Winner OCR:    ORIGINAL ({winner_score:.1f}%)")
            
            report_lines.append(f"Extracted Text:")
            if final_text.strip():
                report_lines.append(final_text)
            else:
                report_lines.append("(No text detected)")
            report_lines.append("\n")
            
            # Append report incrementally to file
            with open(output_file, 'a', encoding='utf-8') as f:
                f.write("\n".join(report_lines) + "\n")
                
        except Exception as e:
            error_msg = f"[ERROR] Failed to process {img_name}: {e}"
            print(error_msg)
            with open(output_file, 'a', encoding='utf-8') as f:
                f.write(f"----------------------------------------------------\n")
                f.write(f"Image {idx}: {img_name}\n")
                f.write(f"----------------------------------------------------\n")
                f.write(f"Status: FAILED\n")
                f.write(f"Error: {e}\n\n")

    end_time = time.time()
    elapsed = end_time - start_time
    summary = (
        f"====================================================\n"
        f"Processing Complete!\n"
        f"Time Elapsed: {elapsed:.2f} seconds (Avg: {elapsed/total_count:.2f}s per image)\n"
        f"Report file saved at: {output_file}\n"
        f"====================================================\n"
    )
    print(summary)
    with open(output_file, 'a', encoding='utf-8') as f:
        f.write(summary)

if __name__ == "__main__":
    main()
