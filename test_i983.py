import fitz
import io
import os
from PIL import Image
from utils.llm_utils import call_groq_vision
from config.settings import GROQ_VISION_MODEL

doc = fitz.open(r"C:\Users\saira\Downloads\SAU-I-983-Instructions.pdf")
print(f"Total pages: {len(doc)}")

for i in range(min(5, len(doc))):
    page = doc[i]
    image_list = page.get_images(full=True)
    if image_list:
        print(f"--- PAGE {i+1} has {len(image_list)} embedded images ---")
        for img_idx, img in enumerate(image_list):
            xref = img[0]
            base_image = doc.extract_image(xref)
            image_bytes = base_image["image"]
            ocr_text = call_groq_vision(GROQ_VISION_MODEL, image_bytes)
            if ocr_text.strip():
                print(f"Image {img_idx+1} OCR Text Preview: {ocr_text[:300]}")
            else:
                print(f"Image {img_idx+1} OCR Text: [No text found]")
