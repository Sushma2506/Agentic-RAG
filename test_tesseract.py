import fitz
import io
import os
from PIL import Image
import pytesseract

pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

doc = fitz.open(r"C:\Users\saira\Downloads\Sample Documentation.pdf")
print(f"Total pages: {len(doc)}")

# Let's check page 3 (which had contact info according to the summary)
for i in range(min(5, len(doc))):
    page = doc[i]
    pix = page.get_pixmap(dpi=300) # use 300 for better OCR accuracy
    img = Image.open(io.BytesIO(pix.tobytes("png")))
    text = pytesseract.image_to_string(img)
    print(f"--- PAGE {i} OCR TEXT ---")
    print(text[:500])
    
    # search for numbers
    import re
    phones = re.findall(r'[\+\(]?[1-9][0-9 .\-\(\)]{8,}[0-9]', text)
    if phones:
        print("FOUND POTENTIAL PHONES:", phones)
