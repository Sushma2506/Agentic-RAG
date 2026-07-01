import sys
import os

# Ensure project root (containing utils) is in path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.append(project_root)

from utils.llm_utils import get_active_sources, call_groq_vision, GROQ_VISION_MODEL

def main():
    # Test get_active_sources (should return dict, possibly empty if no Pinecone config)
    sources = get_active_sources()
    print("Active sources:", sources)
    # Simple check for call_groq_vision (skip if API key missing)
    try:
        # Create a tiny white PNG image bytes
        import base64
        from io import BytesIO
        from PIL import Image
        img = Image.new('RGB', (10, 10), color='white')
        buf = BytesIO()
        img.save(buf, format='PNG')
        image_bytes = buf.getvalue()
        result = call_groq_vision(GROQ_VISION_MODEL, image_bytes)
        print("OCR result (truncated):", result[:200])
    except Exception as e:
        print("OCR test skipped or failed:", e)

if __name__ == "__main__":
    main()
