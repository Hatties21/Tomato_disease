# ml_service/extract.py
import sys, json, os, shutil
from typing import Dict

def read_stdin_json() -> Dict:
    raw = sys.stdin.read()
    try:
        return json.loads(raw)
    except Exception:
        return {}

# ========= Cấu hình đường dẫn Tesseract & Poppler =========
# ⚠️ Bạn chỉnh lại đúng folder cài đặt trên máy mình
# Ưu tiên biến môi trường hoặc auto-detect tesseract trong PATH
TESSERACT_PATH = os.getenv("TESSERACT_PATH") or shutil.which("tesseract") or r"C:\Program Files\Tesseract-OCR\tesseract.exe"
POPPLER_BIN_PATH = r"C:\poppler-24.08.0\Library\bin"

# Apply vào pytesseract (lazy import để không lỗi nếu chưa cài)
try:
    import pytesseract
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_PATH or ""
except Exception as e:
    pytesseract = None
    sys.stderr.write(f"pytesseract not available: {e}\n")

def extract_text_from_pdf(file_path: str) -> str:
    # Cố gắng đọc text layer nếu có
    try:
        from pdfminer.high_level import extract_text
        return extract_text(file_path) or ""
    except Exception as e:
        sys.stderr.write(f"PDF text extraction failed: {e}\n")
        return ""

def ocr_image_pil(image, lang="vie") -> str:
    if not pytesseract:
        return ""
    return pytesseract.image_to_string(image, lang=lang)

def ocr_any(file_path: str, lang: str = "vie") -> str:
    _, ext = os.path.splitext(file_path.lower())
    try:
        if ext in [".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"]:
            from PIL import Image
            img = Image.open(file_path).convert("RGB")
            return ocr_image_pil(img, lang=lang)

        elif ext == ".pdf":
            # Try text extraction first
            text = extract_text_from_pdf(file_path)
            
            # Always do OCR as well (some PDFs have partial text)
            from pdf2image import convert_from_path
            try:
                pages = convert_from_path(file_path, poppler_path=POPPLER_BIN_PATH, dpi=300)
                ocr_texts = [ocr_image_pil(p, lang=lang) for p in pages]
                ocr_text = "\n\n=== PAGE BREAK ===\n\n".join(ocr_texts)
                
                # Combine both methods
                if text and text.strip():
                    return f"{text}\n\n=== OCR TEXT ===\n\n{ocr_text}"
                else:
                    return ocr_text
            except Exception as e:
                sys.stderr.write(f"OCR error: {e}\n")
                # Fallback to text extraction only
                return text if text else ""
        else:
            return ""
    except Exception as e:
        sys.stderr.write(f"Extract error: {e}\n")
        return ""

def main():
    payload = read_stdin_json()
    file_path = payload.get("file_path")
    lang      = payload.get("lang", "vie")

    if not file_path or not os.path.exists(file_path):
        sys.stdout.write(json.dumps({"error":"file not found", "text": ""}))
        return

    text = ocr_any(file_path, lang)
    sys.stdout.write(json.dumps({"text": text or ""}))

if __name__ == "__main__":
    main()
