# Report Analysis Router — OCR + data extraction from medical reports
import os
import io
import re
import asyncio
from fastapi import APIRouter
from schemas import ReportRequest, ExtractedData

router = APIRouter()


async def run_windows_ocr_multi_angle(file_path: str) -> str:
    """
    Perform Windows Native Media OCR with 4-angle rotation detection (0, 90, 180, 270)
    to handle photographs taken sideways or upside down.
    """
    try:
        from PIL import Image
        from winsdk.windows.media.ocr import OcrEngine
        from winsdk.windows.graphics.imaging import BitmapDecoder
        from winsdk.windows.storage.streams import InMemoryRandomAccessStream, DataWriter

        orig = Image.open(file_path)
        if orig.mode not in ('RGB', 'L'):
            orig = orig.convert('RGB')
        engine = OcrEngine.try_create_from_user_profile_languages()
        best_text = ""

        # Try 4 standard camera angles
        for rot in [0, 270, 90, 180]:
            rotated = orig.rotate(rot, expand=True) if rot != 0 else orig
            buf = io.BytesIO()
            rotated.save(buf, format='PNG')
            stream = InMemoryRandomAccessStream()
            writer = DataWriter(stream)
            writer.write_bytes(bytearray(buf.getvalue()))
            await writer.store_async()
            stream.seek(0)
            decoder = await BitmapDecoder.create_async(stream)
            bmp = await decoder.get_software_bitmap_async()
            res = await engine.recognize_async(bmp)
            if len(res.text) > len(best_text):
                best_text = res.text
        return best_text
    except Exception as e:
        print(f"[WARN] Windows OCR error: {e}")
        return ""


def extract_vitals_from_text(text: str) -> dict:
    """Extract vital signs from raw text using flexible clinical regex."""
    vitals = {}
    text_lower = text.lower()

    # Heart rate / pulse
    hr_patterns = [
        r'(?:heart\s*rate|pulse\s*rate|pulse|hr)[\s:=]*(\d{2,3}(?:\.\d+)?)',
        r'(\d{2,3})\s*(?:bpm|beats?\s*per\s*min)',
    ]
    for pattern in hr_patterns:
        match = re.search(pattern, text_lower)
        if match:
            vitals['heartRate'] = float(match.group(1))
            break

    # Blood pressure (e.g. 120/80, 130 / 85)
    bp_pattern = r'(?:bp|blood\s*pressure)[\s:=]*(\d{2,3})\s*[/\\]\s*(\d{2,3})'
    bp_match = re.search(bp_pattern, text_lower)
    if bp_match:
        vitals['bpSystolic'] = float(bp_match.group(1))
        vitals['bpDiastolic'] = float(bp_match.group(2))

    # SpO2 / Oxygen
    spo2_patterns = [
        r'(?:spo2|sp\s*o2|oxygen\s*sat|o2\s*sat)[\s:=]*(\d{2,3}(?:\.\d+)?)',
        r'(\d{2,3})\s*%\s*(?:spo2|sat)',
    ]
    for pattern in spo2_patterns:
        match = re.search(pattern, text_lower)
        if match:
            vitals['spo2'] = float(match.group(1))
            break

    # Respiratory rate
    rr_patterns = [
        r'(?:respiratory\s*rate|resp\s*rate|rr)[\s:=]*(\d{1,2}(?:\.\d+)?)',
        r'(\d{1,2})\s*(?:breaths?\s*per\s*min|/min)',
    ]
    for pattern in rr_patterns:
        match = re.search(pattern, text_lower)
        if match:
            vitals['respiratoryRate'] = float(match.group(1))
            break

    # Temperature
    temp_patterns = [
        r'(?:temperature|temp)[\s:=]*(\d{2,3}\.?\d*)\s*°?\s*[fF]',
        r'(?:temperature|temp)[\s:=]*(\d{2,3}\.?\d*)',
    ]
    for pattern in temp_patterns:
        match = re.search(pattern, text_lower)
        if match:
            val = float(match.group(1))
            if 90 < val < 110:
                vitals['temperature'] = val
            elif 30 < val < 45:
                vitals['temperature'] = round(val * 9/5 + 32, 1)
            break

    return vitals


def extract_labs_from_text(text: str) -> dict:
    """Extract laboratory values including international and Indian diagnostic terminology."""
    labs = {}

    # WBC / Total Leucocyte Count (TLC)
    wbc_match = re.search(
        r'(?:total\s*leucocyte\s*count\s*(?:\([^\)]*\))?|total\s*leukocyte\s*count|tlc|white\s*blood\s*cells?|wbc)[\s:=]*(\d+\.?\d*)',
        text, re.I
    )
    if wbc_match:
        labs['wbc'] = float(wbc_match.group(1))

    # Hemoglobin / Haemoglobin (HB)
    hb_match = re.search(
        r'(?:haemoglobin|hemoglobin|hb)\s*(?:\([^\)]*\))?[\s:=]*(\d+\.?\d*)',
        text, re.I
    )
    if hb_match:
        labs['hemoglobin'] = float(hb_match.group(1))

    # Platelet Count
    plt_match = re.search(
        r'(?:platelet\s*count|platelets?|plt)[\s:=]*(\d+\.?\d*)',
        text, re.I
    )
    if plt_match:
        labs['platelets'] = float(plt_match.group(1))

    # Creatinine
    creat_match = re.search(
        r'(?:serum\s*creatinine|creatinine|creat)[\s:=]*(\d+\.?\d*)',
        text, re.I
    )
    if creat_match:
        labs['creatinine'] = float(creat_match.group(1))

    # Lactate
    lact_match = re.search(
        r'(?:blood\s*lactate|lactic\s*acid|lactate)[\s:=]*(\d+\.?\d*)',
        text, re.I
    )
    if lact_match:
        labs['lactate'] = float(lact_match.group(1))

    # Blood Urea Nitrogen / BUN
    bun_match = re.search(
        r'(?:blood\s*urea\s*nitrogen|bun|blood\s*urea)[\s:=]*(\d+\.?\d*)',
        text, re.I
    )
    if bun_match:
        labs['bun'] = float(bun_match.group(1))

    # Glucose / Blood Sugar
    glu_match = re.search(
        r'(?:fasting\s*glucose|random\s*glucose|blood\s*sugar|glucose)[\s:=]*(\d+\.?\d*)',
        text, re.I
    )
    if glu_match:
        labs['glucose'] = float(glu_match.group(1))

    return labs


def extract_medicines_from_text(text: str) -> list:
    """Extract medicine names and dosages from text."""
    medicines = []
    med_pattern = r'(?:tab(?:let)?\.?\s*|cap(?:sule)?\.?\s*)?([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+)?)\s+(\d+\s*(?:mg|mcg|ml|g))\s*(?:[-–]\s*)?(\d+\s*(?:times?\s*(?:daily|a\s*day)|x\s*(?:daily|a\s*day)|od|bd|tid|qid))?'

    matches = re.finditer(med_pattern, text, re.IGNORECASE)
    for match in matches:
        med = {
            'name': match.group(1).strip(),
            'dosage': match.group(2).strip() if match.group(2) else None,
            'frequency': match.group(3).strip() if match.group(3) else None,
        }
        medicines.append(med)

    return medicines


@router.post("/report", response_model=ExtractedData)
async def analyze_report(request: ReportRequest):
    """
    Extract vitals, labs, and medicines from an uploaded medical report.
    Supports PDF (PyMuPDF) and Images (Windows Media OCR with auto-rotation).
    """
    file_path = request.file_path
    if not os.path.isabs(file_path):
        server_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'server', file_path))
        if os.path.exists(server_path):
            file_path = server_path
        else:
            file_path = os.path.abspath(file_path)

    raw_text = ""

    try:
        if not os.path.exists(file_path):
            print(f"[WARN] File not found: {file_path}")
            return ExtractedData(status=f"file_not_found: {file_path}")
        # 1. Try PDF extraction first
        if file_path.lower().endswith('.pdf'):
            try:
                import fitz  # PyMuPDF
                doc = fitz.open(file_path)
                for page in doc:
                    raw_text += page.get_text() + "\n"
                doc.close()
            except Exception as e:
                print(f"[WARN] PDF text extraction failed: {e}")

        # 2. If no text or image file, run high-precision multi-angle OCR
        if not raw_text.strip():
            # Run Windows Media OCR with 4-angle rotation
            raw_text = await run_windows_ocr_multi_angle(file_path)

            # Fallback to PyTesseract if Windows OCR didn't yield text
            if not raw_text.strip():
                try:
                    import pytesseract
                    from PIL import Image
                    img = Image.open(file_path)
                    raw_text = pytesseract.image_to_string(img)
                except Exception as e:
                    print(f"[WARN] PyTesseract fallback failed: {e}")

        # 3. Extract structured data from text
        vitals = extract_vitals_from_text(raw_text)
        labs = extract_labs_from_text(raw_text)
        medicines = extract_medicines_from_text(raw_text)

        return ExtractedData(
            vitals=vitals,
            labs=labs,
            medicines=medicines,
            raw_text=raw_text[:4000],
            status="success",
        )

    except Exception as e:
        print(f"[ERROR] analyze_report failed: {e}")
        return ExtractedData(
            status=f"extraction_failed: {str(e)}",
        )
