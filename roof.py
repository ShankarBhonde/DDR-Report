import os
import re
import json
import fitz
import pytesseract
from PIL import Image
from fpdf import FPDF
from dotenv import load_dotenv
import google.generativeai as genai
from typing import List, Dict, Any

# pip install pytesseract pillow pymupdf fpdf python-dotenv google-generativeai

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise RuntimeError("Set GEMINI_API_KEY in environment or .env")

genai.configure(api_key=GEMINI_API_KEY)


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)



# Step 1: Extract images from PDFs

def extract_images_from_pdf(pdf_path: str, out_dir: str) -> List[Dict[str, Any]]:
    ensure_dir(out_dir)
    doc = fitz.open(pdf_path)
    images_info = []

    for page_index in range(len(doc)):
        page = doc[page_index]
        image_list = page.get_images(full=True)

        for img in image_list:
            xref = img[0]
            base_image = doc.extract_image(xref)
            image_bytes = base_image["image"]
            ext = base_image.get("ext", "png")

            img_id = f"{os.path.splitext(os.path.basename(pdf_path))[0]}_p{page_index + 1}_img{xref}"
            out_path = os.path.join(out_dir, f"{img_id}.{ext}")

            with open(out_path, "wb") as f:
                f.write(image_bytes)

            images_info.append({
                "id": img_id,
                "path": out_path,
                "page": page_index + 1,
                "xref": xref
            })

    for i in range(len(doc)):
        page = doc[i]
        snap_path = os.path.join(
            out_dir,
            f"{os.path.splitext(os.path.basename(pdf_path))[0]}_page{i + 1}.png"
        )

        if not os.path.exists(snap_path):
            pix = page.get_pixmap(dpi=200)
            pix.save(snap_path)
            images_info.append({
                "id": f"{os.path.splitext(os.path.basename(pdf_path))[0]}_page{i + 1}",
                "path": snap_path,
                "page": i + 1,
                "xref": None
            })

    doc.close()
    return images_info



# Step 2: OCR

def ocr_image(image_path: str) -> str:
    try:
        img = Image.open(image_path).convert("RGB")
        text = pytesseract.image_to_string(img)
        return text.strip()
    except Exception as e:
        return f"OCR_ERROR: {e}"



def ocr_images(images: List[Dict[str, Any]]) -> Dict[str, str]:
    results = {}
    for img in images:
        results[img["id"]] = ocr_image(img["path"])
    return results


# Step 3: Thermal Parsing

def parse_thermal_from_text(text: str) -> List[Dict[str, Any]]:
    thermals = []

    hotspot_matches = re.findall(
        r"Hotspot[:\s]*([0-9]+(?:\.[0-9]+)?)\s*°?C",
        text,
        flags=re.IGNORECASE
    )

    coldspot_matches = re.findall(
        r"Coldspot[:\s]*([0-9]+(?:\.[0-9]+)?)\s*°?C",
        text,
        flags=re.IGNORECASE
    )

    emissivity_matches = re.findall(
        r"Emissivity[:\s]*([0-9]+(?:\.[0-9]+)?)",
        text,
        flags=re.IGNORECASE
    )

    count = max(len(hotspot_matches), len(coldspot_matches), len(emissivity_matches), 1)

    for i in range(count):
        thermals.append({
            "source_id": f"thermal_{i + 1}",
            "hotspot": float(hotspot_matches[i]) if i < len(hotspot_matches) else None,
            "coldspot": float(coldspot_matches[i]) if i < len(coldspot_matches) else None,
            "emissivity": float(emissivity_matches[i]) if i < len(emissivity_matches) else None,
            "notes": None
        })

    return thermals



# Step 4: Build Payload

def build_structured_payload(ocr_map, images, thermal_list):
    observations = []

    for img in images:
        text = ocr_map.get(img["id"], "")
        if text:
            observations.append({
                "source_id": img["id"],
                "page": img.get("page"),
                "text": text
            })

    return {
        "observations": observations,
        "images": [
            {
                "id": img["id"],
                "path": img["path"],
                "page": img.get("page")
            }
            for img in images
        ],
        "thermal_readings": thermal_list,
        "rules": [
            "Do NOT invent facts.",
            "If information is missing, write 'Not Available'.",
            "Return output strictly as JSON."
        ]
    }


DDR_JSON_SCHEMA = {
    "PropertyIssueSummary": "string",
    "AreaObservations": [],
    "ProbableRootCause": [],
    "SeverityAssessment": [],
    "RecommendedActions": [],
    "AdditionalNotes": [],
    "MissingOrUnclearInformation": []
}



# Step 5: Gemini LLM Call

def call_llm_generate_ddr(payload, model_name="gemini-3.1-flash-lite-preview"):
    instruction = (
        "You are a technical DDR report generator. "
        "Use ONLY the provided observations and thermal readings. "
        "Do NOT invent facts. If data is missing use 'Not Available'. "
        "Return ONLY valid JSON."
    )

    prompt = json.dumps({
        "instruction": instruction,
        "payload": payload,
        "schema": DDR_JSON_SCHEMA
    }, indent=2)

    model = genai.GenerativeModel(model_name)
    response = model.generate_content(prompt)
    text = response.text.strip()

    try:
        return json.loads(text)
    except Exception:
        match = re.search(r"(\{.*\})", text, flags=re.S)
        if match:
            return json.loads(match.group(1))
        raise RuntimeError(f"Gemini returned invalid JSON:\n{text}")



# Step 6: PDF Rendering

class DDRPDF(FPDF):
    def header(self):
        self.set_font("Arial", "B", 14)
        self.cell(0, 10, "Detailed Diagnostic Report (DDR)", ln=True, align="C")
        self.ln(5)



def render_ddr_pdf(ddr, output_path="Final_DDR_Report.pdf"):
    pdf = DDRPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font("Arial", size=11)

    for key, value in ddr.items():
        pdf.set_font("Arial", "B", 12)
        pdf.cell(0, 8, key, ln=True)
        pdf.set_font("Arial", size=11)

        if isinstance(value, list):
            for item in value:
                pdf.multi_cell(0, 6, f"- {str(item)}")
        else:
            pdf.multi_cell(0, 6, str(value))

        pdf.ln(3)

    pdf.output(output_path)
    print(f"PDF generated: {output_path}")



# Main Pipeline
def run_pipeline(input_pdfs, work_dir="ddr_work"):
    ensure_dir(work_dir)
    images_dir = os.path.join(work_dir, "images")
    ensure_dir(images_dir)

    all_images = []
    for pdf_file in input_pdfs:
        all_images.extend(extract_images_from_pdf(pdf_file, images_dir))

    print("Running OCR...")
    ocr_map = ocr_images(all_images)

    full_text = "\n\n".join(ocr_map.values())
    thermal_list = parse_thermal_from_text(full_text)

    payload = build_structured_payload(ocr_map, all_images, thermal_list)

    with open(os.path.join(work_dir, "payload.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print("Calling Gemini model...")
    ddr_json = call_llm_generate_ddr(payload)

    with open(os.path.join(work_dir, "ddr_output.json"), "w", encoding="utf-8") as f:
        json.dump(ddr_json, f, indent=2)

    render_ddr_pdf(ddr_json)
    print("Pipeline completed successfully.")


if __name__ == "__main__":
    input_pdfs = [
        "inspection_report.pdf",
        "thermal_report.pdf"
    ]

    run_pipeline(input_pdfs)
