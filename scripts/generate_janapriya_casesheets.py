"""Generate Janapriya-style case sheet prescriptions from a template image."""

from __future__ import annotations

import argparse
import io
import json
import random
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Sequence

try:
    import fitz  # PyMuPDF
except Exception as exc:  # pragma: no cover
    raise SystemExit("PyMuPDF (fitz) is required in the active environment.") from exc

try:
    from PIL import Image, ImageDraw, ImageFont
except Exception as exc:  # pragma: no cover
    raise SystemExit("Pillow is required in the active environment.") from exc


PAGE_SIZE_PT = (595, 842)
TEMPLATE_SIZE = (2480, 3508)

FIRST_NAMES = [
    "Asha",
    "Arun",
    "Deepa",
    "Kiran",
    "Maya",
    "Nikhil",
    "Priya",
    "Ravi",
    "Sana",
    "Vijay",
]

LAST_NAMES = [
    "Patel",
    "Rao",
    "Shetty",
    "Gupta",
    "Nair",
    "Sharma",
    "Das",
    "Singh",
    "Kapoor",
    "Menon",
]

DIAGNOSES = [
    "FEBRILE ILLNESS (SUSPECTED VIRAL FEVER)",
    "UPPER RESPIRATORY TRACT INFECTION",
    "GASTRITIS / DYSPEPSIA",
    "ACUTE PHARYNGITIS",
    "MUSCLE STRAIN",
    "HEADACHE WITH BODY ACHE",
]

MEDICATIONS = [
    ("MEPRAZEN 40", "ESOMEPRAZOLE"),
    ("CALPOL 650 TABLET", "PARACETAMOL"),
    ("DOLO 650 TABLET", "PARACETAMOL"),
    ("ELECTRAL ORS SACHET", ""),
    ("AZEE 500", "AZITHROMYCIN"),
    ("MONTAIR LC", "LEVOCETIRIZINE + MONTELUKAST"),
    ("PAN 40", "PANTOPRAZOLE"),
    ("CETIRIZINE 10", "CETIRIZINE"),
]

FREQUENCIES = [
    "1-0-1",
    "1-1-1",
    "0-1-0",
    "1-0-0",
    "S-O-S",
]

DURATIONS = [
    "After meals / 5 days",
    "Before meals / 5 days",
    "At bedtime / 3 days",
    "If fever > 101F",
    "Continue for 7 days",
]


@dataclass
class MedicineRow:
    name: str
    generic: str
    frequency: str
    duration: str
    qty: int


@dataclass
class CaseSheetFields:
    patient_name: str
    age: int
    gender: str
    uhid: str
    appt_no: str
    date_text: str
    doctor: str
    diagnosis: str
    medicines: List[MedicineRow]
    next_visit: str


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = []
    if bold:
        candidates.extend(["DejaVuSans-Bold.ttf", "Arial Bold.ttf", "Arial-Bold.ttf"])
    candidates.extend(["DejaVuSans.ttf", "Arial.ttf", "LiberationSans-Regular.ttf"])

    for font_name in candidates:
        try:
            return ImageFont.truetype(font_name, size=size)
        except Exception:
            continue

    return ImageFont.load_default()


def _random_date(rng: random.Random) -> datetime:
    start = datetime(2025, 1, 1)
    return start + timedelta(days=rng.randint(0, 600))


def _format_date(dt: datetime) -> str:
    return dt.strftime("%d-%b-%Y %I.%M.%S %p")


def _generate_fields(rng: random.Random, doctor: str) -> CaseSheetFields:
    patient = f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}"
    age = rng.randint(18, 70)
    gender = rng.choice(["Male", "Female"])
    uhid = str(rng.randint(1000, 9999))
    appt_no = str(rng.randint(1000, 9999))
    date_text = _format_date(_random_date(rng))
    diagnosis = rng.choice(DIAGNOSES)
    next_visit = (_random_date(rng) + timedelta(days=rng.choice([7, 10, 14]))).strftime("%d-%b-%Y")

    meds = rng.sample(MEDICATIONS, k=3)
    medicines: List[MedicineRow] = []
    for name, generic in meds:
        medicines.append(
            MedicineRow(
                name=name,
                generic=generic,
                frequency=rng.choice(FREQUENCIES),
                duration=rng.choice(DURATIONS),
                qty=rng.choice([3, 5, 7, 10, 14]),
            )
        )

    return CaseSheetFields(
        patient_name=patient,
        age=age,
        gender=gender,
        uhid=uhid,
        appt_no=appt_no,
        date_text=date_text,
        doctor=doctor,
        diagnosis=diagnosis,
        medicines=medicines,
        next_visit=next_visit,
    )


def _apply_forgery(fields: CaseSheetFields, rng: random.Random) -> tuple[CaseSheetFields, List[str]]:
    forged = CaseSheetFields(**{**fields.__dict__})
    forgery_types: List[str] = []
    choice = rng.choice(["date_change", "quantity_change", "drug_name_change"])
    forgery_types.append(choice)

    if choice == "date_change":
        dt = datetime.strptime(fields.date_text, "%d-%b-%Y %I.%M.%S %p")
        forged.date_text = _format_date(dt + timedelta(days=rng.choice([1, 2, 3])))
    elif choice == "quantity_change":
        target = rng.choice(forged.medicines)
        target.qty = max(1, target.qty + rng.choice([5, 10]))
    else:
        target = rng.choice(forged.medicines)
        alt = rng.choice([item for item in MEDICATIONS if item[0] != target.name])
        target.name = alt[0]
        target.generic = alt[1]

    return forged, forgery_types


def _compose_text(fields: CaseSheetFields) -> str:
    lines = [
        f"Patient: {fields.patient_name}",
        f"Age/Gender: {fields.age} / {fields.gender}",
        f"UHID: {fields.uhid}",
        f"Appt No: {fields.appt_no}",
        f"Date: {fields.date_text}",
        f"Doctor: {fields.doctor}",
        f"Diagnosis: {fields.diagnosis}",
    ]
    for idx, med in enumerate(fields.medicines, start=1):
        lines.append(
            f"{idx}. {med.name} {med.generic} | {med.frequency} | {med.duration} | Qty {med.qty}"
        )
    lines.append(f"Next Visit: {fields.next_visit}")
    return "\n".join(lines)


def _draw_wrapped(
    draw: ImageDraw.ImageDraw,
    text: str,
    x: int,
    y: int,
    max_width: int,
    font: ImageFont.ImageFont,
    fill: tuple[int, int, int],
    line_height: int,
    max_lines: int = 2,
) -> None:
    words = text.split()
    lines: List[str] = []
    current = []
    for word in words:
        trial = " ".join(current + [word])
        width = draw.textlength(trial, font=font)
        if width <= max_width or not current:
            current.append(word)
        else:
            lines.append(" ".join(current))
            current = [word]
        if len(lines) >= max_lines:
            break
    if current and len(lines) < max_lines:
        lines.append(" ".join(current))

    for idx, line in enumerate(lines[:max_lines]):
        draw.text((x, y + idx * line_height), line, font=font, fill=fill)


def _render_casesheet(template: Image.Image, fields: CaseSheetFields) -> Image.Image:
    img = template.copy()
    draw = ImageDraw.Draw(img)

    text_fill = (0, 0, 0)
    name_font = _load_font(32, bold=False)
    value_font = _load_font(30, bold=False)
    diag_font = _load_font(28, bold=False)
    med_font = _load_font(28, bold=False)
    small_font = _load_font(26, bold=False)

    # Clear areas for dynamic text
    clear_rects = [
        (340, 580, 1950, 650),
        (2100, 580, 2420, 650),
        (340, 670, 1700, 740),
        (1980, 670, 2420, 740),
    ]

    left_clear_x1, left_clear_x2 = 720, 1350
    right_clear_x1, right_clear_x2 = 1850, 2400
    clear_rects.extend([
        (left_clear_x1, 800, left_clear_x2, 850),
        (left_clear_x1, 860, left_clear_x2, 910),
        (left_clear_x1, 920, left_clear_x2, 970),
        (right_clear_x1, 800, right_clear_x2, 850),
        (right_clear_x1, 860, right_clear_x2, 910),
        (right_clear_x1, 920, right_clear_x2, 970),
    ])

    clear_rects.append((980, 1180, 2300, 1270))

    med_start_y = 1840
    row_h = 230
    for idx in range(3):
        row_top = med_start_y + idx * row_h
        clear_rects.extend([
            (520, row_top + 10, 1120, row_top + 160),
            (1180, row_top + 10, 1400, row_top + 160),
            (1500, row_top + 10, 2160, row_top + 170),
            (2200, row_top + 10, 2360, row_top + 160),
        ])

    clear_rects.append((520, 2660, 1200, 2730))
    clear_rects.append((1750, 2950, 2400, 3020))

    for rect in clear_rects:
        draw.rectangle(rect, fill=(255, 255, 255))

    # Top lines
    draw.text((360, 600), fields.patient_name, font=name_font, fill=text_fill)
    draw.text((2140, 600), str(fields.age), font=name_font, fill=text_fill)

    draw.text((360, 690), fields.uhid, font=name_font, fill=text_fill)
    draw.text((1980, 690), fields.date_text.split()[0], font=name_font, fill=text_fill)

    # Patient block
    left_x = 760
    right_x = 1900
    draw.text((left_x, 820), f"Mr.{fields.patient_name}".replace("Mr.M", "Mr."), font=value_font, fill=text_fill)
    draw.text((left_x, 880), f"{fields.age} Yrs / {fields.gender}", font=value_font, fill=text_fill)
    draw.text((left_x, 940), fields.uhid, font=value_font, fill=text_fill)

    draw.text((right_x, 820), fields.appt_no, font=value_font, fill=text_fill)
    draw.text((right_x, 880), fields.date_text, font=value_font, fill=text_fill)
    draw.text((right_x, 940), fields.doctor, font=value_font, fill=text_fill)

    # Diagnosis
    draw.text((1040, 1220), fields.diagnosis, font=diag_font, fill=text_fill)

    # Medicine rows
    for idx, med in enumerate(fields.medicines, start=1):
        row_y = med_start_y + (idx - 1) * row_h + 40
        draw.text((380, row_y), str(idx), font=med_font, fill=text_fill)
        draw.text((560, row_y), med.name, font=med_font, fill=text_fill)
        if med.generic:
            draw.text((560, row_y + 36), med.generic, font=small_font, fill=text_fill)
        draw.text((1200, row_y + 6), med.frequency, font=med_font, fill=text_fill)
        _draw_wrapped(
            draw,
            med.duration,
            1540,
            row_y + 6,
            max_width=560,
            font=small_font,
            fill=text_fill,
            line_height=30,
            max_lines=2,
        )
        draw.text((2240, row_y + 6), str(med.qty), font=med_font, fill=text_fill)

    # Next visit and doctor signature
    draw.text((520, 2680), fields.next_visit, font=med_font, fill=text_fill)
    draw.text((1820, 2970), fields.doctor, font=med_font, fill=text_fill)

    return img


def _create_pdf_from_image(image: Image.Image, pdf_path: Path, embedded_lines: Sequence[str]) -> None:
    pdf_path.parent.mkdir(parents=True, exist_ok=True)

    doc = fitz.open()
    page = doc.new_page(width=PAGE_SIZE_PT[0], height=PAGE_SIZE_PT[1])

    rect = fitz.Rect(0, 0, PAGE_SIZE_PT[0], PAGE_SIZE_PT[1])
    png_buffer = io.BytesIO()
    image.save(png_buffer, format="PNG")
    page.insert_image(rect, stream=png_buffer.getvalue())

    start_y = PAGE_SIZE_PT[1] - 120
    for line in embedded_lines:
        page.insert_text((60, start_y), line, fontsize=9, color=(1, 1, 1))
        start_y += 12

    doc.save(pdf_path)
    doc.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Janapriya case sheet prescriptions.")
    parser.add_argument("--template", required=True, help="Path to template image")
    parser.add_argument("--output-dir", default="data/prescription_dataset_janapriya")
    parser.add_argument("--total", type=int, default=10)
    parser.add_argument("--forged-count", type=int, default=3)
    parser.add_argument("--doctor", default="Dr.HASSAN MUBARAK")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--formats", default="png,pdf", help="png, pdf, or both")

    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    template = Image.open(args.template).convert("RGB")
    if template.size != TEMPLATE_SIZE:
        template = template.resize(TEMPLATE_SIZE)

    rng = random.Random(args.seed)
    total = args.total
    forged_count = max(0, min(args.forged_count, total))
    real_count = total - forged_count

    labels = ["real"] * real_count + ["forged"] * forged_count
    rng.shuffle(labels)

    formats = [item.strip().lower() for item in args.formats.split(",") if item.strip()]

    metadata_path = output_dir / "metadata.jsonl"
    with metadata_path.open("w", encoding="utf-8") as meta_file:
        for idx, label in enumerate(labels, start=1):
            sample_id = f"jan_{idx:04d}"
            base_fields = _generate_fields(rng, args.doctor)
            visible_fields = base_fields
            embedded_fields = base_fields
            forgery_types: List[str] = []

            if label == "forged":
                visible_fields, forgery_types = _apply_forgery(base_fields, rng)

            image = _render_casesheet(template, visible_fields)

            img_rel_path = Path("train") / label / "digital" / "janapriya_casesheet" / "images" / f"{sample_id}.png"
            img_path = output_dir / img_rel_path
            img_path.parent.mkdir(parents=True, exist_ok=True)
            if "png" in formats:
                image.save(img_path, format="PNG")

            pdf_rel_path = Path("train") / label / "digital" / "janapriya_casesheet" / f"{sample_id}.pdf"
            pdf_path = output_dir / pdf_rel_path
            if "pdf" in formats:
                embedded_lines = _compose_text(embedded_fields).split("\n")
                _create_pdf_from_image(image, pdf_path, embedded_lines)

            meta = {
                "id": sample_id,
                "file": str(pdf_rel_path.as_posix()) if "pdf" in formats else "",
                "image_file": str(img_rel_path.as_posix()) if "png" in formats else "",
                "label": label,
                "format": "digital",
                "theme": "janapriya_casesheet",
                "split": "train",
                "forgery_types": forgery_types,
                "visible_text": _compose_text(visible_fields),
                "embedded_text": _compose_text(embedded_fields),
            }
            meta_file.write(json.dumps(meta) + "\n")

    print(json.dumps({"total": total, "output_dir": str(output_dir)}, indent=2))


if __name__ == "__main__":
    main()
