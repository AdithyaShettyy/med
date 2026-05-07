"""Synthetic prescription dataset generator.

Creates real/forged PDF prescriptions with optional OCR vs PDF text mismatches.
Designed for MedForge pipeline testing and model training.
"""

from __future__ import annotations

import argparse
import json
import random
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
import io
from typing import Dict, List, Sequence, Tuple

try:
    import fitz  # PyMuPDF
except Exception as exc:  # pragma: no cover
    raise SystemExit("PyMuPDF (fitz) is required in the active environment.") from exc

try:
    from PIL import Image, ImageDraw, ImageFont
except Exception as exc:  # pragma: no cover
    raise SystemExit("Pillow is required in the active environment.") from exc


PAGE_SIZE_PT = (595, 842)
IMAGE_SIZE_PX = (1240, 1754)

DEFAULT_FORGERY_TYPES = [
    "numeric_change",
    "drug_name_change",
    "date_change",
    "quantity_change",
    "visual_splice",
]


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

DRUGS = [
    "amoxicillin",
    "paracetamol",
    "ibuprofen",
    "azithromycin",
    "metformin",
    "atorvastatin",
    "cetirizine",
    "omeprazole",
    "doxycycline",
    "losartan",
]

FREQUENCIES = [
    "once daily",
    "twice daily",
    "thrice daily",
    "after meals",
    "before meals",
    "every 6 hours",
]

UNITS = ["mg", "ml"]

CLINIC_NAMES = [
    "CityCare Clinic",
    "Sunrise Medical Center",
    "Greenfield Health",
    "Wellness Point",
    "NovaCare Hospital",
]

CLINIC_LINES = [
    "12 Main Road, Sector 4",
    "Mangalore, Karnataka",
    "Phone: 0824-123-4567",
]


@dataclass
class PrescriptionFields:
    patient: str
    age: int
    gender: str
    doctor: str
    reg_no: str
    date: str
    drug: str
    dosage: int
    unit: str
    frequency: str
    duration_days: int
    quantity: int
    clinic_name: str
    clinic_lines: List[str]

    def rx_lines(self) -> List[str]:
        line = (
            f"{self.drug} {self.dosage} {self.unit} - {self.frequency} "
            f"- {self.duration_days} days - Qty {self.quantity}"
        )
        return [line]


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "DejaVuSans.ttf",
        "Arial.ttf",
        "LiberationSans-Regular.ttf",
    ]
    for font_name in candidates:
        try:
            return ImageFont.truetype(font_name, size=size)
        except Exception:
            continue
    return ImageFont.load_default()


def _compose_text_lines(fields: PrescriptionFields) -> List[str]:
    return [
        f"Patient: {fields.patient}",
        f"Age: {fields.age}",
        f"Gender: {fields.gender}",
        f"Doctor: {fields.doctor}",
        f"Reg No: {fields.reg_no}",
        f"Date: {fields.date}",
        "Rx:",
        *fields.rx_lines(),
    ]


def _render_prescription_image(fields: PrescriptionFields) -> Image.Image:
    img = Image.new("RGB", IMAGE_SIZE_PX, "white")
    draw = ImageDraw.Draw(img)

    header_font = _load_font(34)
    sub_font = _load_font(22)
    body_font = _load_font(24)
    rx_font = _load_font(26)

    draw.rectangle([0, 0, IMAGE_SIZE_PX[0], 160], fill=(220, 236, 242))
    draw.text((60, 35), fields.clinic_name, font=header_font, fill=(20, 60, 70))

    line_y = 95
    for line in fields.clinic_lines:
        draw.text((60, line_y), line, font=sub_font, fill=(40, 60, 60))
        line_y += 26

    draw.line([60, 170, IMAGE_SIZE_PX[0] - 60, 170], fill=(180, 180, 180), width=2)

    y = 200
    draw.text((60, y), f"Patient: {fields.patient}", font=body_font, fill=(20, 20, 20))
    draw.text((800, y), f"Date: {fields.date}", font=body_font, fill=(20, 20, 20))

    y += 45
    draw.text((60, y), f"Age: {fields.age}", font=body_font, fill=(20, 20, 20))
    draw.text((260, y), f"Gender: {fields.gender}", font=body_font, fill=(20, 20, 20))

    y += 45
    draw.text((60, y), f"Doctor: {fields.doctor}", font=body_font, fill=(20, 20, 20))
    draw.text((800, y), f"Reg No: {fields.reg_no}", font=body_font, fill=(20, 20, 20))

    y += 70
    draw.text((60, y), "Rx:", font=rx_font, fill=(20, 20, 20))

    y += 40
    for line in fields.rx_lines():
        draw.text((100, y), line, font=rx_font, fill=(20, 20, 20))
        y += 38

    draw.line([60, IMAGE_SIZE_PX[1] - 120, 400, IMAGE_SIZE_PX[1] - 120], fill=(80, 80, 80), width=2)
    draw.text((60, IMAGE_SIZE_PX[1] - 90), "Signature", font=sub_font, fill=(60, 60, 60))

    return img


def _apply_visual_splice(img: Image.Image, rng: random.Random) -> Image.Image:
    patched = img.copy()
    width, height = patched.size

    crop_x = int(width * 0.1)
    crop_y = int(height * 0.34)
    crop_w = int(width * 0.5)
    crop_h = int(height * 0.08)

    region = patched.crop((crop_x, crop_y, crop_x + crop_w, crop_y + crop_h))
    offset_x = int(width * 0.08)
    offset_y = int(height * 0.08)
    dest_x = min(width - crop_w - 10, crop_x + offset_x + rng.randint(-10, 10))
    dest_y = min(height - crop_h - 10, crop_y + offset_y + rng.randint(-10, 10))
    patched.paste(region, (dest_x, dest_y))

    return patched


def _create_pdf_from_image(
    image: Image.Image,
    pdf_path: Path,
    embedded_text_lines: Sequence[str] | None,
) -> None:
    pdf_path.parent.mkdir(parents=True, exist_ok=True)

    doc = fitz.open()
    page = doc.new_page(width=PAGE_SIZE_PT[0], height=PAGE_SIZE_PT[1])

    rect = fitz.Rect(0, 0, PAGE_SIZE_PT[0], PAGE_SIZE_PT[1])
    png_buffer = io.BytesIO()
    image.save(png_buffer, format="PNG")
    page.insert_image(rect, stream=png_buffer.getvalue())

    if embedded_text_lines:
        start_y = PAGE_SIZE_PT[1] - 120
        for line in embedded_text_lines:
            page.insert_text(
                (60, start_y),
                line,
                fontsize=9,
                color=(1, 1, 1),
            )
            start_y += 12

    doc.save(pdf_path)
    doc.close()


def _random_reg_no(rng: random.Random) -> str:
    return f"REG-{rng.randint(1000, 9999)}"


def _random_date(rng: random.Random) -> str:
    start = datetime(2025, 1, 1)
    delta_days = rng.randint(0, 600)
    return (start + timedelta(days=delta_days)).strftime("%Y-%m-%d")


def _generate_fields(rng: random.Random) -> PrescriptionFields:
    patient = f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}"
    doctor = f"Dr. {rng.choice(LAST_NAMES)}"
    age = rng.randint(18, 75)
    gender = rng.choice(["Male", "Female"])
    drug = rng.choice(DRUGS)
    dosage = rng.choice([5, 10, 20, 50, 100])
    unit = rng.choice(UNITS)
    frequency = rng.choice(FREQUENCIES)
    duration = rng.choice([3, 5, 7, 10, 14])
    quantity = rng.choice([6, 10, 14, 20, 30])

    clinic_name = rng.choice(CLINIC_NAMES)

    return PrescriptionFields(
        patient=patient,
        age=age,
        gender=gender,
        doctor=doctor,
        reg_no=_random_reg_no(rng),
        date=_random_date(rng),
        drug=drug,
        dosage=dosage,
        unit=unit,
        frequency=frequency,
        duration_days=duration,
        quantity=quantity,
        clinic_name=clinic_name,
        clinic_lines=list(CLINIC_LINES),
    )


def _apply_forgery(
    fields: PrescriptionFields,
    forgery_types: Sequence[str],
    rng: random.Random,
) -> PrescriptionFields:
    updated = deepcopy(fields)

    if "numeric_change" in forgery_types:
        updated.dosage = max(1, updated.dosage * rng.choice([2, 5, 10]))

    if "drug_name_change" in forgery_types:
        choices = [drug for drug in DRUGS if drug != updated.drug]
        updated.drug = rng.choice(choices) if choices else updated.drug

    if "date_change" in forgery_types:
        base_date = datetime.strptime(updated.date, "%Y-%m-%d")
        shift = rng.choice([-10, -7, 7, 14])
        updated.date = (base_date + timedelta(days=shift)).strftime("%Y-%m-%d")

    if "quantity_change" in forgery_types:
        updated.quantity = max(1, updated.quantity + rng.choice([5, 10, 15]))
        updated.duration_days = max(1, updated.duration_days + rng.choice([2, 3, 5]))

    return updated


def _choose_forgery_types(
    available: Sequence[str],
    rng: random.Random,
    max_types: int,
) -> List[str]:
    if not available:
        return []
    count = rng.randint(1, max_types)
    count = min(count, len(available))
    return rng.sample(list(available), count)


def _assign_splits(
    items: List[Dict[str, str]],
    train_ratio: float,
    val_ratio: float,
    rng: random.Random,
) -> None:
    rng.shuffle(items)
    total = len(items)
    train_count = int(total * train_ratio)
    val_count = int(total * val_ratio)

    for idx, item in enumerate(items):
        if idx < train_count:
            item["split"] = "train"
        elif idx < train_count + val_count:
            item["split"] = "val"
        else:
            item["split"] = "test"


def generate_dataset(
    output_dir: Path,
    total_samples: int,
    formats: Sequence[str],
    forgery_types: Sequence[str],
    max_forgery_types: int,
    split: Tuple[float, float, float],
    seed: int,
) -> None:
    rng = random.Random(seed)

    formats = list(formats)
    total_per_format = total_samples // len(formats)
    remainder = total_samples % len(formats)

    records: List[Dict[str, str]] = []
    sample_index = 0

    for fmt_index, fmt in enumerate(formats):
        count = total_per_format + (1 if fmt_index < remainder else 0)
        real_count = count // 2
        forged_count = count - real_count

        for _ in range(real_count):
            records.append({"label": "real", "format": fmt})
        for _ in range(forged_count):
            records.append({"label": "forged", "format": fmt})

    grouped: Dict[Tuple[str, str], List[Dict[str, str]]] = {}
    for record in records:
        key = (record["label"], record["format"])
        grouped.setdefault(key, []).append(record)

    for group in grouped.values():
        _assign_splits(group, split[0], split[1], rng)

    metadata_path = output_dir / "metadata.jsonl"
    metadata_path.parent.mkdir(parents=True, exist_ok=True)

    with metadata_path.open("w", encoding="utf-8") as meta_file:
        for record in records:
            sample_index += 1
            sample_id = f"pres_{sample_index:05d}"

            base_fields = _generate_fields(rng)

            label = record["label"]
            fmt = record["format"]
            split_name = record.get("split", "train")

            applied_forgery_types: List[str] = []
            visible_fields = base_fields
            embedded_fields = base_fields
            image = _render_prescription_image(base_fields)

            if label == "forged":
                applied_forgery_types = _choose_forgery_types(
                    forgery_types,
                    rng,
                    max_forgery_types,
                )
                visible_fields = _apply_forgery(base_fields, applied_forgery_types, rng)
                image = _render_prescription_image(visible_fields)

                if "visual_splice" in applied_forgery_types:
                    image = _apply_visual_splice(image, rng)

                embedded_fields = base_fields

            if fmt == "scanned":
                embedded_lines: List[str] | None = None
            else:
                embedded_lines = _compose_text_lines(embedded_fields)

            pdf_rel_path = Path(split_name) / label / fmt / f"{sample_id}.pdf"
            pdf_path = output_dir / pdf_rel_path

            _create_pdf_from_image(image, pdf_path, embedded_lines)

            visible_text = "\n".join(_compose_text_lines(visible_fields))
            embedded_text = "\n".join(embedded_lines) if embedded_lines else ""

            meta = {
                "id": sample_id,
                "file": str(pdf_rel_path.as_posix()),
                "label": label,
                "format": fmt,
                "split": split_name,
                "forgery_types": applied_forgery_types,
                "visible_text": visible_text,
                "embedded_text": embedded_text,
            }
            meta_file.write(json.dumps(meta) + "\n")

    summary = {
        "total": len(records),
        "formats": formats,
        "output_dir": str(output_dir),
    }
    print(json.dumps(summary, indent=2))


def _parse_split(value: str) -> Tuple[float, float, float]:
    parts = value.split("/")
    if len(parts) != 3:
        raise argparse.ArgumentTypeError("Split must be in the form 80/10/10")
    numbers = [int(part) for part in parts]
    total = sum(numbers)
    if total <= 0:
        raise argparse.ArgumentTypeError("Split values must be positive")
    return (numbers[0] / total, numbers[1] / total, numbers[2] / total)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic prescription PDFs.")
    parser.add_argument("--output-dir", default="data/prescription_dataset", help="Output folder")
    parser.add_argument("--total", type=int, default=1000, help="Total PDF samples")
    parser.add_argument(
        "--formats",
        default="digital,scanned",
        help="Comma-separated formats: digital, scanned",
    )
    parser.add_argument(
        "--forgery-types",
        default=",".join(DEFAULT_FORGERY_TYPES),
        help="Comma-separated forgery types",
    )
    parser.add_argument("--max-forgery-types", type=int, default=2)
    parser.add_argument("--split", type=_parse_split, default="80/10/10")
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    formats = [item.strip() for item in args.formats.split(",") if item.strip()]
    forgery_types = [item.strip() for item in args.forgery_types.split(",") if item.strip()]

    generate_dataset(
        output_dir=Path(args.output_dir),
        total_samples=args.total,
        formats=formats,
        forgery_types=forgery_types,
        max_forgery_types=args.max_forgery_types,
        split=args.split,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
