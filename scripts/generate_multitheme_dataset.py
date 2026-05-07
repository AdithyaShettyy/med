"""Generate a multi-theme synthetic document dataset for MedForge.

Outputs PDFs, PNG previews, and metadata.jsonl with theme + format labels.
"""

from __future__ import annotations

import argparse
import io
import json
import random
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

try:
    import fitz  # PyMuPDF
except Exception as exc:  # pragma: no cover
    raise SystemExit("PyMuPDF (fitz) is required in the active environment.") from exc

try:
    from PIL import (
        Image,
        ImageChops,
        ImageDraw,
        ImageEnhance,
        ImageFilter,
        ImageFont,
    )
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
    "ink_mismatch",
]

THEME_CHOICES = [
    "hospital_prescription",
    "clinic_handwritten",
    "pharmacy_receipt",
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

DIAGNOSES = [
    "acute bronchitis",
    "viral fever",
    "mild gastritis",
    "seasonal allergy",
    "muscle strain",
]

DEPARTMENTS = [
    "General Medicine",
    "Internal Medicine",
    "Family Practice",
    "Pulmonology",
    "Gastroenterology",
]

SYMPTOMS = [
    "cough and fatigue",
    "low-grade fever",
    "headache and body ache",
    "abdominal discomfort",
    "sore throat",
]

ALLERGIES = [
    "None",
    "Penicillin",
    "Sulfa drugs",
    "Aspirin",
]

NOTES = [
    "Increase fluids and rest.",
    "Avoid spicy and oily food.",
    "Complete the full course of medication.",
    "Return if symptoms persist.",
]

INSTRUCTIONS = [
    "rest and hydrate",
    "avoid spicy food",
    "continue for 5 days",
    "return if symptoms persist",
]

PHARMACY_NAMES = [
    "MediMart Pharmacy",
    "CityRx",
    "CarePlus Pharmacy",
    "GoodHealth Chemist",
]

PAYMENT_MODES = ["Cash", "Card", "UPI"]


@dataclass
class RxItem:
    drug: str
    dosage: int
    unit: str
    frequency: str
    duration_days: int
    quantity: int


@dataclass
class HospitalFields:
    patient: str
    patient_id: str
    age: int
    gender: str
    doctor: str
    department: str
    reg_no: str
    date: str
    diagnosis: str
    symptoms: str
    blood_pressure: str
    temperature_c: float
    pulse_bpm: int
    allergies: str
    notes: str
    followup_days: int
    license_no: str
    clinic_name: str
    clinic_lines: List[str]
    medications: List[RxItem]

    def rx_lines(self) -> List[str]:
        lines = []
        for idx, item in enumerate(self.medications, start=1):
            lines.append(
                f"{idx}. {item.drug} {item.dosage}{item.unit} - {item.frequency} "
                f"- {item.duration_days} days - Qty {item.quantity}"
            )
        return lines


@dataclass
class ClinicHandwrittenFields:
    patient: str
    age: int
    gender: str
    doctor: str
    date: str
    diagnosis: str
    drug: str
    dosage: int
    unit: str
    quantity: int
    instructions: str
    followup_days: int
    clinic_name: str

    def note_lines(self) -> List[str]:
        return [
            f"Pt: {self.patient} ({self.age}/{self.gender[0]})",
            f"Dx: {self.diagnosis}",
            f"Rx: {self.drug} {self.dosage}{self.unit} x {self.quantity}",
            f"Sig: {self.instructions}",
            f"Follow-up in {self.followup_days} days",
            f"Dr. {self.doctor}",
        ]


@dataclass
class ReceiptItem:
    name: str
    qty: int
    price: float

    @property
    def total(self) -> float:
        return float(self.qty * self.price)


@dataclass
class PharmacyReceiptFields:
    store_name: str
    receipt_no: str
    date: str
    patient: str
    pharmacist: str
    payment_mode: str
    items: List[ReceiptItem]

    @property
    def subtotal(self) -> float:
        return float(sum(item.total for item in self.items))

    @property
    def tax(self) -> float:
        return float(self.subtotal * 0.05)

    @property
    def total(self) -> float:
        return float(self.subtotal + self.tax)


def _load_font(size: int, prefer_hand: bool = False, prefer_mono: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    if prefer_hand:
        candidates = [
            "Noteworthy.ttc",
            "MarkerFelt.ttc",
            "SegoePrint.ttf",
            "BradleyHandITC.ttf",
            "ComicSansMS.ttf",
        ]
    elif prefer_mono:
        candidates = [
            "Menlo.ttc",
            "DejaVuSansMono.ttf",
            "Courier New.ttf",
            "Courier.ttf",
        ]
    else:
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


def _random_reg_no(rng: random.Random) -> str:
    return f"REG-{rng.randint(1000, 9999)}"


def _random_date(rng: random.Random) -> str:
    start = datetime(2025, 1, 1)
    delta_days = rng.randint(0, 600)
    return (start + timedelta(days=delta_days)).strftime("%Y-%m-%d")


def _generate_hospital_fields(rng: random.Random) -> HospitalFields:
    patient = f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}"
    doctor = f"{rng.choice(LAST_NAMES)}"
    med_count = rng.randint(2, 4)
    med_drugs = rng.sample(DRUGS, k=med_count)
    medications: List[RxItem] = []
    for drug in med_drugs:
        medications.append(
            RxItem(
                drug=drug,
                dosage=rng.choice([5, 10, 20, 50, 100]),
                unit=rng.choice(UNITS),
                frequency=rng.choice(FREQUENCIES),
                duration_days=rng.choice([3, 5, 7, 10, 14]),
                quantity=rng.choice([6, 10, 14, 20, 30]),
            )
        )
    return HospitalFields(
        patient=patient,
        patient_id=f"PID-{rng.randint(10000, 99999)}",
        age=rng.randint(18, 75),
        gender=rng.choice(["Male", "Female"]),
        doctor=doctor,
        department=rng.choice(DEPARTMENTS),
        reg_no=_random_reg_no(rng),
        date=_random_date(rng),
        diagnosis=rng.choice(DIAGNOSES),
        symptoms=rng.choice(SYMPTOMS),
        blood_pressure=f"{rng.randint(100, 140)}/{rng.randint(60, 90)} mmHg",
        temperature_c=round(rng.uniform(36.4, 38.4), 1),
        pulse_bpm=rng.randint(60, 110),
        allergies=rng.choice(ALLERGIES),
        notes=rng.choice(NOTES),
        followup_days=rng.choice([5, 7, 10, 14, 30]),
        license_no=f"MED-{rng.randint(10000, 99999)}",
        clinic_name=rng.choice(CLINIC_NAMES),
        clinic_lines=list(CLINIC_LINES),
        medications=medications,
    )


def _generate_handwritten_fields(rng: random.Random) -> ClinicHandwrittenFields:
    patient = f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}"
    doctor = f"{rng.choice(LAST_NAMES)}"
    return ClinicHandwrittenFields(
        patient=patient,
        age=rng.randint(18, 75),
        gender=rng.choice(["Male", "Female"]),
        doctor=doctor,
        date=_random_date(rng),
        diagnosis=rng.choice(DIAGNOSES),
        drug=rng.choice(DRUGS),
        dosage=rng.choice([5, 10, 20, 50]),
        unit=rng.choice(UNITS),
        quantity=rng.choice([6, 10, 14, 20]),
        instructions=rng.choice(INSTRUCTIONS),
        followup_days=rng.choice([5, 7, 10, 14]),
        clinic_name=rng.choice(CLINIC_NAMES),
    )


def _generate_receipt_fields(rng: random.Random) -> PharmacyReceiptFields:
    patient = f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}"
    pharmacist = f"{rng.choice(LAST_NAMES)}"
    items: List[ReceiptItem] = []
    for _ in range(rng.randint(3, 6)):
        items.append(
            ReceiptItem(
                name=rng.choice(DRUGS),
                qty=rng.randint(1, 4),
                price=float(rng.choice([45, 60, 75, 90, 120])),
            )
        )

    return PharmacyReceiptFields(
        store_name=rng.choice(PHARMACY_NAMES),
        receipt_no=f"RX-{rng.randint(10000, 99999)}",
        date=_random_date(rng),
        patient=patient,
        pharmacist=pharmacist,
        payment_mode=rng.choice(PAYMENT_MODES),
        items=items,
    )


def _compose_lines(fields: object, theme: str) -> List[str]:
    if theme == "hospital_prescription":
        assert isinstance(fields, HospitalFields)
        return [
            "Medical Prescription Certificate",
            f"Clinic: {fields.clinic_name}",
            f"License: {fields.license_no}",
            f"Patient ID: {fields.patient_id}",
            f"Patient: {fields.patient}",
            f"Age: {fields.age}",
            f"Gender: {fields.gender}",
            f"Department: {fields.department}",
            f"Doctor: Dr. {fields.doctor}",
            f"Reg No: {fields.reg_no}",
            f"Date: {fields.date}",
            f"Diagnosis: {fields.diagnosis}",
            f"Symptoms: {fields.symptoms}",
            f"Vitals: BP {fields.blood_pressure}, Temp {fields.temperature_c} C, Pulse {fields.pulse_bpm}",
            f"Allergies: {fields.allergies}",
            "Rx:",
            *fields.rx_lines(),
            f"Notes: {fields.notes}",
            f"Follow-up: {fields.followup_days} days",
        ]
    if theme == "clinic_handwritten":
        assert isinstance(fields, ClinicHandwrittenFields)
        return fields.note_lines()
    assert isinstance(fields, PharmacyReceiptFields)
    lines = [
        f"Store: {fields.store_name}",
        f"Receipt: {fields.receipt_no}",
        f"Date: {fields.date}",
        f"Patient: {fields.patient}",
        "Items:",
    ]
    for item in fields.items:
        lines.append(f"{item.name} x{item.qty} @ {item.price:.2f}")
    lines.extend(
        [
            f"Subtotal: {fields.subtotal:.2f}",
            f"Tax: {fields.tax:.2f}",
            f"Total: {fields.total:.2f}",
            f"Paid via {fields.payment_mode}",
            f"Pharmacist: {fields.pharmacist}",
        ]
    )
    return lines


def _render_hospital(fields: HospitalFields) -> Image.Image:
    img = Image.new("RGB", IMAGE_SIZE_PX, "white")
    draw = ImageDraw.Draw(img)

    width, height = IMAGE_SIZE_PX
    margin = 40

    header_font = _load_font(38)
    title_font = _load_font(26)
    section_font = _load_font(22)
    body_font = _load_font(20)
    small_font = _load_font(18)

    draw.rectangle(
        [margin, margin, width - margin, height - margin],
        outline=(60, 60, 60),
        width=3,
    )

    header_h = 170
    draw.rectangle(
        [margin, margin, width - margin, margin + header_h],
        fill=(220, 236, 242),
    )

    cross_x = margin + 30
    cross_y = margin + 40
    draw.rectangle([cross_x + 18, cross_y, cross_x + 42, cross_y + 60], fill=(170, 30, 30))
    draw.rectangle([cross_x, cross_y + 18, cross_x + 60, cross_y + 42], fill=(170, 30, 30))

    draw.text((cross_x + 90, margin + 30), fields.clinic_name, font=header_font, fill=(20, 60, 70))
    draw.text(
        (cross_x + 90, margin + 82),
        "Medical Prescription Certificate",
        font=title_font,
        fill=(20, 60, 70),
    )

    contact_x = width - margin - 320
    contact_y = margin + 30
    for line in fields.clinic_lines:
        draw.text((contact_x, contact_y), line, font=small_font, fill=(40, 60, 60))
        contact_y += 22
    draw.text((contact_x, contact_y + 2), f"License: {fields.license_no}", font=small_font, fill=(40, 60, 60))

    section_x = margin + 20
    section_w = width - (margin * 2) - 40

    def draw_section(title: str, top: int, height_px: int) -> None:
        draw.rectangle([section_x, top, section_x + section_w, top + height_px], outline=(120, 120, 120), width=2)
        draw.text((section_x + 12, top + 8), title, font=section_font, fill=(30, 30, 30))

    y = margin + header_h + 20
    patient_h = 210
    draw_section("Patient Information", y, patient_h)

    left_x = section_x + 16
    right_x = section_x + section_w // 2 + 10
    row_y = y + 50
    draw.text((left_x, row_y), f"Patient ID: {fields.patient_id}", font=body_font, fill=(20, 20, 20))
    draw.text((right_x, row_y), f"Date: {fields.date}", font=body_font, fill=(20, 20, 20))
    row_y += 36
    draw.text((left_x, row_y), f"Patient: {fields.patient}", font=body_font, fill=(20, 20, 20))
    draw.text((right_x, row_y), f"Department: {fields.department}", font=body_font, fill=(20, 20, 20))
    row_y += 36
    draw.text((left_x, row_y), f"Age/Gender: {fields.age} / {fields.gender}", font=body_font, fill=(20, 20, 20))
    draw.text((right_x, row_y), f"Reg No: {fields.reg_no}", font=body_font, fill=(20, 20, 20))
    row_y += 36
    draw.text((left_x, row_y), f"Doctor: Dr. {fields.doctor}", font=body_font, fill=(20, 20, 20))
    draw.text((right_x, row_y), f"Contact: {fields.clinic_lines[0]}", font=body_font, fill=(20, 20, 20))

    y += patient_h + 15
    clinical_h = 200
    draw_section("Clinical Details", y, clinical_h)

    row_y = y + 50
    draw.text((left_x, row_y), f"Diagnosis: {fields.diagnosis}", font=body_font, fill=(20, 20, 20))
    row_y += 34
    draw.text((left_x, row_y), f"Symptoms: {fields.symptoms}", font=body_font, fill=(20, 20, 20))
    row_y += 34
    draw.text(
        (left_x, row_y),
        f"Vitals: BP {fields.blood_pressure}, Temp {fields.temperature_c} C, Pulse {fields.pulse_bpm}",
        font=body_font,
        fill=(20, 20, 20),
    )
    row_y += 34
    draw.text((left_x, row_y), f"Allergies: {fields.allergies}", font=body_font, fill=(20, 20, 20))

    y += clinical_h + 15
    rx_h = 520
    draw_section("Prescribed Medicines", y, rx_h)

    table_x = section_x + 10
    table_y = y + 48
    col_widths = [60, 360, 110, 170, 150, 90]
    col_x = [table_x]
    for width_px in col_widths:
        col_x.append(col_x[-1] + width_px)

    row_count = max(6, len(fields.medications))
    row_h = 60
    max_table_h = rx_h - 70
    total_rows = row_count + 1
    if row_h * total_rows > max_table_h:
        row_h = max(40, max_table_h // total_rows)

    table_h = row_h * total_rows
    table_bottom = table_y + table_h

    draw.rectangle([table_x, table_y, col_x[-1], table_bottom], outline=(140, 140, 140), width=2)
    for x in col_x[1:-1]:
        draw.line([x, table_y, x, table_bottom], fill=(160, 160, 160), width=1)

    for r in range(total_rows + 1):
        y_line = table_y + r * row_h
        draw.line([table_x, y_line, col_x[-1], y_line], fill=(200, 200, 200), width=1)

    headers = ["No", "Medicine", "Dose", "Frequency", "Duration", "Qty"]
    header_y = table_y + 10
    for idx, title in enumerate(headers):
        draw.text((col_x[idx] + 8, header_y), title, font=small_font, fill=(30, 30, 30))

    for idx in range(row_count):
        row_y = table_y + row_h * (idx + 1) + 10
        if idx < len(fields.medications):
            item = fields.medications[idx]
            row_values = [
                str(idx + 1),
                item.drug,
                f"{item.dosage}{item.unit}",
                item.frequency,
                f"{item.duration_days} days",
                str(item.quantity),
            ]
        else:
            row_values = ["", "", "", "", "", ""]

        for col_idx, value in enumerate(row_values):
            draw.text((col_x[col_idx] + 8, row_y), value, font=small_font, fill=(20, 20, 20))

    y += rx_h + 15
    notes_h = 190
    draw_section("Advice and Follow-up", y, notes_h)
    row_y = y + 50
    draw.text((left_x, row_y), f"Notes: {fields.notes}", font=body_font, fill=(20, 20, 20))
    row_y += 36
    draw.text((left_x, row_y), f"Follow-up: {fields.followup_days} days", font=body_font, fill=(20, 20, 20))
    row_y += 36
    draw.text((left_x, row_y), "Dispense generics if available.", font=body_font, fill=(20, 20, 20))

    footer_y = height - margin - 120
    draw.line([section_x + 20, footer_y, section_x + 320, footer_y], fill=(80, 80, 80), width=2)
    draw.text((section_x + 20, footer_y + 12), "Physician Signature", font=small_font, fill=(60, 60, 60))

    stamp_x = width - margin - 220
    stamp_y = footer_y - 30
    draw.ellipse([stamp_x, stamp_y, stamp_x + 140, stamp_y + 140], outline=(170, 30, 30), width=3)
    draw.text((stamp_x + 18, stamp_y + 50), "HOSPITAL", font=small_font, fill=(170, 30, 30))
    draw.text((stamp_x + 32, stamp_y + 72), "SEAL", font=small_font, fill=(170, 30, 30))

    draw.text((section_x + 20, height - margin - 40), "Digitally generated prescription", font=small_font, fill=(80, 80, 80))

    return img


def _render_handwritten(fields: ClinicHandwrittenFields, rng: random.Random) -> Image.Image:
    img = Image.new("RGB", IMAGE_SIZE_PX, (248, 246, 240))
    draw = ImageDraw.Draw(img)

    title_font = _load_font(30, prefer_hand=True)
    body_font = _load_font(26, prefer_hand=True)

    for y in range(160, IMAGE_SIZE_PX[1], 60):
        draw.line([80, y, IMAGE_SIZE_PX[0] - 80, y], fill=(225, 225, 225), width=1)

    draw.text((80, 70), fields.clinic_name, font=title_font, fill=(60, 60, 60))
    draw.text((80, 110), f"Date: {fields.date}", font=body_font, fill=(70, 70, 70))

    y = 200
    for line in fields.note_lines():
        x = 90 + rng.randint(-8, 8)
        draw.text((x, y), line, font=body_font, fill=(40, 40, 40))
        y += 60 + rng.randint(-6, 6)

    # Signature scribble
    sig_y = IMAGE_SIZE_PX[1] - 180
    points = [(820, sig_y), (880, sig_y - 20), (940, sig_y + 10), (1000, sig_y - 5)]
    draw.line(points, fill=(30, 30, 30), width=3)

    return img


def _render_receipt(fields: PharmacyReceiptFields, rng: random.Random) -> Image.Image:
    img = Image.new("RGB", IMAGE_SIZE_PX, "white")
    draw = ImageDraw.Draw(img)

    title_font = _load_font(30, prefer_mono=True)
    body_font = _load_font(24, prefer_mono=True)

    draw.rectangle([0, 0, IMAGE_SIZE_PX[0], 140], fill=(245, 245, 245))
    draw.text((60, 30), fields.store_name, font=title_font, fill=(30, 30, 30))
    draw.text((60, 80), f"Receipt {fields.receipt_no}", font=body_font, fill=(30, 30, 30))

    y = 170
    draw.text((60, y), f"Date: {fields.date}", font=body_font, fill=(20, 20, 20))
    y += 40
    draw.text((60, y), f"Patient: {fields.patient}", font=body_font, fill=(20, 20, 20))
    y += 50
    draw.text((60, y), "ITEMS", font=body_font, fill=(20, 20, 20))
    y += 40

    for item in fields.items:
        line = f"{item.name:<14} x{item.qty:<2} {item.price:>6.2f}"
        draw.text((60 + rng.randint(-4, 4), y), line, font=body_font, fill=(20, 20, 20))
        y += 36

    y += 10
    draw.line([60, y, IMAGE_SIZE_PX[0] - 60, y], fill=(200, 200, 200), width=2)
    y += 30
    draw.text((60, y), f"Subtotal: {fields.subtotal:.2f}", font=body_font, fill=(20, 20, 20))
    y += 36
    draw.text((60, y), f"Tax (5%): {fields.tax:.2f}", font=body_font, fill=(20, 20, 20))
    y += 36
    draw.text((60, y), f"Total: {fields.total:.2f}", font=body_font, fill=(20, 20, 20))
    y += 50
    draw.text((60, y), f"Paid via {fields.payment_mode}", font=body_font, fill=(20, 20, 20))
    y += 36
    draw.text((60, y), f"Pharmacist: {fields.pharmacist}", font=body_font, fill=(20, 20, 20))

    return img


def _apply_visual_splice(
    img: Image.Image,
    rng: random.Random,
    visible: bool = False,
) -> Image.Image:
    patched = img.copy()
    width, height = patched.size

    crop_x = int(width * 0.12)
    crop_y = int(height * 0.3)
    crop_w = int(width * (0.6 if visible else 0.45))
    crop_h = int(height * (0.1 if visible else 0.08))

    region = patched.crop((crop_x, crop_y, crop_x + crop_w, crop_y + crop_h))
    offset_x = int(width * 0.08)
    offset_y = int(height * 0.08)
    dest_x = min(width - crop_w - 10, crop_x + offset_x + rng.randint(-12, 12))
    dest_y = min(height - crop_h - 10, crop_y + offset_y + rng.randint(-12, 12))
    patched.paste(region, (dest_x, dest_y))

    if visible:
        draw = ImageDraw.Draw(patched)
        draw.rectangle(
            [dest_x, dest_y, dest_x + crop_w, dest_y + crop_h],
            outline=(180, 30, 30),
            width=3,
        )

    return patched


def _apply_ink_mismatch(
    img: Image.Image,
    rng: random.Random,
    visible: bool = False,
) -> Image.Image:
    patched = img.copy()
    draw = ImageDraw.Draw(patched)
    font_size = 34 if visible else 24
    font = _load_font(font_size, prefer_hand=True)
    x = rng.randint(120, 260)
    y = rng.randint(520, 820)
    color = (200, 0, 0) if visible else (20, 60, 120)
    draw.text((x, y), "ADD 5 tablets", font=font, fill=color)
    if visible:
        draw.text((x + 10, y + 38), "(URGENT)", font=font, fill=color)
    return patched


def _apply_scan_effects(img: Image.Image, rng: random.Random) -> Image.Image:
    gray = img.convert("L")
    contrast = ImageEnhance.Contrast(gray).enhance(rng.uniform(0.9, 1.2))
    brightness = ImageEnhance.Brightness(contrast).enhance(rng.uniform(0.95, 1.05))
    noise = Image.effect_noise(img.size, rng.uniform(4, 12))
    noisy = ImageChops.add(brightness, noise, scale=2.0)
    blurred = noisy.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.4, 1.2)))

    angle = rng.uniform(-1.5, 1.5)
    rotated = blurred.rotate(angle, resample=Image.BICUBIC, expand=True, fillcolor=255)
    rotated_w, rotated_h = rotated.size
    left = max(0, (rotated_w - img.size[0]) // 2)
    top = max(0, (rotated_h - img.size[1]) // 2)
    cropped = rotated.crop((left, top, left + img.size[0], top + img.size[1]))

    return cropped.convert("RGB")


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


def _apply_forgery(fields: object, forgery_types: Sequence[str], rng: random.Random) -> object:
    updated = deepcopy(fields)

    if isinstance(updated, HospitalFields):
        target = rng.choice(updated.medications) if updated.medications else None
        if target is not None:
            if "numeric_change" in forgery_types:
                target.dosage = max(1, target.dosage * rng.choice([2, 5, 10]))
            if "drug_name_change" in forgery_types:
                choices = [drug for drug in DRUGS if drug != target.drug]
                target.drug = rng.choice(choices) if choices else target.drug
            if "quantity_change" in forgery_types:
                target.quantity = max(1, target.quantity + rng.choice([5, 10, 15]))
                target.duration_days = max(1, target.duration_days + rng.choice([2, 3, 5]))
        if "date_change" in forgery_types:
            base_date = datetime.strptime(updated.date, "%Y-%m-%d")
            updated.date = (base_date + timedelta(days=rng.choice([-7, 7, 14]))).strftime("%Y-%m-%d")

    elif isinstance(updated, ClinicHandwrittenFields):
        if "numeric_change" in forgery_types:
            updated.dosage = max(1, updated.dosage * rng.choice([2, 3, 4]))
        if "drug_name_change" in forgery_types:
            choices = [drug for drug in DRUGS if drug != updated.drug]
            updated.drug = rng.choice(choices) if choices else updated.drug
        if "date_change" in forgery_types:
            base_date = datetime.strptime(updated.date, "%Y-%m-%d")
            updated.date = (base_date + timedelta(days=rng.choice([-5, 5, 10]))).strftime("%Y-%m-%d")
        if "quantity_change" in forgery_types:
            updated.quantity = max(1, updated.quantity + rng.choice([2, 4]))

    elif isinstance(updated, PharmacyReceiptFields):
        if "quantity_change" in forgery_types and updated.items:
            target = rng.choice(updated.items)
            target.qty = max(1, target.qty + rng.choice([1, 2]))
        if "drug_name_change" in forgery_types and updated.items:
            target = rng.choice(updated.items)
            choices = [drug for drug in DRUGS if drug != target.name]
            target.name = rng.choice(choices) if choices else target.name
        if "numeric_change" in forgery_types:
            if updated.items:
                target = rng.choice(updated.items)
                target.price = float(target.price + rng.choice([10, 20, 30]))
        if "date_change" in forgery_types:
            base_date = datetime.strptime(updated.date, "%Y-%m-%d")
            updated.date = (base_date + timedelta(days=rng.choice([-3, 3, 7]))).strftime("%Y-%m-%d")

    return updated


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


def _render_theme_image(theme: str, fields: object, rng: random.Random) -> Image.Image:
    if theme == "hospital_prescription":
        assert isinstance(fields, HospitalFields)
        return _render_hospital(fields)
    if theme == "clinic_handwritten":
        assert isinstance(fields, ClinicHandwrittenFields)
        return _render_handwritten(fields, rng)
    assert isinstance(fields, PharmacyReceiptFields)
    return _render_receipt(fields, rng)


def _generate_fields_for_theme(theme: str, rng: random.Random) -> object:
    if theme == "hospital_prescription":
        return _generate_hospital_fields(rng)
    if theme == "clinic_handwritten":
        return _generate_handwritten_fields(rng)
    if theme == "pharmacy_receipt":
        return _generate_receipt_fields(rng)
    raise ValueError(f"Unsupported theme: {theme}")


def _make_preview_grid(image_paths: List[Path], output_path: Path, tile_size: Tuple[int, int]) -> None:
    if not image_paths:
        return

    cols = 4
    rows = max(1, (len(image_paths) + cols - 1) // cols)
    grid = Image.new("RGB", (tile_size[0] * cols, tile_size[1] * rows), (245, 245, 245))

    for idx, img_path in enumerate(image_paths):
        try:
            img = Image.open(img_path).convert("RGB")
        except Exception:
            continue
        img = img.resize(tile_size)
        x = (idx % cols) * tile_size[0]
        y = (idx // cols) * tile_size[1]
        grid.paste(img, (x, y))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    grid.save(output_path, format="PNG")


def generate_dataset(
    output_dir: Path,
    total_samples: int,
    formats: Sequence[str],
    themes: Sequence[str],
    forgery_types: Sequence[str],
    max_forgery_types: int,
    split: Tuple[float, float, float],
    seed: int,
    preview_count: int,
    force_all_forgery_types: bool,
    visible_forgeries: bool,
) -> None:
    rng = random.Random(seed)

    formats = list(formats)
    themes = list(themes)

    combos = [(theme, fmt) for theme in themes for fmt in formats]
    total_per_combo = total_samples // len(combos)
    remainder = total_samples % len(combos)

    records: List[Dict[str, str]] = []
    sample_index = 0

    for combo_index, (theme, fmt) in enumerate(combos):
        count = total_per_combo + (1 if combo_index < remainder else 0)
        real_count = count // 2
        forged_count = count - real_count
        for _ in range(real_count):
            records.append({"label": "real", "format": fmt, "theme": theme})
        for _ in range(forged_count):
            records.append({"label": "forged", "format": fmt, "theme": theme})

    grouped: Dict[Tuple[str, str, str], List[Dict[str, str]]] = {}
    for record in records:
        key = (record["label"], record["format"], record["theme"])
        grouped.setdefault(key, []).append(record)

    for group in grouped.values():
        _assign_splits(group, split[0], split[1], rng)

    metadata_path = output_dir / "metadata.jsonl"
    metadata_path.parent.mkdir(parents=True, exist_ok=True)

    preview_images: List[Path] = []

    with metadata_path.open("w", encoding="utf-8") as meta_file:
        for record in records:
            sample_index += 1
            sample_id = f"doc_{sample_index:05d}"

            label = record["label"]
            fmt = record["format"]
            theme = record["theme"]
            split_name = record.get("split", "train")

            base_fields = _generate_fields_for_theme(theme, rng)
            visible_fields = base_fields
            embedded_fields = base_fields
            applied_forgery_types: List[str] = []

            if label == "forged":
                if force_all_forgery_types:
                    applied_forgery_types = list(dict.fromkeys(forgery_types))
                else:
                    applied_forgery_types = _choose_forgery_types(
                        forgery_types,
                        rng,
                        max_forgery_types,
                    )
                visible_fields = _apply_forgery(base_fields, applied_forgery_types, rng)

            image = _render_theme_image(theme, visible_fields, rng)

            if "visual_splice" in applied_forgery_types:
                image = _apply_visual_splice(image, rng, visible=visible_forgeries)
            if "ink_mismatch" in applied_forgery_types:
                image = _apply_ink_mismatch(image, rng, visible=visible_forgeries)

            if fmt == "scanned":
                image = _apply_scan_effects(image, rng)
                embedded_lines: List[str] | None = None
            else:
                embedded_lines = _compose_lines(embedded_fields, theme)

            pdf_rel_path = Path(split_name) / label / fmt / theme / f"{sample_id}.pdf"
            pdf_path = output_dir / pdf_rel_path

            img_rel_path = Path(split_name) / label / fmt / theme / "images" / f"{sample_id}.png"
            img_path = output_dir / img_rel_path
            img_path.parent.mkdir(parents=True, exist_ok=True)
            image.save(img_path, format="PNG")

            _create_pdf_from_image(image, pdf_path, embedded_lines)

            visible_text = "\n".join(_compose_lines(visible_fields, theme))
            embedded_text = "\n".join(embedded_lines) if embedded_lines else ""

            meta = {
                "id": sample_id,
                "file": str(pdf_rel_path.as_posix()),
                "image_file": str(img_rel_path.as_posix()),
                "label": label,
                "format": fmt,
                "theme": theme,
                "split": split_name,
                "forgery_types": applied_forgery_types,
                "visible_text": visible_text,
                "embedded_text": embedded_text,
            }
            meta_file.write(json.dumps(meta) + "\n")

            if len(preview_images) < preview_count:
                preview_images.append(img_path)

    preview_path = output_dir / "preview_grid.png"
    _make_preview_grid(preview_images, preview_path, tile_size=(310, 440))

    summary = {
        "total": len(records),
        "formats": formats,
        "themes": themes,
        "output_dir": str(output_dir),
        "preview_grid": str(preview_path),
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
    parser = argparse.ArgumentParser(description="Generate multi-theme synthetic documents.")
    parser.add_argument(
        "--output-dir",
        default="data/prescription_dataset_multitheme",
        help="Output folder",
    )
    parser.add_argument("--total", type=int, default=900, help="Total samples")
    parser.add_argument(
        "--formats",
        default="digital,scanned",
        help="Comma-separated formats: digital, scanned",
    )
    parser.add_argument(
        "--themes",
        default=",".join(THEME_CHOICES),
        help="Comma-separated themes",
    )
    parser.add_argument(
        "--forgery-types",
        default=",".join(DEFAULT_FORGERY_TYPES),
        help="Comma-separated forgery types",
    )
    parser.add_argument("--max-forgery-types", type=int, default=2)
    parser.add_argument(
        "--force-all-forgery-types",
        action="store_true",
        help="Apply every listed forgery type to forged samples",
    )
    parser.add_argument(
        "--visible-forgeries",
        action="store_true",
        help="Make visual forgeries more obvious",
    )
    parser.add_argument("--split", type=_parse_split, default="80/10/10")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--preview-count", type=int, default=12)

    args = parser.parse_args()

    formats = [item.strip() for item in args.formats.split(",") if item.strip()]
    themes = [item.strip() for item in args.themes.split(",") if item.strip()]
    forgery_types = [item.strip() for item in args.forgery_types.split(",") if item.strip()]

    generate_dataset(
        output_dir=Path(args.output_dir),
        total_samples=args.total,
        formats=formats,
        themes=themes,
        forgery_types=forgery_types,
        max_forgery_types=args.max_forgery_types,
        split=args.split,
        seed=args.seed,
        preview_count=args.preview_count,
        force_all_forgery_types=args.force_all_forgery_types,
        visible_forgeries=args.visible_forgeries,
    )


if __name__ == "__main__":
    main()
