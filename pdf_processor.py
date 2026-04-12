"""
🔍 PDF Processing Module for MedForge
Handles both digital and scanned PDFs for prescription tampering detection
"""

import fitz  # PyMuPDF
from PIL import Image
import io
import os
from datetime import datetime
from typing import Dict, List, Tuple, Optional


# ====== 1. DETECT PDF TYPE ======

def is_scanned_pdf(doc) -> bool:
    """
    Determine if a PDF is scanned (image-based) or digital (text-based).
    
    Strategy:
    - Iterate through first few pages
    - Check if any page contains extractable text
    - If text exists → Digital PDF (return False)
    - If no text → Scanned PDF (return True)
    
    Args:
        doc: PyMuPDF document object (fitz.Document)
    
    Returns:
        True if scanned (no selectable text), False if digital (has text)
    """
    try:
        # Check first 5 pages (or less if document has fewer)
        max_pages_to_check = min(5, len(doc))
        
        for page_num in range(max_pages_to_check):
            page = doc[page_num]
            text = page.get_text("text").strip()
            
            # If any page has meaningful text, it's a digital PDF
            if len(text) > 50:  # Threshold to avoid noise
                return False
        
        # No significant text found → scanned PDF
        return True
    
    except Exception as e:
        print(f"⚠️  Error detecting PDF type: {str(e)}")
        return None


# ====== 2. METADATA EXTRACTION ======

def extract_pdf_metadata(doc) -> Dict:
    """
    Extract metadata from PDF document.
    
    Extracts:
    - creator: Software that created the PDF
    - producer: Software that produced/converted the PDF
    - creationDate: Original creation date
    - modDate: Last modification date
    
    Args:
        doc: PyMuPDF document object (fitz.Document)
    
    Returns:
        Dictionary with metadata:
        {
            "creator": str or None,
            "producer": str or None,
            "creation_date": str or None,
            "modification_date": str or None,
            "file_size_bytes": int,
            "num_pages": int
        }
    """
    try:
        metadata = doc.metadata
        
        # Helper function to parse PDF date format
        def parse_pdf_date(date_str):
            """Parse PDF date format (D:YYYYMMDDHHmmSS) to readable format"""
            if not date_str:
                return None
            try:
                # PDF dates start with 'D:'
                if isinstance(date_str, str) and date_str.startswith('D:'):
                    # Extract just the date/time part
                    date_part = date_str[2:14]  # D:YYYYMMDDHHmm
                    if len(date_part) >= 8:
                        year = date_part[0:4]
                        month = date_part[4:6]
                        day = date_part[6:8]
                        hour = date_part[8:10] if len(date_part) >= 10 else "00"
                        minute = date_part[10:12] if len(date_part) >= 12 else "00"
                        return f"{year}-{month}-{day} {hour}:{minute}"
                elif isinstance(date_str, bytes):
                    # Handle bytes format
                    date_str = date_str.decode('utf-8', errors='ignore')
                    return parse_pdf_date(date_str)
            except Exception:
                pass
            return str(date_str) if date_str else None
        
        result = {
            "creator": metadata.get("creator") or metadata.get("Author"),
            "producer": metadata.get("producer"),
            "creation_date": parse_pdf_date(metadata.get("creationDate")),
            "modification_date": parse_pdf_date(metadata.get("modDate")),
            "subject": metadata.get("subject"),
            "title": metadata.get("title"),
            "num_pages": len(doc),
        }
        
        return result
    
    except Exception as e:
        print(f"⚠️  Error extracting metadata: {str(e)}")
        return {
            "creator": None,
            "producer": None,
            "creation_date": None,
            "modification_date": None,
            "error": str(e)
        }


# ====== 3. METADATA ANALYSIS ======

def analyze_metadata(metadata: Dict) -> Dict:
    """
    Analyze PDF metadata for suspicious patterns.
    
    Rules:
    - Flag if creator/producer contains design software names (Photoshop, Illustrator, GIMP)
    - Flag if modification_date is significantly later than creation_date
    - Flag if metadata is missing/empty (potential manipulation)
    
    Args:
        metadata: Dictionary from extract_pdf_metadata()
    
    Returns:
        {
            "suspicious": True/False,
            "risk_level": "low" / "medium" / "high",
            "reasons": [list of suspicious findings]
        }
    """
    try:
        suspicious_reasons = []
        suspicious = False
        risk_level = "low"
        
        # Check for design software (suspicious for prescriptions)
        design_software = ["photoshop", "illustrator", "gimp", "inkscape", "coreldraw", "canva"]
        creator = (metadata.get("creator") or "").lower()
        producer = (metadata.get("producer") or "").lower()
        
        if any(tool in creator for tool in design_software):
            suspicious_reasons.append(f"Creator contains design tool: {metadata.get('creator')}")
            suspicious = True
            risk_level = "high"
        
        if any(tool in producer for tool in design_software):
            suspicious_reasons.append(f"Producer contains design tool: {metadata.get('producer')}")
            suspicious = True
            risk_level = "high"
        
        # Check for time manipulation
        creation_date = metadata.get("creation_date")
        modification_date = metadata.get("modification_date")
        
        if creation_date and modification_date:
            try:
                # Simple date comparison (YYYY-MM-DD format)
                creation = datetime.strptime(creation_date, "%Y-%m-%d %H:%M")
                modification = datetime.strptime(modification_date, "%Y-%m-%d %H:%M")
                
                time_diff = (modification - creation).total_seconds()
                
                # If modified more than 30 days after creation, flag it
                if time_diff > (30 * 24 * 3600):
                    days_diff = int(time_diff / (24 * 3600))
                    suspicious_reasons.append(f"Large time gap between creation and modification: {days_diff} days")
                    if risk_level == "low":
                        risk_level = "medium"
                    suspicious = True
            except Exception as e:
                pass  # Date parsing failed, skip this check
        
        # Flag if critical metadata is missing
        if not metadata.get("creator") and not metadata.get("producer"):
            suspicious_reasons.append("Missing creator/producer information (potential manipulation)")
            if risk_level == "low":
                risk_level = "medium"
            suspicious = True
        
        # Flag if creation date is missing
        if not metadata.get("creation_date"):
            suspicious_reasons.append("Missing creation date")
            if risk_level == "low":
                risk_level = "medium"
            suspicious = True
        
        return {
            "suspicious": suspicious,
            "risk_level": risk_level,
            "reasons": suspicious_reasons if suspicious_reasons else ["No suspicious patterns detected"]
        }
    
    except Exception as e:
        print(f"⚠️  Error analyzing metadata: {str(e)}")
        return {
            "suspicious": None,
            "risk_level": "unknown",
            "reasons": [f"Analysis error: {str(e)}"]
        }


# ====== 4. PDF STRUCTURE ANALYSIS ======

def analyze_pdf_structure(doc) -> Dict:
    """
    Analyze PDF structure for anomalies.
    
    Checks:
    - Number of pages (abnormally high/low)
    - Multiple revisions (incremental updates indicate tampering)
    - PDF version
    - Encryption status
    
    Args:
        doc: PyMuPDF document object
    
    Returns:
        {
            "suspicious": True/False,
            "notes": [list of findings]
        }
    """
    try:
        notes = []
        suspicious = False
        
        num_pages = len(doc)
        
        # Check page count (most prescriptions are 1-2 pages)
        if num_pages > 10:
            notes.append(f"Unusually high page count: {num_pages} pages")
            suspicious = True
        elif num_pages == 0:
            notes.append("Empty document (0 pages)")
            suspicious = True
        
        # Check if document is encrypted/password protected
        if doc.is_encrypted:
            notes.append("Document is encrypted/password protected")
            suspicious = True
        
        # Check for multiple revisions/incremental updates
        # In PyMuPDF, check if document has been modified
        if doc.is_dirty:
            notes.append("Document shows signs of incremental updates/modifications")
            suspicious = True
        
        # Check PDF version (very old or unusual versions might indicate manipulation)
        try:
            pdf_version = doc.metadata.get("format", "Unknown")
            if "1.7" not in str(pdf_version) and "1.6" not in str(pdf_version) and "2.0" not in str(pdf_version):
                notes.append(f"Unusual PDF version: {pdf_version}")
        except:
            pass
        
        if not notes:
            notes.append("PDF structure appears normal")
        
        return {
            "suspicious": suspicious,
            "num_pages": num_pages,
            "is_encrypted": doc.is_encrypted,
            "notes": notes
        }
    
    except Exception as e:
        print(f"⚠️  Error analyzing PDF structure: {str(e)}")
        return {
            "suspicious": None,
            "notes": [f"Analysis error: {str(e)}"]
        }


# ====== 5. CONVERT PDF TO IMAGES ======

def convert_pdf_to_images(doc, file_path: str = None, dpi: int = 300) -> Optional[List[Image.Image]]:
    """
    Convert each page of a PDF to PIL Image objects.
    
    Implements multi-library fallback strategy:
    1. Primary: PyMuPDF (fitz) - fastest
    2. Fallback 1: pdf2image (Poppler backend) - better for corrupted PDFs
    3. Fallback 2: pdfplumber - last resort
    
    Args:
        doc: PyMuPDF document object
        file_path: Path to PDF file (required for fallback methods)
        dpi: Resolution for rendering (default 300 DPI for high quality)
    
    Returns:
        List of PIL Image objects (RGB format), one per page
        Returns None if all conversion methods fail
    """
    
    # ===== METHOD 1: PyMuPDF (Primary) =====
    try:
        images = []
        zoom = dpi / 72.0
        
        for page_num in range(len(doc)):
            try:
                page = doc[page_num]
                mat = fitz.Matrix(zoom, zoom)
                pix = page.get_pixmap(matrix=mat, alpha=False)
                
                img_data = pix.tobytes()
                img = Image.frombytes("RGB", (pix.width, pix.height), img_data)
                images.append(img)
                print(f"✅ Converted page {page_num + 1}: {img.size[0]} x {img.size[1]} pixels")
            
            except Exception as e:
                print(f"⚠️  Error converting page {page_num + 1} (PyMuPDF): {str(e)}")
                continue
        
        if images:
            print(f"✅ Successfully converted {len(images)} page(s) using PyMuPDF")
            return images
        else:
            print("⚠️  PyMuPDF: No pages converted, trying fallback methods...")
    
    except Exception as e:
        print(f"⚠️  PyMuPDF failed: {str(e)}")
    
    # ===== METHOD 2: pdf2image (Fallback 1) =====
    if file_path:
        try:
            print("🔄 Attempting fallback: pdf2image (Poppler)...")
            from pdf2image import convert_from_path
            
            images = convert_from_path(file_path, dpi=dpi)
            if images:
                images = [img.convert("RGB") for img in images]
                print(f"✅ Successfully converted {len(images)} page(s) using pdf2image")
                return images
            else:
                print("⚠️  pdf2image returned no images")
        
        except ImportError:
            print("⚠️  pdf2image not installed, trying next fallback...")
        except Exception as e:
            print(f"⚠️  pdf2image failed: {str(e)}")
    
    # ===== METHOD 3: pdfplumber (Fallback 2) =====
    if file_path:
        try:
            print("🔄 Attempting fallback: pdfplumber...")
            import pdfplumber
            
            images = []
            with pdfplumber.open(file_path) as pdf:
                for page_num, page in enumerate(pdf.pages):
                    try:
                        # Render page to image
                        im = page.to_image(resolution=dpi)
                        # Convert to RGB PIL Image (pdfplumber returns PIL Image)
                        img = im.convert("RGB") if hasattr(im, 'convert') else im
                        images.append(img)
                        print(f"✅ Converted page {page_num + 1} (pdfplumber): {img.size[0]} x {img.size[1]} pixels")
                    except Exception as e:
                        print(f"⚠️  Error converting page {page_num + 1} (pdfplumber): {str(e)}")
                        continue
            
            if images:
                print(f"✅ Successfully converted {len(images)} page(s) using pdfplumber")
                return images
            else:
                print("⚠️  pdfplumber: No pages converted")
        
        except ImportError:
            print("⚠️  pdfplumber not installed")
        except Exception as e:
            print(f"⚠️  pdfplumber failed: {str(e)}")
    
    # ===== ALL METHODS FAILED =====
    print("❌ All PDF-to-image conversion methods failed")
    if not file_path:
        print("   Tip: Provide file_path parameter for fallback methods")
    return None


# ====== 6. SAVE PDF PAGE AS TEMPORARY IMAGE ======

def save_pdf_page_as_temp_file(doc, page_num: int, temp_dir: str = ".") -> Optional[str]:
    """
    Convert a single PDF page to a temporary image file.
    
    Args:
        doc: PyMuPDF document object
        page_num: Page index (0-based)
        temp_dir: Directory to save temp file
    
    Returns:
        Path to temporary image file, or None if failed
    """
    try:
        page = doc[page_num]
        
        # Render at high DPI
        mat = fitz.Matrix(300/72, 300/72)  # 300 DPI
        pix = page.get_pixmap(matrix=mat, alpha=False)
        
        # Save to temporary file
        temp_file = os.path.join(temp_dir, f"temp_pdf_page_{page_num}.png")
        pix.save(temp_file)
        
        return temp_file
    
    except Exception as e:
        print(f"⚠️  Error saving page {page_num} as temp file: {str(e)}")
        return None


# ====== 7. MAIN PDF PROCESSING FUNCTION ======

def process_pdf(file_path: str, image_processor=None) -> Dict:
    """
    Main function to process PDF documents.
    
    Workflow:
    1. Open PDF with PyMuPDF
    2. Detect type (scanned vs digital)
    3a. If DIGITAL:
        - Extract metadata
        - Analyze metadata
        - Analyze structure
        - Return findings
    3b. If SCANNED:
        - Convert to images
        - Process each image with provided image_processor function
        - Return results
    
    Args:
        file_path: Path to PDF file
        image_processor: Function to process images from scanned PDFs
                        Expected signature: process_image(image_path) -> dict
    
    Returns:
        {
            "success": True/False,
            "file_path": str,
            "type": "digital" or "scanned" or "error",
            "metadata": {...},  # Digital only
            "metadata_analysis": {...},  # Digital only
            "structure_analysis": {...},  # Digital only
            "pages": [...]  # Scanned only - results from image processor
            "error": str  # If failed
        }
    """
    result = {
        "success": False,
        "file_path": file_path,
        "type": None,
        "error": None
    }
    
    # Validate file exists
    if not os.path.exists(file_path):
        result["error"] = f"File not found: {file_path}"
        return result
    
    # Check file extension
    if not file_path.lower().endswith('.pdf'):
        result["error"] = "File is not a PDF"
        return result
    
    try:
        # Open PDF
        print(f"📄 Opening PDF: {file_path}")
        doc = fitz.open(file_path)
        print(f"✅ PDF opened successfully ({len(doc)} pages)")
        
        # Detect PDF type
        print("\n🔍 Detecting PDF type...")
        is_scanned = is_scanned_pdf(doc)
        
        if is_scanned is None:
            result["error"] = "Failed to detect PDF type"
            doc.close()
            return result
        
        if is_scanned:
            print("📸 Detected: SCANNED PDF (image-based)")
            result["type"] = "scanned"
            
            # Process scanned PDF
            print("\n🔄 Converting PDF pages to images...")
            images = convert_pdf_to_images(doc, file_path=file_path, dpi=300)
            
            if not images:
                result["error"] = "Failed to convert PDF to images"
                doc.close()
                return result
            
            # Process each image with provided image_processor
            result["pages"] = []
            
            if image_processor is None:
                print("⚠️  No image processor provided - returning raw images")
                for idx, img in enumerate(images):
                    result["pages"].append({
                        "page_number": idx + 1,
                        "image_size": img.size,
                        "status": "converted_to_image_no_processor"
                    })
            else:
                print(f"🔍 Processing {len(images)} page(s) with image analysis pipeline...")
                temp_dir = os.path.dirname(file_path) or "."
                
                for page_num, img in enumerate(images):
                    try:
                        # Save image temporarily
                        temp_file = save_pdf_page_as_temp_file(doc, page_num, temp_dir)
                        
                        if temp_file:
                            print(f"\n   Page {page_num + 1}/{len(images)}:")
                            # Process with image processor
                            page_result = image_processor(temp_file)
                            page_result["page_number"] = page_num + 1
                            page_result["temp_file"] = temp_file
                            result["pages"].append(page_result)
                        else:
                            result["pages"].append({
                                "page_number": page_num + 1,
                                "error": "Failed to save page as temporary file"
                            })
                    
                    except Exception as e:
                        print(f"   ❌ Error processing page {page_num + 1}: {str(e)}")
                        result["pages"].append({
                            "page_number": page_num + 1,
                            "error": str(e)
                        })
            
            result["success"] = len(result["pages"]) > 0
        
        else:
            print("📋 Detected: DIGITAL PDF (text-based)")
            result["type"] = "digital"
            
            # Process digital PDF
            print("\n📊 Extracting metadata...")
            metadata = extract_pdf_metadata(doc)
            result["metadata"] = metadata
            
            print("🔍 Analyzing metadata for suspicious patterns...")
            metadata_analysis = analyze_metadata(metadata)
            result["metadata_analysis"] = metadata_analysis
            
            print("📐 Analyzing PDF structure...")
            structure_analysis = analyze_pdf_structure(doc)
            result["structure_analysis"] = structure_analysis
            
            # Determine overall risk
            print("\n" + "="*50)
            print("📋 DIGITAL PDF ANALYSIS SUMMARY")
            print("="*50)
            
            # Print metadata
            print("\n📝 Metadata:")
            print(f"  Creator: {metadata.get('creator') or 'Unknown'}")
            print(f"  Producer: {metadata.get('producer') or 'Unknown'}")
            print(f"  Creation Date: {metadata.get('creation_date') or 'Unknown'}")
            print(f"  Modification Date: {metadata.get('modification_date') or 'Unknown'}")
            print(f"  Pages: {metadata.get('num_pages')}")
            
            # Print metadata analysis
            print(f"\n⚠️  Metadata Analysis: {metadata_analysis['risk_level'].upper()}")
            for reason in metadata_analysis["reasons"]:
                print(f"  • {reason}")
            
            # Print structure analysis
            print(f"\n🏗️  Structure Analysis:")
            for note in structure_analysis["notes"]:
                print(f"  • {note}")
            
            # Overall risk assessment
            overall_suspicious = metadata_analysis["suspicious"] or structure_analysis["suspicious"]
            if overall_suspicious:
                print(f"\n🚨 RISK ASSESSMENT: {'HIGH' if metadata_analysis['risk_level'] == 'high' else 'MEDIUM'} RISK")
            else:
                print(f"\n✅ RISK ASSESSMENT: LOW RISK")
            
            print("="*50)
            
            result["success"] = True
        
        doc.close()
        print("\n✅ PDF processing complete")
        
    except Exception as e:
        print(f"\n❌ Error processing PDF: {str(e)}")
        result["error"] = str(e)
        try:
            doc.close()
        except:
            pass
    
    return result


# ====== UTILITY: Check if file is PDF ======

def is_pdf_file(file_path: str) -> bool:
    """
    Check if a file is a PDF.
    
    Args:
        file_path: Path to file to check
    
    Returns:
        True if file has .pdf extension and exists
    """
    return os.path.exists(file_path) and file_path.lower().endswith('.pdf')
