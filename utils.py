"""
utils.py — Image processing utilities for the Automated Document Scanner.

Provides functions for:
  - Preprocessing uploaded images
  - Edge detection via Canny
  - Document contour detection
  - Perspective transform (bird's-eye view)
  - Contrast enhancement to simulate a scanned document
  - OCR text extraction via pytesseract
"""

import os
import cv2
import numpy as np
import pytesseract
from PIL import Image

# ---------------------------------------------------------------------------
# Windows: explicitly point pytesseract at the Tesseract binary.
# Change this path only if you installed Tesseract to a different location.
# ---------------------------------------------------------------------------
_TESSERACT_DEFAULT = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
if os.path.exists(_TESSERACT_DEFAULT):
    pytesseract.pytesseract.tesseract_cmd = _TESSERACT_DEFAULT


# ---------------------------------------------------------------------------
# 1. Preprocessing
# ---------------------------------------------------------------------------

def preprocess_image(image: np.ndarray) -> np.ndarray:
    """
    Convert a BGR image to grayscale and apply Gaussian blur to reduce noise.

    Args:
        image: Input image in BGR format (as returned by cv2.imdecode).

    Returns:
        Blurred grayscale image ready for edge detection.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    return blurred


# ---------------------------------------------------------------------------
# 2. Edge Detection
# ---------------------------------------------------------------------------

def detect_edges(preprocessed: np.ndarray) -> np.ndarray:
    """
    Apply Canny edge detection on a preprocessed (grayscale + blurred) image.

    Args:
        preprocessed: Grayscale + Gaussian-blurred image.

    Returns:
        Binary edge map (uint8).
    """
    # Threshold values tuned for typical document contrast
    edges = cv2.Canny(preprocessed, threshold1=75, threshold2=200)
    # Dilate edges slightly to close small gaps in contour lines
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    edges = cv2.dilate(edges, kernel, iterations=1)
    return edges


# ---------------------------------------------------------------------------
# 3. Document Contour Detection
# ---------------------------------------------------------------------------

def find_document_contour(edges: np.ndarray):
    """
    Find the largest quadrilateral contour in the edge map, assumed to be the
    document boundary.

    Args:
        edges: Binary edge map from detect_edges().

    Returns:
        A (4, 2) float32 array of the four corner points of the document,
        or None if no suitable quadrilateral is found.
    """
    contours, _ = cv2.findContours(
        edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    if not contours:
        return None

    # Sort contours by area (largest first)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)

    for contour in contours[:5]:  # Check the 5 largest contours
        # Approximate the contour to a polygon
        perimeter = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.02 * perimeter, True)

        # A document is a quadrilateral → 4 vertices
        if len(approx) == 4:
            return approx.reshape(4, 2).astype(np.float32)

    return None  # No quadrilateral found


# ---------------------------------------------------------------------------
# 4. Perspective Transform
# ---------------------------------------------------------------------------

def _order_points(pts: np.ndarray) -> np.ndarray:
    """
    Order four corner points in [top-left, top-right, bottom-right, bottom-left]
    order so that perspective transform is applied correctly.

    Args:
        pts: (4, 2) array of corner coordinates.

    Returns:
        (4, 2) float32 array in the canonical order.
    """
    rect = np.zeros((4, 2), dtype=np.float32)

    # Sum of coordinates: smallest → top-left, largest → bottom-right
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]   # top-left
    rect[2] = pts[np.argmax(s)]   # bottom-right

    # Difference: smallest → top-right, largest → bottom-left
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]  # top-right
    rect[3] = pts[np.argmax(diff)]  # bottom-left

    return rect


def apply_perspective_transform(
    image: np.ndarray, contour_pts: np.ndarray
) -> np.ndarray:
    """
    Warp the document region in *image* to a flat, top-down (bird's-eye) view.

    Args:
        image:        Original BGR image.
        contour_pts:  (4, 2) float32 array of document corner coordinates.

    Returns:
        Warped BGR image representing the flattened document.
    """
    rect = _order_points(contour_pts)
    tl, tr, br, bl = rect

    # Compute output width: max of top and bottom edge lengths
    width_top    = np.linalg.norm(tr - tl)
    width_bottom = np.linalg.norm(br - bl)
    max_width    = int(max(width_top, width_bottom))

    # Compute output height: max of left and right edge lengths
    height_left  = np.linalg.norm(bl - tl)
    height_right = np.linalg.norm(br - tr)
    max_height   = int(max(height_left, height_right))

    # Ensure positive dimensions
    max_width  = max(max_width, 1)
    max_height = max(max_height, 1)

    # Destination points for the flat rectangle
    dst = np.array(
        [
            [0,           0          ],
            [max_width - 1, 0        ],
            [max_width - 1, max_height - 1],
            [0,           max_height - 1],
        ],
        dtype=np.float32,
    )

    # Compute and apply the perspective transform matrix
    M = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(image, M, (max_width, max_height))
    return warped


# ---------------------------------------------------------------------------
# 5. Scan Enhancement
# ---------------------------------------------------------------------------

def enhance_scan(warped: np.ndarray) -> np.ndarray:
    """
    Convert a warped document image to a high-contrast, black-and-white
    appearance that mimics a professional scanner output.

    Pipeline:
        1. Convert to grayscale
        2. Apply adaptive thresholding (handles uneven lighting)
        3. Denoise with a light median blur

    Args:
        warped: BGR image of the perspective-corrected document.

    Returns:
        Enhanced, binary-like grayscale image suitable for OCR.
    """
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)

    # Adaptive Gaussian threshold picks the right threshold per local region
    enhanced = cv2.adaptiveThreshold(
        gray,
        maxValue=255,
        adaptiveMethod=cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        thresholdType=cv2.THRESH_BINARY,
        blockSize=21,   # Must be odd; controls local neighbourhood size
        C=10            # Constant subtracted from mean — tune for image brightness
    )

    # Mild denoising to remove salt-and-pepper artifacts
    enhanced = cv2.medianBlur(enhanced, 3)
    return enhanced


# ---------------------------------------------------------------------------
# 6. OCR Text Extraction
# ---------------------------------------------------------------------------

def extract_text(scanned: np.ndarray) -> str:
    """
    Run Tesseract OCR on the enhanced scan to extract plain text.

    Args:
        scanned: Enhanced grayscale document image (output of enhance_scan).

    Returns:
        Extracted text as a string. Returns an error message string if
        pytesseract is not installed / Tesseract binary is not found.
    """
    try:
        # PSM 6: Assume a single uniform block of text
        custom_config = r"--oem 3 --psm 6"
        text = pytesseract.image_to_string(
            Image.fromarray(scanned), config=custom_config
        )
        return text.strip() if text.strip() else "⚠️ No text could be extracted from the document."
    except pytesseract.TesseractNotFoundError:
        return (
            "❌ Tesseract OCR is not installed or not in PATH.\n"
            "Install it from https://github.com/UB-Mannheim/tesseract/wiki\n"
            "and add it to your system PATH."
        )
    except Exception as exc:
        return f"❌ OCR failed: {exc}"


# ---------------------------------------------------------------------------
# 7. Full Pipeline Helper
# ---------------------------------------------------------------------------

def full_pipeline(image_bgr: np.ndarray):
    """
    Run the complete document-scanning pipeline on a BGR image.

    Returns a tuple:
        (preprocessed, edges, warped, scanned, contour_pts, text)

    Where:
        preprocessed  — grayscale+blur used for edge detection
        edges         — Canny edge map
        warped        — perspective-corrected BGR crop (None if no doc found)
        scanned       — final enhanced scan (None if no doc found)
        contour_pts   — detected quadrilateral corners (None if none found)
        text          — OCR-extracted text (empty string if no doc)
    """
    preprocessed = preprocess_image(image_bgr)
    edges        = detect_edges(preprocessed)
    contour_pts  = find_document_contour(edges)

    if contour_pts is None:
        return preprocessed, edges, None, None, None, ""

    warped  = apply_perspective_transform(image_bgr, contour_pts)
    scanned = enhance_scan(warped)
    text    = extract_text(scanned)

    return preprocessed, edges, warped, scanned, contour_pts, text
