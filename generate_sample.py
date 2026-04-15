"""
generate_sample.py — Run this once to create a sample document image for testing.

Usage:
    python generate_sample.py
"""

import cv2
import numpy as np
from pathlib import Path

def create_sample_document(output_path: str = "sample_document.jpg") -> None:
    """
    Generate a synthetic document image with text and a border,
    placed on a contrasting dark background — ready for the scanner pipeline.
    """
    # Canvas: dark background
    canvas = np.full((800, 900, 3), fill_value=35, dtype=np.uint8)

    # White document page slightly angled (simulate phone photo)
    doc_corners_src = np.array(
        [[120, 80], [760, 60], [790, 720], [90, 740]], dtype=np.float32
    )

    # Flat document content
    doc = np.full((700, 680, 3), fill_value=250, dtype=np.uint8)

    # Add ruled lines
    for y in range(80, 650, 36):
        cv2.line(doc, (40, y), (640, y), (200, 200, 210), 1)

    # Add header bar
    cv2.rectangle(doc, (0, 0), (680, 60), (60, 80, 180), -1)
    cv2.putText(doc, "SAMPLE DOCUMENT", (20, 42),
                cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2, cv2.LINE_AA)

    # Body text lines
    lines = [
        "Name:  John Doe",
        "Date:  15 April 2026",
        "Reference No.:  DOC-2026-0415",
        "",
        "Dear Sir/Madam,",
        "",
        "This is an automatically generated sample document",
        "for testing the DocScan AI pipeline.",
        "",
        "The scanner will detect the boundary of this page,",
        "apply a perspective correction, and extract the text",
        "shown here using Tesseract OCR.",
        "",
        "Signature: _______________________",
    ]

    y0 = 90
    for i, line in enumerate(lines):
        cv2.putText(doc, line, (40, y0 + i * 36),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.58, (30, 30, 30), 1, cv2.LINE_AA)

    # Perspective-warp the flat doc onto the dark canvas
    doc_h, doc_w = doc.shape[:2]
    dst_corners = np.array(
        [[0, 0], [doc_w - 1, 0], [doc_w - 1, doc_h - 1], [0, doc_h - 1]],
        dtype=np.float32,
    )
    M = cv2.getPerspectiveTransform(dst_corners, doc_corners_src)
    warped_doc = cv2.warpPerspective(doc, M, (canvas.shape[1], canvas.shape[0]))

    # Build mask and composite
    mask = np.zeros((canvas.shape[0], canvas.shape[1]), dtype=np.uint8)
    pts  = doc_corners_src.astype(np.int32)
    cv2.fillPoly(mask, [pts], 255)
    mask3 = cv2.merge([mask, mask, mask])
    canvas = np.where(mask3 == 255, warped_doc, canvas)

    # Save
    cv2.imwrite(output_path, canvas)
    print(f"[OK] Sample document saved to: {Path(output_path).resolve()}")


if __name__ == "__main__":
    create_sample_document()
