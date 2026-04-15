import cv2
import numpy as np

# ── DOCUMENT 2: Certificate ──────────────────────────────────────────────────
canvas = np.full((850, 950, 3), 15, dtype=np.uint8)

corners = np.array([[100, 70], [840, 45], [865, 790], [75, 815]], dtype=np.float32)
doc = np.full((760, 760, 3), 245, dtype=np.uint8)

# Outer border
cv2.rectangle(doc, (10, 10), (750, 750), (30, 80, 160), 4)
cv2.rectangle(doc, (16, 16), (744, 744), (30, 80, 160), 1)

# Header block
cv2.rectangle(doc, (20, 20), (740, 110), (20, 55, 130), -1)
cv2.putText(doc, 'CERTIFICATE OF COMPLETION', (55, 65),
            cv2.FONT_HERSHEY_DUPLEX, 0.95, (255, 255, 255), 2, cv2.LINE_AA)
cv2.putText(doc, 'Department of Computer Science and Engineering', (80, 95),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 210, 255), 1, cv2.LINE_AA)

# Decorative lines
cv2.line(doc, (40, 125), (720, 125), (30, 80, 160), 2)
cv2.line(doc, (40, 129), (720, 129), (180, 200, 230), 1)

# Body
cv2.putText(doc, 'This is to certify that', (230, 175),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (80, 80, 80), 1, cv2.LINE_AA)
cv2.putText(doc, 'Priya Ramachandran', (165, 230),
            cv2.FONT_HERSHEY_DUPLEX, 1.1, (20, 20, 20), 2, cv2.LINE_AA)
cv2.line(doc, (100, 245), (660, 245), (30, 80, 160), 2)

cv2.putText(doc, 'Roll No: 2022CS047  |  Batch: 2022-2026', (155, 278),
            cv2.FONT_HERSHEY_SIMPLEX, 0.52, (60, 60, 60), 1, cv2.LINE_AA)
cv2.putText(doc, 'has successfully completed the course', (165, 320),
            cv2.FONT_HERSHEY_SIMPLEX, 0.58, (80, 80, 80), 1, cv2.LINE_AA)
cv2.putText(doc, 'Computer Vision and Image Processing', (125, 362),
            cv2.FONT_HERSHEY_DUPLEX, 0.75, (20, 20, 100), 2, cv2.LINE_AA)

cv2.putText(doc, 'with Grade: A+', (270, 408),
            cv2.FONT_HERSHEY_SIMPLEX, 0.62, (80, 80, 80), 1, cv2.LINE_AA)
cv2.putText(doc, 'CGPA: 9.4 / 10.0', (270, 438),
            cv2.FONT_HERSHEY_SIMPLEX, 0.62, (80, 80, 80), 1, cv2.LINE_AA)
cv2.putText(doc, 'Academic Year 2025-2026', (245, 480),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (100, 100, 100), 1, cv2.LINE_AA)
cv2.putText(doc, 'Issued on: 15 April 2026', (255, 506),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (120, 120, 120), 1, cv2.LINE_AA)

# Seal circle
cv2.circle(doc, (130, 620), 58, (20, 55, 130), 3)
cv2.circle(doc, (130, 620), 48, (20, 55, 130), 1)
cv2.putText(doc, 'OFFICIAL', (97, 615), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (20, 55, 130), 1, cv2.LINE_AA)
cv2.putText(doc, 'SEAL',     (110, 635), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (20, 55, 130), 1, cv2.LINE_AA)

# Signature blocks
for x, lbl in [(150, 'Head of Department'), (370, 'Course Coordinator'), (570, 'Principal')]:
    cv2.line(doc, (x, 595), (x + 160, 595), (80, 80, 80), 1)
    cv2.putText(doc, lbl, (x, 618), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (80, 80, 80), 1, cv2.LINE_AA)

# Footer
cv2.line(doc, (40, 645), (720, 645), (180, 200, 230), 1)
cv2.line(doc, (40, 649), (720, 649), (30, 80, 160), 2)
cv2.putText(doc, 'National Institute of Technology | www.nit.ac.in | info@nit.ac.in',
            (70, 685), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (100, 100, 100), 1, cv2.LINE_AA)

# Warp onto dark canvas
dh, dw = doc.shape[:2]
src = np.array([[0, 0], [dw-1, 0], [dw-1, dh-1], [0, dh-1]], dtype=np.float32)
M = cv2.getPerspectiveTransform(src, corners)
warped = cv2.warpPerspective(doc, M, (canvas.shape[1], canvas.shape[0]))
mask = np.zeros((canvas.shape[0], canvas.shape[1]), dtype=np.uint8)
cv2.fillPoly(mask, [corners.astype(np.int32)], 255)
mask3 = cv2.merge([mask, mask, mask])
result = np.where(mask3 == 255, warped, canvas)
cv2.imwrite('test_certificate.jpg', result, [cv2.IMWRITE_JPEG_QUALITY, 95])
print('[OK] test_certificate.jpg saved')
