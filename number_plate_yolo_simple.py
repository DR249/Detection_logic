import cv2
import easyocr
import re
from ultralytics import YOLO

# ===============================
# CONFIG
# ===============================
MODEL_PATH = "model/license_plate_detector.pt"
cap = cv2.VideoCapture(0)

cap.set(3, 640)  # width
cap.set(4, 480)  # height

count = 0

# ===============================
# LOAD MODELS (ONCE)
# ===============================
model = YOLO(MODEL_PATH)
reader = easyocr.Reader(['en'], gpu=False)

# ===============================
# MAIN LOOP
# ===============================
while True:
    success, img = cap.read()
    if not success:
        break

    # ===============================
    # YOLO DETECTION
    # ===============================
    results = model(img, conf=0.4, verbose=False)

    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            w = x2 - x1
            h = y2 - y1

            # ===============================
            # DRAW BOX
            # ===============================
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                img,
                "Number Plate",
                (x1, y1 - 5),
                cv2.FONT_HERSHEY_COMPLEX_SMALL,
                1,
                (255, 0, 255),
                2
            )

            # ===============================
            # CROP PLATE
            # ===============================
            img_roi = img[y1:y2, x1:x2]
            if img_roi.size == 0:
                continue

            # ===============================
            # PREPROCESS FOR OCR
            # ===============================
            img_roi = cv2.resize(
                img_roi, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC
            )
            gray_roi = cv2.cvtColor(img_roi, cv2.COLOR_BGR2GRAY)
            gray_roi = cv2.bilateralFilter(gray_roi, 11, 17, 17)

            # ===============================
            # OCR
            # ===============================
            results_ocr = reader.readtext(gray_roi)

            plate_text = ""
            for (_, text, prob) in results_ocr:
                plate_text += text + " "

            # ===============================
            # CLEAN TEXT
            # ===============================
            plate_text = plate_text.upper()
            plate_text = re.sub(r'[^A-Z0-9]', '', plate_text)

            # ===============================
            # DISPLAY TEXT
            # ===============================
            if plate_text:
                cv2.putText(
                    img,
                    plate_text,
                    (x1, y2 + 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (0, 255, 0),
                    2
                )
                print("Detected Plate:", plate_text)

            cv2.imshow("ROI", img_roi)

    cv2.imshow("Result", img)

    # ===============================
    # SAVE PLATE IMAGE
    # ===============================
    if cv2.waitKey(1) & 0xFF == ord('s'):
        cv2.imwrite(f"plates/scanned_img_{count}.jpg", img_roi)
        count += 1

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# ===============================
# CLEANUP
# ===============================
cap.release()
cv2.destroyAllWindows()
