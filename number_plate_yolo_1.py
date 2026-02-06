import cv2
import easyocr
import re
from ultralytics import YOLO
from collections import Counter

MODEL_PATH = "model/license_plate_detector.pt"
VOTE_WINDOW = 15

model = YOLO(MODEL_PATH)
reader = easyocr.Reader(['en'], gpu=False)

cap = cv2.VideoCapture(0)

plate_history = []
final_plate = None
debug_text = ""

def normalize_text(text):
    return re.sub(r'[^A-Z0-9]', '', text.upper())

def extract_plate(text):
    text = text.replace("IND", "")
    match = re.search(r'[A-Z]{2}[0-9O]{2}[A-Z]{1,2}[0-9O]{4}', text)
    return match.group() if match else None

def correct_digits(plate):
    return plate.replace('O', '0').replace('I', '1')

print("✅ HEAD MODE STARTED")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, conf=0.4, verbose=False)

    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            plate_img = frame[y1:y2, x1:x2]
            if plate_img.size == 0:
                continue

            plate_img = cv2.resize(plate_img, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
            gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)
            gray = cv2.bilateralFilter(gray, 11, 17, 17)

            ocr = reader.readtext(gray)
            raw = "".join([t for (_, t, _) in ocr])
            debug_text = raw

            cleaned = normalize_text(raw)
            candidate = extract_plate(cleaned)

            if candidate:
                candidate = correct_digits(candidate)
                plate_history.append(candidate)

                if len(plate_history) > VOTE_WINDOW:
                    plate_history.pop(0)

                final_plate = Counter(plate_history).most_common(1)[0][0]

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.imshow("ROI", plate_img)

    if debug_text:
        cv2.putText(frame, f"OCR: {debug_text}", (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    if final_plate:
        cv2.putText(frame, f"PLATE: {final_plate}", (20, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 0), 3)

    cv2.imshow("ANPR YOLO HEAD FIXED", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
