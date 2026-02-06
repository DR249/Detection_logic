import cv2
import easyocr
import re

# ===============================
# CONFIG
# ===============================
harcascade = "model/haarcascade_russian_plate_number.xml"
cap = cv2.VideoCapture(0)

cap.set(3, 640)  # width
cap.set(4, 480)  # height

min_area = 500
count = 0

# ===============================
# LOAD MODELS (IMPORTANT: once)
# ===============================
plate_cascade = cv2.CascadeClassifier(harcascade)
reader = easyocr.Reader(['en'], gpu=False)

# ===============================
# MAIN LOOP
# ===============================
while True:
    success, img = cap.read()
    if not success:
        break

    img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    plates = plate_cascade.detectMultiScale(img_gray, 1.1, 4)

    for (x, y, w, h) in plates:
        area = w * h

        if area > min_area:
            # Draw bounding box
            cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(
                img,
                "Number Plate",
                (x, y - 5),
                cv2.FONT_HERSHEY_COMPLEX_SMALL,
                1,
                (255, 0, 255),
                2
            )

            # ===============================
            # CROP PLATE
            # ===============================
            img_roi = img[y:y + h, x:x + w]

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
            results = reader.readtext(gray_roi)

            plate_text = ""
            for (_, text, prob) in results:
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
                    (x, y + h + 30),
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
        cv2.rectangle(img, (0, 200), (640, 300), (0, 255, 0), cv2.FILLED)
        cv2.putText(
            img,
            "Plate Saved",
            (150, 265),
            cv2.FONT_HERSHEY_COMPLEX_SMALL,
            2,
            (0, 0, 255),
            2
        )
        cv2.imshow("Result", img)
        cv2.waitKey(500)
        count += 1

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# ===============================
# CLEANUP
# ===============================
cap.release()
cv2.destroyAllWindows()
