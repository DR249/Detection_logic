import subprocess
import signal
import time
import os
import cv2
import pytesseract
import re

# ===============================
# CONFIG
# ===============================
IMAGE_FILE = "capture.jpg"
HAR_CASCADE_PATH = "model/haarcascade_russian_plate_number.xml"
SLEEP_TIME = 0.5

# ===============================
# LOAD HAARCASCADE
# ===============================
plate_cascade = cv2.CascadeClassifier(HAR_CASCADE_PATH)
if plate_cascade.empty():
    print("❌ Haarcascade not found")
    exit(1)

print("🎥 Live preview started")
print("➡️ Press ENTER to capture | Ctrl+C to exit\n")

# ===============================
# START LIVE PREVIEW (ONCE)
# ===============================
preview = subprocess.Popen([
    "rpicam-still",
    "--preview",
    "--timeout", "0",
    "-o", IMAGE_FILE
])

try:
    while True:
        input("📸 Press ENTER to capture → ")

        # Trigger capture
        preview.send_signal(signal.SIGUSR1)
        time.sleep(1)

        if not os.path.exists(IMAGE_FILE):
            print("❌ Capture failed\n")
            continue

        # ===============================
        # PROCESS IMAGE
        # ===============================
        img = cv2.imread(IMAGE_FILE)
        if img is None:
            print("❌ Image read failed\n")
            continue

        img = cv2.resize(img, (1280, 720))
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        plates = plate_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=4
        )

        print(f"\n🔍 Plates detected: {len(plates)}")

        if len(plates) == 0:
            print("⚠️ No plate detected\n")
            continue

        for i, (x, y, w, h) in enumerate(plates):
            if w * h < 500:
                continue

            roi = img[y:y+h, x:x+w]

            roi = cv2.resize(roi, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
            roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            roi_gray = cv2.GaussianBlur(roi_gray, (5, 5), 0)
            _, roi_gray = cv2.threshold(
                roi_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
            )

            raw = pytesseract.image_to_string(
                roi_gray,
                config="--psm 7 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
            )

            clean = re.sub(r'[^A-Z0-9]', '', raw.upper())

            print("────────────────────────")
            print(f"📦 Plate #{i}")
            print("RAW OCR :", repr(raw))
            print("CLEAN   :", clean if clean else "<EMPTY>")
            print("────────────────────────\n")

        time.sleep(SLEEP_TIME)

except KeyboardInterrupt:
    print("\n🛑 Exiting…")

finally:
    preview.send_signal(signal.SIGTERM)
