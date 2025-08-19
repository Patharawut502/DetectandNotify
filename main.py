import cv2
from ultralytics import YOLO
import numpy as np
from picamera2 import Picamera2
import time
import requests

# -----------------------------
# ตั้งค่า Telegram Bot
# -----------------------------
TELEGRAM_TOKEN ="8404379925:AAFVBWEC-ZDJYB-O3d49G-P46pRV4KxarNI"  # <-- ใส่ TOKEN ที่ได้จาก BotFather
CHAT_ID = "7014013670"            # <-- ใส่ chat_id ของคุณ

def send_telegram_message(text):
    """ส่งข้อความไป Telegram"""
    url = f"https://api.telegram.org/bot8404379925:AAFVBWEC-ZDJYB-O3d49G-P46pRV4KxarNI/sendMessage"
    payload = {"chat_id": CHAT_ID, "text": text}
    requests.post(url, data=payload)

# -----------------------------
# โหลดโมเดล YOLO
# -----------------------------
model = YOLO("best_float32.tflite")
names = model.names

# -----------------------------
# ตั้งค่า Picamera2
# -----------------------------
picam2 = Picamera2()
picam2.preview_configuration.main.size = (640, 480)
picam2.preview_configuration.main.format = "RGB888"
picam2.preview_configuration.align()
picam2.configure("preview")
picam2.start()
time.sleep(2)  # ให้กล้อง warm up

# -----------------------------
# ควบคุมจำนวนเฟรมที่ประมวลผล
# -----------------------------
frame_count = 0
SKIP_FRAMES = 3   # ✅ ประมวลผลทุกๆ 3 เฟรม

while True:
    # ดึง frame จากกล้อง
    frame = picam2.capture_array()
    frame = cv2.flip(frame, -1)  # พลิกภาพ (ถ้าต้องการ)

    frame_count += 1
    if frame_count % SKIP_FRAMES != 0:
        continue  # ⬅️ ข้ามเฟรม

    # -----------------------------
    # รัน YOLO เมื่อถึงรอบ
    # -----------------------------
    frame = cv2.resize(frame, (600, 480))
    results = model.track(frame, persist=True, imgsz=240)

    if results[0].boxes.id is not None:
        ids = results[0].boxes.id.cpu().numpy().astype(int)
        boxes = results[0].boxes.xyxy.cpu().numpy().astype(int)
        class_ids = results[0].boxes.cls.int().cpu().tolist()

        for track_id, box, class_id in zip(ids, boxes, class_ids):
            x1, y1, x2, y2 = box
            label = names[class_id]

            # วาดกรอบ
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
            cv2.putText(frame, f"{label} ID:{track_id}", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)

            # -----------------------------
            # ส่ง Notify ไป Telegram (ข้อความ)
            # -----------------------------
            message = f"🚨 ตรวจพบ {label} (ID:{track_id}) ที่พิกัด {x1},{y1},{x2},{y2}"
            send_telegram_message(message)

    cv2.imshow("FRAME", frame)

    # กด ESC เพื่อออก
    if cv2.waitKey(1) & 0xFF == 27:
        break

picam2.close()
cv2.destroyAllWindows()
