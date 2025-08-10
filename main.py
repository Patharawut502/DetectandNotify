import cv2
from ultralytics import YOLO
from picamera2 import Picamera2
import time
import os
from linebot.v3.messaging import ApiClient, MessagingApi, Configuration, PushMessageRequest, TextMessage

# โหลด Token และ User ID จาก environment variables หรือใส่ตรงนี้เลย
ACCESS_TOKEN = os.getenv('ACCESS_TOKEN')  # หรือใส่เป็น "YOUR_ACCESS_TOKEN"
LINE_USER_ID = os.getenv('LINE_USER_ID')  # หรือใส่ USER ID ที่จะส่งข้อความหา

# สร้างฟังก์ชันส่งข้อความ LINE
configuration = Configuration(access_token=ACCESS_TOKEN)

def send_line_message(text):
    with ApiClient(configuration) as api_client:
        messaging_api = MessagingApi(api_client)
        messages = [TextMessage(text=text)]
        push_request = PushMessageRequest(to=LINE_USER_ID, messages=messages)
        messaging_api.push_message(push_request)

# โหลดโมเดล YOLOv8
model = YOLO('best_float32.tflite')
names = model.names

# ตั้งค่ากล้อง
picam2 = Picamera2()
picam2.preview_configuration.main.size = (640, 480)
picam2.preview_configuration.main.format = "RGB888"
picam2.preview_configuration.align()
picam2.configure("preview")
picam2.start()
time.sleep(2)  # รอให้กล้องพร้อม

notified_ids = set()  # เก็บ ID ที่แจ้งเตือนไปแล้ว

frame_count = 0
while True:
    frame = picam2.capture_array()
    frame = cv2.flip(frame, -1)
    
    frame_count += 1
    if frame_count % 3 != 0:
        continue

    frame = cv2.resize(frame, (600, 480))
    results = model.track(frame, persist=True, imgsz=240)

    if results[0].boxes.id is not None:
        ids = results[0].boxes.id.cpu().numpy().astype(int)
        boxes = results[0].boxes.xyxy.cpu().numpy().astype(int)
        class_ids = results[0].boxes.cls.int().cpu().tolist()

        for track_id, box, class_id in zip(ids, boxes, class_ids):
            x1, y1, x2, y2 = box
            label = names[class_id]

            # ถ้าเจอวัวหรือช้าง และยังไม่แจ้งเตือน
            if label in ['cow', 'elephant'] and track_id not in notified_ids:
                send_line_message(f"แจ้งเตือน! พบ {label} ID:{track_id}")
                notified_ids.add(track_id)

            # วาดกรอบและข้อความบนภาพ
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
            cv2.putText(frame, f"{label} ID:{track_id}", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)

    cv2.imshow("FRAME", frame)

    # กด ESC เพื่อออก
    if cv2.waitKey(1) & 0xFF == 27:
        break

picam2.close()
cv2.destroyAllWindows()
