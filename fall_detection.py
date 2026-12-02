import cv2
import time
import requests
import numpy as np
from ultralytics import YOLO
from collections import deque
import os
import math

# =========================================================
# การตั้งค่า
# =========================================================

CAMERA_INDEX = 0          # ลองเปลี่ยนเป็น 0 หรือ 1 ถ้าเปิดกล้องไม่ได้
DISCORD_WEBHOOK = "YOUR_WEBHOOK_URL_HERE"   #เปลี่ยน wEBHOOKให้เป็นของตัวเอง
DISCORD_WEBHOOK = "YOUR_WEBHOOK_URL_HERE"   #เปลี่ยน wEBHOOKให้เป็นของตัวเอง

# คนที่ต้องการให้ช่วยเหลือ (เรียงตามความสำคัญ)
PRIORITY_HELPERS = [
    "ใส่Diของเพื่อนในกลุ่ม",
]

# เวลาที่รอว่า "ไม่ลุกขึ้น" แล้วแจ้งด่วน (วินาที)
NO_GETUP_TIMEOUT = 25

HIP_DROP_THRESHOLD = 0.10
MIN_CONFIDENCE = 0.40
STILL_TIME = 1.3
BUFFER_SIZE = 60

LYING_ANGLE = 55
UPRIGHT_ANGLE = 35

# =========================================================
# ส่ง Discord
# =========================================================

def send_discord_text(message):
    try:
        requests.post(DISCORD_WEBHOOK, json={"content": message}, timeout=10)
        print("✅ ส่งข้อความสำเร็จ")
    except Exception as e:
        print("❌ ส่งข้อความไม่สำเร็จ:", e)

def send_urgent_help(message):
    mentions = " ".join([f"<@{uid}>" for uid in PRIORITY_HELPERS])
    full_msg = (
        f"🚨 **ขอความช่วยเหลือผู้สูงอายุโดยด่วน** 🚨\n"
        f"{mentions}\n\n"
        f"{message}\n"
        f"กรุณาตรวจสอบและติดต่อกลับทันที"
    )
    send_discord_text(full_msg)

def send_discord_image(image, message="ตรวจพบเหตุการณ์"):
    try:
        _, buffer = cv2.imencode(".jpg", image)
        files = {"file": ("fall_alert.jpg", buffer.tobytes(), "image/jpeg")}
        data = {"content": message}
        response = requests.post(DISCORD_WEBHOOK, data=data, files=files, timeout=15)
        if response.status_code in [200, 204]:
            print("✅ ส่งภาพสำเร็จ")
        else:
            print("❌ ส่งภาพไม่สำเร็จ, status:", response.status_code)
    except Exception as e:
        print("❌ ส่งภาพไม่สำเร็จ:", e)

def send_discord_video(frames, message="วิดีโอขณะล้ม"):
    if len(frames) < 10:
        return

    temp_file = "fall_clip.mp4"
    try:
        h, w = frames[0].shape[:2]
        out = cv2.VideoWriter(temp_file, cv2.VideoWriter_fourcc(*"mp4v"), 15, (w, h))
        for f in frames:
            out.write(f)
        out.release()

        with open(temp_file, "rb") as f:
            files = {"file": ("fall_clip.mp4", f, "video/mp4")}
            data = {"content": message}
            requests.post(DISCORD_WEBHOOK, data=data, files=files, timeout=30)
            print("✅ ส่งวิดีโอสำเร็จ")
    except Exception as e:
        print("❌ ส่งวิดีโอไม่สำเร็จ:", e)
    finally:
        if os.path.exists(temp_file):
            try:
                os.remove(temp_file)
            except:
                pass

# =========================================================
# ระบบตรวจจับ
# =========================================================

class FallDetector:
    def __init__(self):
        print("กำลังโหลด YOLOv8-Pose...")
        self.model = YOLO("yolov8n-pose.pt")
        self.state = "Normal"
        self.fall_start = None
        self.fallen_time = None
        self.frame_buffer = deque(maxlen=BUFFER_SIZE)
        self.had_fallen = False
        self.urgent_sent = False
        self.no_person_count = 0
        self.prev_hips = {}          # ใช้ index ชั่วคราว (ยังไม่ใช่ tracking จริง)

    def torso_angle(self, shoulder_y, hip_y, shoulder_x, hip_x):
        dx = hip_x - shoulder_x
        dy = hip_y - shoulder_y
        if abs(dy) < 1e-5 and abs(dx) < 1e-5:
            return 0.0
        angle = abs(math.degrees(math.atan2(dx, dy)))
        return angle

    def get_all_metrics(self, results, frame_h):
        if not results or results[0].keypoints is None:
            return []

        kps = results[0].keypoints.xy.cpu().numpy()
        confs = results[0].keypoints.conf.cpu().numpy() if results[0].keypoints.conf is not None else None

        if len(kps) == 0:
            return []

        people = []
        for i, person in enumerate(kps):
            if len(person) < 13:
                continue

            l_hip, r_hip = person[11], person[12]
            # ข้ามถ้าจุดสะโพกไม่ถูกตรวจจับ
            if (l_hip[0] == 0 and l_hip[1] == 0) and (r_hip[0] == 0 and r_hip[1] == 0):
                continue

            l_sh, r_sh = person[5], person[6]
            shoulder_x = (l_sh[0] + r_sh[0]) / 2
            shoulder_y = (l_sh[1] + r_sh[1]) / 2
            hip_x = (l_hip[0] + r_hip[0]) / 2
            hip_y = (l_hip[1] + r_hip[1]) / 2

            body_height = abs(shoulder_y - hip_y) / frame_h
            hip_ratio = hip_y / frame_h
            angle = self.torso_angle(shoulder_y, hip_y, shoulder_x, hip_x)

            # คำนวณ hip_drop
            prev = self.prev_hips.get(i)
            hip_drop = 0.0
            if prev is not None:
                hip_drop = (hip_y - prev) / frame_h
            self.prev_hips[i] = hip_y

            # ความมั่นใจ
            conf = 0.5
            if confs is not None and i < len(confs):
                conf = float(np.mean(confs[i]))

            people.append({
                "id": i,
                "hip_ratio": hip_ratio,
                "body_height": body_height,
                "hip_drop": hip_drop,
                "angle": angle,
                "confidence": conf
            })
        return people

    def update(self, results, frame_h):
        people = self.get_all_metrics(results, frame_h)

        # ไม่พบคน
        if len(people) == 0:
            self.no_person_count += 1
            self.prev_hips.clear()

            if self.no_person_count >= 10:
                if self.state != "Normal":
                    print("👤 ไม่พบคน → รีเซ็ต Normal")
                self.state = "Normal"
                self.fall_start = None
                self.fallen_time = None
                self.urgent_sent = False
            return self.state, 0.0

        self.no_person_count = 0
        now = time.time()

        anyone_rapid_fall = False
        anyone_lying = False
        anyone_upright = False
        max_conf = 0.0

        for p in people:
            max_conf = max(max_conf, p["confidence"])
            conf = p["confidence"]

            is_upright = p["angle"] < UPRIGHT_ANGLE and conf > MIN_CONFIDENCE
            is_lying = p["angle"] > LYING_ANGLE and conf > MIN_CONFIDENCE
            is_rapid = p["hip_drop"] > HIP_DROP_THRESHOLD and conf > MIN_CONFIDENCE

            if is_upright:
                anyone_upright = True
            if is_lying:
                anyone_lying = True
            if is_rapid:
                anyone_rapid_fall = True

        # ---------- State Machine ----------
        if self.state == "Normal":
            if anyone_rapid_fall or anyone_lying:
                self.state = "Suspect"
                self.fall_start = now
                if anyone_rapid_fall:
                    print("🟡 ตรวจพบการล้มเร็ว...")
                else:
                    print("🟡 ตรวจพบท่าทางนอน...")

        elif self.state == "Suspect":
            if anyone_lying:
                if now - self.fall_start >= STILL_TIME:
                    self.state = "Fallen"
                    self.had_fallen = True
                    self.fallen_time = now
                    self.urgent_sent = False
                    print("🔴 ยืนยันว่าล้ม!")
            else:
                # ถ้าไม่นอนแล้ว ให้กลับ Normal
                self.state = "Normal"
                self.fall_start = None
                print("🟢 ไม่ใช่การล้ม")

        elif self.state == "Fallen":
            # ไม่ลุกเกินเวลา → แจ้งด่วน
            if (not self.urgent_sent and
                self.fallen_time is not None and
                now - self.fallen_time >= NO_GETUP_TIMEOUT):
                send_urgent_help(
                    "ผู้สูงอายุล้มและยังไม่สามารถลุกขึ้นได้\n"
                    "ต้องการความช่วยเหลือเร่งด่วน"
                )
                self.urgent_sent = True
                print("🚨 ส่งคำขอความช่วยเหลือด่วนแล้ว")

            # ลุกขึ้นแล้ว
            if anyone_upright:
                self.state = "Normal"
                self.fall_start = None
                self.fallen_time = None
                self.urgent_sent = False

                if self.had_fallen:
                    send_discord_text(
                        "✅ ผู้สูงอายุลุกขึ้นได้แล้ว\n\n"
                        "⚠️ คำแนะนำ:\n"
                        "• ควรพาไปตรวจที่โรงพยาบาลหรือพบแพทย์\n"
                        "• เช็คอาการบาดเจ็บที่อาจมองไม่เห็น\n"
                        "• สังเกตอาการเวียนหัว ปวด หรือเดินลำบาก"
                    )
                    self.had_fallen = False

                print("🟢 ลุกขึ้นแล้ว → กลับสู่ปกติ")

        return self.state, max_conf

# =========================================================
# โปรแกรมหลัก
# =========================================================

def main():
    detector = FallDetector()
    send_discord_text("ระบบตรวจจับการล้มเริ่มทำงานแล้ว ✅")

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print("❌ เปิดกล้องไม่ได้ ลองเปลี่ยน CAMERA_INDEX เป็น 0 หรือ 1")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    print("ระบบพร้อม | กด q เพื่อออก")

    already_sent = False

    while True:
        ret, frame = cap.read()
        if not ret:
            print("อ่านภาพจากกล้องไม่ได้")
            break

        detector.frame_buffer.append(frame.copy())
        h, w = frame.shape[:2]

        results = detector.model(frame, verbose=False)
        annotated = results[0].plot()
        state, conf = detector.update(results, h)

        if state == "Fallen":
            cv2.rectangle(annotated, (0, 0), (w, 70), (0, 0, 200), -1)
            cv2.putText(annotated, "FALL ALERT", (20, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.6, (255, 255, 255), 3)

            if not already_sent:
                send_discord_image(annotated, "🚨 ตรวจพบการล้ม! (ภาพ)")
                send_discord_video(list(detector.frame_buffer), "🎥 วิดีโอขณะเกิดเหตุการณ์ล้ม")
                already_sent = True

        elif state == "Suspect":
            cv2.putText(annotated, "SUSPECT FALL...", (20, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 165, 255), 3)
        else:
            cv2.putText(annotated, "Status: Normal", (20, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 0), 2)
            already_sent = False

        cv2.putText(annotated, f"conf: {conf:.2f}", (20, h - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        cv2.imshow("Fall Detection", annotated)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
