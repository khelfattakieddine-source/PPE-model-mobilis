import os
import cv2
import time
import smtplib
from datetime import datetime
from ultralytics import YOLO
from email.message import EmailMessage
from email.utils import make_msgid
from email.mime.image import MIMEImage

# ---------------- CONFIG ----------------
MODEL_PATH = r"C:\Users\ALQUDS\Desktop\takieddine\model\best.pt"

# ✅ Your RTSP link (corrected)
RTSP_URL = "rtsp://admin:L288A271@192.168.0.13:554/cam/realmonitor?channel=1&subtype=1"

# PPE items required
REQUIRED_EQUIPMENT = ["helmet", "vest", "gloves", "goggles", "boots"]

# Email settings
SENDER_EMAIL = "khelfat.takieddine@gmail.com"
APP_PASSWORD = "wnsh kcyj nhqs efyb"  # Gmail App Password
RECIPIENTS = [
    "takikhalfat3@gmail.com",
    "nedjai.rachid@gmail.com",
    "elarbiabderraouf@yahoo.fr"
]

# Detection confidence threshold
CONFIDENCE = 0.6

# Frame capture interval (seconds)
CAPTURE_INTERVAL = 10

# Output directory for detected violations
VIOLATIONS_DIR = "violations"
os.makedirs(VIOLATIONS_DIR, exist_ok=True)
# ----------------------------------------


def send_bilingual_alert(image_path, missing_items):
    """Send a styled bilingual HTML alert email."""
    subject = "🚨 SAFETY ALERT — Missing Personal Protective Equipment / Alerte de Sécurité"

    emoji_map = {
        "helmet": "⛑️",
        "vest": "🦺",
        "gloves": "🧤",
        "goggles": "👓",
        "boots": "🥾"
    }

    items_en = ", ".join(f"{emoji_map.get(i, '🛡️')} {i.capitalize()}" for i in missing_items)
    items_fr = ", ".join(f"{emoji_map.get(i, '🛡️')} {i.capitalize()}" for i in missing_items)

    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = SENDER_EMAIL
    msg["To"] = ", ".join(RECIPIENTS)

    text = f"""
ALERT! Missing Personal Protective Equipment detected.
Missing: {', '.join(missing_items)}

ALERTE! Équipement de protection individuelle manquant.
Manquant: {', '.join(missing_items)}
"""

    image_cid = make_msgid(domain="ppe-alert")

    html = f"""
    <html>
      <body style="font-family: Arial; background:#f3f4f6; padding:20px;">
        <div style="max-width:700px; margin:auto; background:white; border-radius:12px; padding:20px; box-shadow:0 6px 18px rgba(0,0,0,0.1);">
          <h1 style="color:#b91c1c;">🚨 SAFETY ALERT — PPE Violation</h1>
          <h3 style="color:#333;">Missing Equipment (EN)</h3>
          <p style="font-size:16px;">{items_en}</p>

          <hr style="border:none; border-top:1px solid #eee; margin:18px 0;">

          <h3 style="color:#333;">Alerte de Sécurité — Équipement manquant (FR)</h3>
          <p style="font-size:16px;">{items_fr}</p>

          <p style="color:#666;">Please review the image below and ensure workers wear the required equipment.<br>
          Veuillez vérifier l'image ci-dessous et vous assurer que les travailleurs portent l'équipement requis.</p>

          <div style="text-align:center; margin-top:12px;">
            <img src="cid:{image_cid[1:-1]}" alt="violation" style="max-width:100%; border-radius:8px; border:1px solid #ddd;">
          </div>

          <p style="font-size:12px; color:#888;">Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
        </div>
      </body>
    </html>
    """

    msg.set_content(text)
    msg.add_alternative(html, subtype="html")

    try:
        with open(image_path, "rb") as f:
            img_data = f.read()
            mime_img = MIMEImage(img_data, _subtype="jpeg")
            mime_img.add_header("Content-ID", image_cid)
            mime_img.add_header("Content-Disposition", "inline", filename=os.path.basename(image_path))
            msg.get_payload().append(mime_img)
    except Exception as e:
        print("⚠️ Could not attach image:", e)

    try:
        with smtplib.SMTP_SSL("smtp.gmail.com", 465) as smtp:
            smtp.login(SENDER_EMAIL, APP_PASSWORD)
            smtp.send_message(msg)
        print("✅ Alert email sent successfully!")
    except Exception as e:
        print("❌ Email sending failed:", e)


def detect_from_frame(model, frame):
    """Run detection on a single frame and send alert if needed."""
    results = model.predict(source=frame, conf=CONFIDENCE, verbose=False)
    detected_labels = set()

    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])
            label = model.names[cls]
            detected_labels.add(label)

    missing = [item for item in REQUIRED_EQUIPMENT if item not in detected_labels]

    if missing:
        print(f"🚨 Missing PPE: {missing}")
        annotated = results[0].plot()
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        save_path = os.path.join(VIOLATIONS_DIR, f"ppe_violation_{timestamp}.jpg")
        cv2.imwrite(save_path, annotated)
        send_bilingual_alert(save_path, missing)
    else:
        print("✅ All PPE detected.")


def main():
    print("🔍 Loading model...")
    model = YOLO(MODEL_PATH)

    print("📡 Connecting to RTSP stream...")
    cap = cv2.VideoCapture(RTSP_URL)

    if not cap.isOpened():
        print("❌ Failed to open RTSP stream. Check camera URL or network.")
        return

    print("✅ Connected. Starting detection every 10 seconds...")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("⚠️ Failed to read frame from RTSP.")
                time.sleep(2)
                continue

            # Resize frame if too large
            frame = cv2.resize(frame, (640, 480))

            detect_from_frame(model, frame)
            print("⏳ Waiting 10 seconds for next capture...")
            time.sleep(CAPTURE_INTERVAL)

    except KeyboardInterrupt:
        print("\n🛑 Stopped by user.")

    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
