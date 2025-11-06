import os
import cv2
from datetime import datetime
from ultralytics import YOLO
import smtplib
from email.message import EmailMessage
from email.utils import make_msgid
from email.mime.image import MIMEImage

# ---------------- CONFIG ----------------
# Put your actual paths here
MODEL_PATH = r"C:\Users\ALQUDS\Desktop\takieddine\model\best.pt"
TEST_IMAGE_OR_FOLDER = r"C:\Users\ALQUDS\Desktop\takieddine\test_images\image1330.jpg"  # or folder path

# Required equipment names — must match your model's class names exactly
REQUIRED_EQUIPMENT = ["helmet", "vest", "gloves", "goggles", "boots"]

# Email (set real values or use env variables)
SENDER_EMAIL = "khelfat.takieddine@gmail.com"
# Option A (quick): paste the app password here (NOT recommended)
# APP_PASSWORD = "your_app_password_here"
# Option B (safer): set environment variable EMAIL_APP_PASSWORD and leave below as None
APP_PASSWORD = "wnsh kcyj nhqs efyb"
RECIPIENTS = [
    "takikhalfat3@gmail.com",
    "nedjai.rachid@gmail.com",
    "elarbiabderraouf@yahoo.fr"
]

# Detection confidence threshold
CONFIDENCE = 0.40

# Output folders
VIOLATIONS_DIR = "violations"
os.makedirs(VIOLATIONS_DIR, exist_ok=True)
# ----------------------------------------

def send_bilingual_alert(image_path, missing_items):
    """Send a styled bilingual (EN+FR) HTML email with inline image preview."""
    if APP_PASSWORD is None:
        print("❗ APP_PASSWORD not set. Set environment variable EMAIL_APP_PASSWORD or update APP_PASSWORD in the script.")
        return

    subject = "🚨 SAFETY ALERT — Missing Personal Protective Equipment / Alerte de Sécurité"
    # Build a readable list with emojis per item
    emoji_map = {
        "helmet": "⛑️",
        "vest": "🦺",
        "gloves": "🧤",
        "goggles": "👓",
        "boots": "🥾"
    }
    items_en = " , ".join(f"{emoji_map.get(i, '🛡️')} {i.capitalize()}" for i in missing_items)
    items_fr = " , ".join(f"{emoji_map.get(i, '🛡️')} {i.capitalize()}" for i in missing_items)  # same word list; translate if you want different labels

    # Create EmailMessage with related (HTML + inline image)
    msg = EmailMessage()
    msg['Subject'] = subject
    msg['From'] = SENDER_EMAIL
    msg['To'] = ", ".join(RECIPIENTS)

    # Plain text fallback
    text = f"""ALERT! Missing Personal Protective Equipment detected.
Missing: {', '.join(missing_items)}

ALERTE! Équipement de protection individuelle manquant.
Manquant: {', '.join(missing_items)}
"""

    # Inline image content-id
    image_cid = make_msgid(domain="ppe-alert")

    # HTML body (English + French)
    html = f"""
    <html>
      <body style="font-family: Arial, sans-serif; background:#f3f4f6; padding:20px;">
        <div style="max-width:700px; margin:0 auto; background:#fff; border-radius:12px; padding:20px; box-shadow:0 6px 18px rgba(0,0,0,0.08);">
          <h1 style="color:#b91c1c; margin-bottom:8px;">🚨 SAFETY ALERT — PPE Violation</h1>
          <h3 style="margin-top:0; color:#333;">Missing Personal Protective Equipment (EN)</h3>
          <p style="font-size:16px; color:#111;">{items_en}</p>

          <hr style="border:none; border-top:1px solid #eee; margin:18px 0;">

          <h3 style="margin:0; color:#333;">Alerte de Sécurité — Équipement manquant (FR)</h3>
          <p style="font-size:16px; color:#111;">{items_fr}</p>

          <div style="margin-top:16px;">
            <p style="font-size:13px; color:#666;">Please review the image below and ensure workers wear the required equipment.<br>
            Veuillez vérifier l'image ci-dessous et vous assurer que les travailleurs portent l'équipement requis.</p>
          </div>

          <div style="text-align:center; margin-top:12px;">
            <img src="cid:{image_cid[1:-1]}" alt="violation" style="max-width:100%; border-radius:8px; border:1px solid #ddd;">
          </div>

          <p style="font-size:12px; color:#888; margin-top:14px;">Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
        </div>
      </body>
    </html>
    """

    msg.set_content(text)
    msg.add_alternative(html, subtype='html')

    # Attach image inline
    try:
        with open(image_path, 'rb') as imgf:
            img_data = imgf.read()
            mime_img = MIMEImage(img_data, _subtype="jpeg")
            # set Content-ID to reference inline
            mime_img.add_header('Content-ID', image_cid)
            mime_img.add_header('Content-Disposition', 'inline', filename=os.path.basename(image_path))
            msg.get_payload().append(mime_img)
    except Exception as e:
        print(f"⚠️ Could not attach image: {e}")

    # Send email via SMTP_SSL
    try:
        with smtplib.SMTP_SSL('smtp.gmail.com', 465) as smtp:
            smtp.login(SENDER_EMAIL, APP_PASSWORD)
            smtp.send_message(msg)
        print("✅ Email alert sent to:", ", ".join(RECIPIENTS))
    except Exception as e:
        print("❌ Failed to send email:", e)


def detect_and_alert(model_path, source_path):
    # Load the model (Ultralytics YOLOv8)
    print("🔍 Loading model...")
    model = YOLO(model_path)

    print("📸 Running inference...")
    # Run prediction; save annotated images and get results object
    results = model.predict(source=source_path, save=True, conf=CONFIDENCE)

    # Collect detected labels from all results
    detected_labels = set()
    last_result = None
    for r in results:
        last_result = r
        for box in r.boxes:
            cls = int(box.cls[0])
            label = model.names[cls]
            detected_labels.add(label)

    # Compare with required equipment
    missing = [item for item in REQUIRED_EQUIPMENT if item not in detected_labels]

    if missing:
        print(f"🚨 Missing detected: {missing}")

        # save an annotated image (use result.plot() to get array with boxes)
        if last_result is not None:
            img_arr = last_result.plot()  # returns a numpy array (BGR)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            save_name = f"ppe_violation_{timestamp}.jpg"
            save_path = os.path.join(VIOLATIONS_DIR, save_name)
            # cv2.imwrite expects BGR, plot() already returns BGR for ultralytics
            cv2.imwrite(save_path, img_arr)
            print("💾 Violation image saved:", save_path)
        else:
            save_path = None
            print("⚠️ No annotated image available.")

        # send the bilingual HTML email with inline image
        if save_path:
            send_bilingual_alert(save_path, missing)
        else:
            send_bilingual_alert("", missing)
    else:
        print("✅ All Personal Protective Equipment detected. No email sent.")


if __name__ == "__main__":
    detect_and_alert(MODEL_PATH, TEST_IMAGE_OR_FOLDER)
