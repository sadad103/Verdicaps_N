import os
import cv2
import json
import time
import threading
import urllib.request
import numpy as np
import math

from dotenv import load_dotenv
import urllib.parse
from influxdb_client import InfluxDBClient, Point, WritePrecision
from influxdb_client.client.write_api import SYNCHRONOUS

from datetime import datetime, timedelta, timezone
from flask import (
    Flask,
    Response,
    jsonify,
    render_template_string,
    send_from_directory,
    request
)
from ultralytics import YOLO

# Muat .env sebelum membaca konfigurasi aplikasi.
load_dotenv()

try:
    from google import genai
except ImportError:
    genai = None


# =========================================================
# 1. KONFIGURASI
# =========================================================

CAMERA_URL = "rtsp://127.0.0.1:8554/verdicaps"  # Xiaomi C301 melalui go2rtc

MODEL_PATH = "best.pt"

CONFIDENCE = 0.40
IMAGE_SIZE = 320

# Jadwal foto otomatis setiap hari
AUTO_TIMES = [(7, 0), (12, 0), (16, 0)]
SCHEDULE_VERSION = 2

PHOTO_FOLDER = "foto_verdicaps"
HISTORY_FILE = "riwayat_verdicaps.json"
SCHEDULE_FILE = "jadwal_verdicaps.json"

LIVE_INTERVAL = 0.5
LIVE_AI_INTERVAL = 2.0  # Analisis YOLO otomatis setiap 2 detik saat live aktif

# Konfigurasi pemberitahuan dashboard
SOIL_DRY_THRESHOLD = float(os.getenv("SOIL_DRY_THRESHOLD", "30.0"))
NOTIFICATION_FILE = "notifikasi_verdicaps.json"
NOTIFICATION_LIMIT = 100
# Nama kelas penyakit mengikuti dataset Chili Plant Disease V4 dan alias Indonesia.
# Kelas sehat (healthy chili) sengaja tidak dimasukkan.
DISEASE_CLASSES = {
    "leaf curl", "leaf spot", "yellowish",
    "daun keriting", "daun menguning", "bercak daun",
    "daun_keriting", "daun_menguning", "bercak_daun"
}


def is_disease_class(class_name):
    """True hanya untuk kelas gejala/penyakit, bukan kelas sehat atau kosong."""
    normalized = " ".join(str(class_name or "").strip().lower().replace("_", " ").split())
    aliases = {" ".join(name.replace("_", " ").split()) for name in DISEASE_CLASSES}
    return normalized in aliases

os.makedirs(PHOTO_FOLDER, exist_ok=True)


# =========================================================
# KONFIGURASI INFLUXDB
# =========================================================

load_dotenv()

# Konfigurasi WhatsApp Fonnte (opsional; tidak memengaruhi fitur lain).
FONNTE_ENABLED = os.getenv("FONNTE_ENABLED", "false").strip().lower() == "true"
FONNTE_TOKEN = os.getenv("FONNTE_TOKEN", "").strip()
FONNTE_TARGET = os.getenv("FONNTE_TARGET", "").strip()
FONNTE_COOLDOWN = max(0, int(os.getenv("FONNTE_COOLDOWN", "1800")))
FONNTE_URL = "https://api.fonnte.com/send"

# Gemini API: API key disimpan di environment/.env, tidak di frontend.
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()

INFLUX_URL = os.getenv("INFLUX_URL", "http://localhost:5050")
INFLUX_TOKEN = os.getenv("INFLUX_TOKEN", "")
INFLUX_ORG = os.getenv("INFLUX_ORG", "verdicaps")
INFLUX_BUCKET = os.getenv("INFLUX_BUCKET", "monitoring")

influx_client = None
influx_write_api = None
influx_query_api = None

if INFLUX_TOKEN:
    try:
        influx_client = InfluxDBClient(
            url=INFLUX_URL,
            token=INFLUX_TOKEN,
            org=INFLUX_ORG,
            timeout=5000
        )
        influx_write_api = influx_client.write_api(
            write_options=SYNCHRONOUS
        )
        influx_query_api = influx_client.query_api()
        print("[INFLUXDB] Konfigurasi client berhasil dimuat")
    except Exception as error:
        print("[INFLUXDB INIT ERROR]", error)
else:
    print("[INFLUXDB] Token belum diatur. Periksa file .env")


def influx_ready():
    return all((influx_client, influx_write_api, influx_query_api,
                INFLUX_TOKEN, INFLUX_ORG, INFLUX_BUCKET))


def save_ai_result_to_influx(history_item):
    """Simpan metadata hasil YOLO. Kegagalan DB tidak menggagalkan deteksi."""
    if not influx_ready():
        print("[INFLUXDB] Lewati penyimpanan AI: konfigurasi belum lengkap")
        return False

    try:
        point = (
            Point("ai_detection")
            .tag("source", str(history_item["source"]))
            .tag("detection", str(history_item["detection"]))
            .field("confidence", float(history_item["confidence"]))
            .field("photo", str(history_item["photo"]))
            .time(datetime.now(timezone.utc), WritePrecision.S)
        )
        influx_write_api.write(
            bucket=INFLUX_BUCKET,
            org=INFLUX_ORG,
            record=point
        )
        print("[INFLUXDB] Hasil deteksi AI berhasil disimpan")
        return True
    except Exception as error:
        print("[INFLUXDB AI WRITE ERROR]", error)
        return False


# =========================================================
# 2. INISIALISASI FLASK DAN YOLO
# =========================================================

app = Flask(__name__)

print("Memuat model YOLO VERDICAPS...")
model = YOLO(MODEL_PATH)
print("Model YOLO berhasil dimuat!")


# =========================================================
# 3. VARIABEL SISTEM
# =========================================================

camera_frame_lock = threading.Lock()
camera_thread_lock = threading.Lock()
latest_camera_frame = None
camera_thread = None
analysis_lock = threading.Lock()
live_ai_lock = threading.Lock()
live_ai_active = False
live_ai_thread = None

# Frame hasil YOLO terbaru untuk ditampilkan langsung pada video live.
live_annotated_lock = threading.Lock()
latest_live_annotated_frame = None

latest_status = {
    "detection": "Belum ada pemeriksaan",
    "confidence": 0,
    "status": "Menunggu pengambilan foto",
    "source": "-",
    "time": "-",
    "photo": None,
    "next_photo": None
}


# =========================================================
# 4. FUNGSI JADWAL
# =========================================================

def current_time():
    return datetime.now()


def format_time(value):
    return value.strftime("%d-%m-%Y %H:%M:%S")


def next_scheduled_time(after_time=None):

    if after_time is None:
        after_time = current_time()

    for hour, minute in AUTO_TIMES:

        candidate = after_time.replace(
            hour=hour,
            minute=minute,
            second=0,
            microsecond=0
        )

        if candidate > after_time:
            return candidate

    tomorrow = after_time + timedelta(days=1)

    return tomorrow.replace(
        hour=AUTO_TIMES[0][0],
        minute=AUTO_TIMES[0][1],
        second=0,
        microsecond=0
    )


def save_schedule(next_time):

    with open(
        SCHEDULE_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            {
                "schedule_version": SCHEDULE_VERSION,
                "next_photo": next_time.isoformat()
            },
            file,
            indent=4
        )


def get_next_schedule():

    if os.path.exists(SCHEDULE_FILE):

        try:

            with open(
                SCHEDULE_FILE,
                "r",
                encoding="utf-8"
            ) as file:

                data = json.load(file)

            saved_time = datetime.fromisoformat(
                data["next_photo"]
            )

            if (
                data.get("schedule_version") == SCHEDULE_VERSION
                and saved_time > current_time()
            ):
                return saved_time

        except Exception:
            pass

    next_time = next_scheduled_time()
    save_schedule(next_time)

    return next_time


next_photo_time = get_next_schedule()

latest_status["next_photo"] = format_time(
    next_photo_time
)


# =========================================================
# 5. RIWAYAT PEMERIKSAAN
# =========================================================

def load_history():
    """Membaca riwayat valid dan menyaring entri lama yang rusak/undefined."""
    if not os.path.exists(HISTORY_FILE):
        return []

    try:
        with open(HISTORY_FILE, "r", encoding="utf-8") as file:
            data = json.load(file)

        if not isinstance(data, list):
            return []

        valid_history = []
        for item in data:
            if not isinstance(item, dict):
                continue

            time_value = item.get("time")
            source_value = item.get("source")
            detection_value = item.get("detection")
            photo_value = item.get("photo")

            # Sembunyikan data lama yang berisi undefined/kosong/tidak lengkap.
            required_values = (time_value, source_value, detection_value, photo_value)
            if any(value is None or str(value).strip().lower() in ("", "undefined", "null")
                   for value in required_values):
                continue

            try:
                confidence = float(item.get("confidence", 0))
            except (TypeError, ValueError):
                confidence = 0.0

            clean_item = dict(item)
            clean_item["confidence"] = round(confidence, 2)
            valid_history.append(clean_item)

        return valid_history

    except Exception as error:
        print("[RIWAYAT] Gagal membaca riwayat:", error)
        return []


def save_history(history):

    with open(
        HISTORY_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            history,
            file,
            indent=4,
            ensure_ascii=False
        )


# =========================================================
# PEMBERITAHUAN DASHBOARD
# =========================================================

notification_lock = threading.Lock()
soil_alert_active = False

# Pengendali jeda notifikasi WhatsApp per jenis peringatan.
fonnte_lock = threading.Lock()
fonnte_last_sent = {}


def _send_fonnte_message(message, event_key):
    """Mengirim satu pesan teks melalui Fonnte tanpa membocorkan token."""
    if not FONNTE_ENABLED:
        print("[FONNTE] Notifikasi nonaktif (FONNTE_ENABLED bukan true)")
        return False

    if not FONNTE_TOKEN or not FONNTE_TARGET:
        print("[FONNTE] Gagal: FONNTE_TOKEN atau FONNTE_TARGET belum diatur")
        return False

    now = time.time()
    with fonnte_lock:
        last_sent = fonnte_last_sent.get(event_key, 0)
        if now - last_sent < FONNTE_COOLDOWN:
            print(f"[FONNTE] Notifikasi {event_key} dilewati karena cooldown")
            return False
        # Catat percobaan untuk mencegah pesan beruntun ketika API bermasalah.
        fonnte_last_sent[event_key] = now

    payload = urllib.parse.urlencode({
        "target": FONNTE_TARGET,
        "message": message
    }).encode("utf-8")

    req = urllib.request.Request(
        FONNTE_URL,
        data=payload,
        headers={
            "Authorization": FONNTE_TOKEN,
            "Content-Type": "application/x-www-form-urlencoded"
        },
        method="POST"
    )

    try:
        with urllib.request.urlopen(req, timeout=15) as response:
            response_text = response.read().decode("utf-8", errors="replace")
            try:
                result = json.loads(response_text)
            except json.JSONDecodeError:
                result = {"response": response_text[:300]}

            if response.status == 200 and result.get("status") is not False:
                print(f"[FONNTE] Pesan {event_key} berhasil diteruskan ke API")
                return True

            print(f"[FONNTE] API menolak pesan {event_key}: {str(result)[:300]}")
            return False

    except Exception as error:
        print(f"[FONNTE ERROR] Pengiriman {event_key} gagal: {error}")
        return False


def send_fonnte_async(message, event_key):
    """Jalankan pengiriman di thread terpisah agar proses sensor/YOLO tidak tertahan."""
    if not FONNTE_ENABLED:
        return
    worker = threading.Thread(
        target=_send_fonnte_message,
        args=(message, event_key),
        daemon=True,
        name=f"Fonnte-{event_key}"
    )
    worker.start()


def notify_fonnte_disease(class_name, confidence, timestamp):
    message = (
        "PERINGATAN VERDICAPS\\n\\n"
        "YOLO mendeteksi indikasi gejala pada tanaman cabai.\\n"
        f"Kelas: {class_name}\\n"
        f"Confidence: {confidence:.2f}%\\n"
        f"Waktu: {timestamp}\\n\\n"
        "Silakan periksa tanaman secara langsung melalui dashboard VERDICAPS."
    )
    send_fonnte_async(message, "disease")


def notify_fonnte_soil(moisture):
    message = (
        "PERINGATAN VERDICAPS - KELEMBAPAN TANAH\\n\\n"
        f"Kelembapan tanah saat ini: {moisture:.1f}%\\n"
        f"Batas minimum: {SOIL_DRY_THRESHOLD:.1f}%\\n\\n"
        "Periksa kondisi tanah dan kebutuhan penyiraman."
    )
    send_fonnte_async(message, "soil")


def load_notifications():
    if not os.path.exists(NOTIFICATION_FILE):
        return []
    try:
        with open(NOTIFICATION_FILE, "r", encoding="utf-8") as file:
            data = json.load(file)
        return data if isinstance(data, list) else []
    except Exception as error:
        print("[NOTIFIKASI] Gagal membaca riwayat:", error)
        return []


def add_notification(category, title, message, severity="warning"):
    item = {
        "time": format_time(current_time()),
        "category": category,
        "title": title,
        "message": message,
        "severity": severity
    }
    with notification_lock:
        notifications = load_notifications()
        notifications.insert(0, item)
        notifications = notifications[:NOTIFICATION_LIMIT]
        with open(NOTIFICATION_FILE, "w", encoding="utf-8") as file:
            json.dump(notifications, file, indent=4, ensure_ascii=False)
    print(f"[NOTIFIKASI] {title}: {message}")


def check_soil_notification(moisture):
    global soil_alert_active
    if moisture < SOIL_DRY_THRESHOLD and not soil_alert_active:
        add_notification(
            "soil_moisture",
            "Kelembapan tanah rendah",
            f"Kelembapan tanah {moisture:.1f}%, di bawah batas {SOIL_DRY_THRESHOLD:.0f}%.",
            "danger"
        )
        notify_fonnte_soil(moisture)
        soil_alert_active = True
    elif moisture >= SOIL_DRY_THRESHOLD:
        soil_alert_active = False


# =========================================================
# 6. MEMBACA XIAOMI C301 DI BACKGROUND
# =========================================================

def camera_reader_worker():
    """Membaca RTSP terus-menerus dan menyimpan frame terbaru."""
    global latest_camera_frame

    while True:
        cap = None
        try:
            cap = cv2.VideoCapture(CAMERA_URL)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            if not cap.isOpened():
                print("[KAMERA] Gagal terhubung ke Xiaomi C301. Coba lagi 3 detik...")
                time.sleep(3)
                continue

            print("[KAMERA] Xiaomi C301 terhubung melalui go2rtc")

            frame_count = 0
            while True:
                success, frame = cap.read()
                if not success or frame is None:
                    print("[KAMERA] Pembacaan frame terputus. Menghubungkan ulang...")
                    break

                with camera_frame_lock:
                    latest_camera_frame = frame.copy()

                frame_count += 1
                if frame_count == 1:
                    print(f"[KAMERA] Frame pertama diterima: {frame.shape[1]}x{frame.shape[0]}")

        except Exception as error:
            print("[KAMERA ERROR]", error)

        finally:
            if cap is not None:
                cap.release()

        time.sleep(2)


def get_camera_frame():
    """Mengambil salinan frame terakhir tanpa menunggu pembacaan RTSP."""
    global camera_thread

    # Pastikan hanya satu thread pembaca kamera yang berjalan.
    with camera_thread_lock:
        if camera_thread is None or not camera_thread.is_alive():
            camera_thread = threading.Thread(
                target=camera_reader_worker,
                daemon=True,
                name="XiaomiC301Reader"
            )
            camera_thread.start()

    with camera_frame_lock:
        if latest_camera_frame is None:
            raise Exception("Menunggu frame pertama dari Xiaomi C301")
        return latest_camera_frame.copy()


def live_ai_worker():
    """Menjalankan YOLO berkala selama mode live kamera aktif.

    Mode live memperbarui hasil deteksi pada dashboard, tetapi tidak menyimpan
    satu riwayat baru setiap 2 detik agar file riwayat tidak membengkak.
    Riwayat tetap dicatat melalui pemeriksaan manual dan foto otomatis terjadwal.
    """
    global live_ai_active

    print("[LIVE AI] Deteksi otomatis dimulai")
    while True:
        with live_ai_lock:
            if not live_ai_active:
                break

        if analysis_lock.acquire(blocking=False):
            try:
                frame = get_camera_frame()
                results = model.predict(
                    source=frame,
                    conf=CONFIDENCE,
                    imgsz=IMAGE_SIZE,
                    verbose=False
                )
                result = results[0]
                # Gambar bounding box dan label YOLO pada frame live.
                annotated_frame = result.plot()
                with live_annotated_lock:
                    global latest_live_annotated_frame
                    latest_live_annotated_frame = annotated_frame.copy()

                detection_name = "Tidak terdeteksi"
                confidence_value = 0.0

                if len(result.boxes) > 0:
                    best_index = int(result.boxes.conf.argmax().item())
                    confidence_value = float(result.boxes.conf[best_index].item())
                    class_id = int(result.boxes.cls[best_index].item())
                    detection_name = result.names[class_id]

                latest_status.update({
                    "detection": detection_name,
                    "confidence": round(confidence_value * 100, 2),
                    "status": "Deteksi AI live aktif",
                    "source": "live",
                    "time": format_time(current_time())
                })
            except Exception as error:
                latest_status["status"] = "Live AI: " + str(error)
                print("[LIVE AI ERROR]", error)
            finally:
                analysis_lock.release()
        time.sleep(LIVE_AI_INTERVAL)

    print("[LIVE AI] Deteksi otomatis dihentikan")


def start_live_ai():
    global live_ai_active, live_ai_thread
    with live_ai_lock:
        if live_ai_active and live_ai_thread is not None and live_ai_thread.is_alive():
            return False
        live_ai_active = True
        with live_annotated_lock:
            global latest_live_annotated_frame
            latest_live_annotated_frame = None
        live_ai_thread = threading.Thread(
            target=live_ai_worker,
            daemon=True,
            name="VerdicapsLiveAI"
        )
        live_ai_thread.start()
        return True


def stop_live_ai():
    global live_ai_active, latest_live_annotated_frame
    with live_ai_lock:
        was_active = live_ai_active
        live_ai_active = False
    with live_annotated_lock:
        latest_live_annotated_frame = None
    if was_active:
        latest_status["status"] = "Live video dihentikan"


# =========================================================
# 7. LIVE VIDEO MJPEG
# =========================================================

def generate_frames():

    print("[VERDICAPS] Live video dimulai")

    while True:

        try:

            # Ambil frame kamera terbaru.
            frame = None
            for _ in range(50):
                try:
                    frame = get_camera_frame()
                    break
                except Exception:
                    time.sleep(0.2)

            if frame is None:
                print("[LIVE VIDEO] Belum menerima frame dari kamera")
                time.sleep(1)
                continue

            # Saat Live AI aktif, tampilkan frame yang sudah diberi bounding box YOLO.
            with live_ai_lock:
                ai_is_active = live_ai_active
            if ai_is_active:
                with live_annotated_lock:
                    if latest_live_annotated_frame is not None:
                        frame = latest_live_annotated_frame.copy()

            success, buffer = cv2.imencode(
                ".jpg",
                frame,
                [int(cv2.IMWRITE_JPEG_QUALITY), 80]
            )

            if not success:
                time.sleep(LIVE_INTERVAL)
                continue

            frame_bytes = buffer.tobytes()

            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n"
                b"Cache-Control: no-cache\r\n\r\n"
                + frame_bytes
                + b"\r\n"
            )

            time.sleep(LIVE_INTERVAL)

        except GeneratorExit:

            print("[VERDICAPS] Live video dihentikan")
            break

        except Exception as error:

            print("[LIVE VIDEO ERROR]", error)
            time.sleep(1)


# =========================================================
# GEMINI: ANALISIS FOTO HASIL PENGAMBILAN KAMERA
# =========================================================
def analyze_capture_with_gemini(frame, detection_name, confidence_value, soil_context=None):
    """Kirim gambar asli (tanpa bounding box) ke Gemini untuk panduan awal."""
    if genai is None:
        return "Analisis Gemini tidak tersedia: SDK google-genai belum terpasang."
    if not GEMINI_API_KEY:
        return "Analisis Gemini belum dijalankan: GEMINI_API_KEY belum diatur pada file .env."

    try:
        from google.genai import types
        ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        if not ok:
            raise RuntimeError("Gagal mengubah foto kamera menjadi JPEG")
        image_part = types.Part.from_bytes(data=encoded.tobytes(), mime_type="image/jpeg")
        prompt = (
            "Kamu adalah VERDICAPS AI, asisten edukasi budidaya cabai. Analisis foto tanaman cabai ini. "
            "Hasil deteksi YOLO: " + str(detection_name) + "; confidence: " + str(round(confidence_value * 100, 2)) + "%. "
            "Data kelembapan tanah (jika tersedia): " + json.dumps(soil_context or {}, ensure_ascii=False) + ". "
            "Berikan jawaban dalam bahasa Indonesia dengan format: 1) Ringkasan kondisi visual foto; "
            "2) Gejala yang tampak dan bagian tanaman yang perlu diperiksa; 3) Kemungkinan penyebab, "
            "dengan penegasan bahwa foto tidak cukup untuk memastikan diagnosis; 4) Langkah penanganan awal "
            "yang aman dan praktis; 5) Pencegahan dan hal yang harus dihindari; 6) Kapan perlu meminta bantuan "
            "penyuluh/laboratorium. Jangan mengarang dosis atau merekomendasikan pestisida spesifik tanpa "
            "identifikasi penyebab. Jika foto tidak jelas atau tidak menunjukkan daun cabai, katakan dengan jujur. "
            "Jangan menganggap label YOLO pasti benar; bandingkan dengan bukti visual pada foto."
        )
        client = genai.Client(api_key=GEMINI_API_KEY)
        try:
            response = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=[prompt, image_part]
            )
            answer = (response.text or "").strip()
            return answer or "Gemini tidak mengembalikan hasil analisis."
        finally:
            client.close()
    except Exception as error:
        print("[GEMINI PHOTO ANALYSIS ERROR]", error)
        return "Analisis Gemini gagal. Periksa API key, kuota, nama model, dan koneksi internet. Detail: " + str(error)[:300]


# =========================================================
# 8. ANALISIS FOTO DENGAN YOLO
# =========================================================

def capture_and_detect(source="manual"):

    global next_photo_time

    if not analysis_lock.acquire(blocking=False):

        return False, "Proses analisis sedang berjalan"

    try:

        latest_status["status"] = (
            "Mengambil foto dari kamera"
        )

        frame = get_camera_frame()

        latest_status["status"] = (
            "Sedang menganalisis foto"
        )

        results = model.predict(
            source=frame,
            conf=CONFIDENCE,
            imgsz=IMAGE_SIZE,
            verbose=False
        )

        result = results[0]

        annotated_frame = result.plot()

        detection_name = "Tidak terdeteksi"
        confidence_value = 0.0
        disease_detected = False

        # Pilih deteksi penyakit dengan confidence tertinggi jika ada.
        # Jika tidak ada penyakit, tetap tampilkan deteksi terbaik (misalnya healthy chili).
        if len(result.boxes) > 0:
            class_names = result.names
            candidates = []
            for index in range(len(result.boxes)):
                class_id = int(result.boxes.cls[index].item())
                class_name = class_names[class_id]
                confidence = float(result.boxes.conf[index].item())
                if is_disease_class(class_name):
                    candidates.append((confidence, class_name))

            if candidates:
                confidence_value, detection_name = max(candidates, key=lambda item: item[0])
                disease_detected = True
            else:
                best_index = int(result.boxes.conf.argmax().item())
                confidence_value = float(result.boxes.conf[best_index].item())
                class_id = int(result.boxes.cls[best_index].item())
                detection_name = class_names[class_id]

        gemini_analysis = (
            "Menunggu analisis Gemini..." if disease_detected
            else "Tidak dikirim ke Gemini karena YOLO tidak mendeteksi gejala penyakit."
        )

        timestamp = current_time()
        filename = "verdicaps_" + timestamp.strftime("%Y%m%d_%H%M%S_%f") + ".jpg"
        photo_path = os.path.join(PHOTO_FOLDER, filename)

        # Simpan foto beranotasi ke Log Foto; Gemini menerima frame asli tanpa kotak YOLO.
        saved = cv2.imwrite(photo_path, annotated_frame)
        if not saved:
            raise Exception("Foto gagal disimpan")

        history = load_history()
        history_item = {
            "time": format_time(timestamp),
            "source": source,
            "detection": detection_name,
            "confidence": round(confidence_value * 100, 2),
            "photo": filename,
            "disease_detected": disease_detected,
            "gemini_analysis": gemini_analysis
        }
        history.insert(0, history_item)
        history = history[:100]
        save_history(history)

        # Berlaku sama untuk foto manual maupun foto otomatis terjadwal.
        # Hanya kelas penyakit yang dikirim ke Gemini; healthy/no detection dilewati.
        if disease_detected:
            latest_status["status"] = "Gejala terdeteksi YOLO; mengirim foto ke Gemini"
            try:
                gemini_analysis = analyze_capture_with_gemini(
                    frame, detection_name, confidence_value,
                    {"keterangan": "Data sensor tidak dilampirkan pada analisis foto ini."}
                )
            except Exception as gemini_error:
                print("[GEMINI PHOTO ANALYSIS ERROR]", gemini_error)
                gemini_analysis = "Analisis Gemini gagal: " + str(gemini_error)[:250]
            history_item["gemini_analysis"] = gemini_analysis
            history_item["gemini_analyzed_at"] = format_time(current_time())
            history[0] = history_item
            save_history(history)

        # Simpan metadata hasil YOLO ke InfluxDB (opsional; tidak menghentikan proses)
        save_ai_result_to_influx(history_item)

        # Peringatan hanya untuk kelas gejala yang telah ditentukan.
        if disease_detected:
            add_notification(
                "ai_detection",
                "Gejala tanaman terdeteksi",
                f"YOLO mendeteksi {detection_name} dengan confidence {confidence_value * 100:.1f}%.",
                "danger"
            )
            notify_fonnte_disease(
                detection_name,
                confidence_value * 100,
                format_time(timestamp)
            )

        if source == "otomatis":

            next_photo_time = next_scheduled_time(
                current_time()
            )

            save_schedule(next_photo_time)

        latest_status.update({

            "detection": detection_name,

            "confidence": round(
                confidence_value * 100,
                2
            ),

            "status": "Analisis selesai",

            "source": source,

            "time": format_time(timestamp),

            "photo": filename,

            "gemini_analysis": gemini_analysis,

            "next_photo": format_time(
                next_photo_time
            )

        })

        print(
            f"[VERDICAPS] {source}: "
            f"{detection_name} "
            f"({confidence_value * 100:.2f}%)"
        )

        return True, history_item

    except Exception as error:

        latest_status["status"] = (
            "Terjadi kesalahan: " + str(error)
        )

        print("[ANALISIS ERROR]", error)

        return False, str(error)

    finally:

        analysis_lock.release()


# =========================================================
# 9. FOTO OTOMATIS
# =========================================================

def automatic_photo_worker():

    global next_photo_time

    print(
        "[VERDICAPS] Jadwal foto otomatis aktif: "
        "07.00, 12.00, 16.00"
    )

    print(
        "[VERDICAPS] Foto otomatis berikutnya:",
        format_time(next_photo_time)
    )

    while True:

        try:

            if current_time() >= next_photo_time:

                print(
                    "[VERDICAPS] Mengambil foto otomatis..."
                )

                success, result = capture_and_detect(
                    source="otomatis"
                )

                if not success:

                    print(
                        "[VERDICAPS] Foto otomatis gagal:",
                        result
                    )

                    time.sleep(300)
                    continue

        except Exception as error:

            print("[SCHEDULER ERROR]", error)

        time.sleep(10)


# =========================================================
# 10. HTML DASHBOARD
# =========================================================

HTML = r"""
<!DOCTYPE html>
<html lang="id">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>VERDICAPS — Smart Chili Monitoring</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">
<style>
:root {
  --green: #166534;
  --green-mid: #15803d;
  --green-light: #22c55e;
  --deep: #0f2419;
  --deep-2: #163324;
  --bg: #f6f8f7;
  --panel: #ffffff;
  --panel-alt: #f9fbfa;
  --text: #14211a;
  --muted: #64746b;
  --line: #e4ebe6;
  --soft: #ebf5ee;
  --red: #dc2626;
  --red-soft: #fef2f2;
  --amber: #d97706;
  --shadow-sm: 0 1px 4px rgba(15, 36, 25, 0.04);
  --shadow: 0 8px 24px rgba(15, 36, 25, 0.05);
  --shadow-hover: 0 12px 30px rgba(15, 36, 25, 0.08);
  --radius: 16px;
}

:root[data-theme="dark"] {
  --green: #4ade80;
  --green-mid: #22c55e;
  --green-light: #4ade80;
  --bg: #0d1411;
  --panel: #141f1a;
  --panel-alt: #192620;
  --text: #edf3ef;
  --muted: #93a39a;
  --line: #23332b;
  --soft: #1b3025;
  --red: #f87171;
  --red-soft: rgba(239, 68, 68, 0.14);
  --amber: #fbbf24;
  --shadow-sm: 0 1px 4px rgba(0, 0, 0, 0.25);
  --shadow: 0 8px 24px rgba(0, 0, 0, 0.32);
  --shadow-hover: 0 12px 30px rgba(0, 0, 0, 0.42);
}

* { box-sizing: border-box; }
body {
  margin: 0;
  background: var(--bg);
  color: var(--text);
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
  font-feature-settings: "cv02", "cv03", "cv04", "cv11";
  -webkit-font-smoothing: antialiased;
  line-height: 1.5;
}

.app { min-height: 100vh; }

/* SIDEBAR */
.sidebar {
  position: fixed;
  inset: 0 auto 0 0;
  width: 256px;
  background: linear-gradient(180deg, #0f2419 0%, #0a1911 100%);
  color: #eaf2ed;
  padding: 24px 16px;
  display: flex;
  flex-direction: column;
  z-index: 30;
  border-right: 1px solid rgba(255, 255, 255, 0.07);
}

.brand {
  display: flex;
  align-items: center;
  gap: 12px;
  padding: 2px 8px 22px;
  border-bottom: 1px solid rgba(255, 255, 255, 0.08);
}

.brand-mark {
  width: 44px;
  height: 44px;
  border-radius: 13px;
  background: linear-gradient(145deg, #1b432e, #0e261a);
  border: 1px solid rgba(255, 255, 255, 0.14);
  display: grid;
  place-items: center;
  box-shadow: 0 6px 16px rgba(0, 0, 0, 0.25);
  flex-shrink: 0;
}

.brand-mark svg {
  width: 30px;
  height: 30px;
}

.brand strong {
  display: block;
  font-size: 16.5px;
  font-weight: 700;
  letter-spacing: 0.06em;
  color: #ffffff;
}

.brand small {
  display: block;
  color: #8eb89f;
  font-size: 9.5px;
  font-weight: 600;
  letter-spacing: 0.14em;
  margin-top: 2px;
}

.nav-label {
  font-size: 10px;
  font-weight: 600;
  color: #7ea38d;
  letter-spacing: 0.12em;
  padding: 22px 12px 8px;
}

.nav { display: grid; gap: 4px; }

.nav button {
  width: 100%;
  border: 0;
  background: transparent;
  color: #b5c9bd;
  text-align: left;
  padding: 10px 12px;
  border-radius: 10px;
  font-family: inherit;
  font-size: 13px;
  font-weight: 500;
  display: flex;
  align-items: center;
  gap: 11px;
  cursor: pointer;
  position: relative;
  transition: background 0.18s ease, color 0.18s ease;
}

.nav button .ico {
  width: 26px;
  height: 26px;
  border-radius: 7px;
  background: rgba(255, 255, 255, 0.04);
  display: grid;
  place-items: center;
  font-size: 13px;
  transition: background 0.18s ease, color 0.18s ease;
}

.nav button:hover {
  background: rgba(255, 255, 255, 0.06);
  color: #ffffff;
}

.nav button.active {
  background: rgba(255, 255, 255, 0.1);
  color: #ffffff;
  font-weight: 600;
}

.nav button.active::before {
  content: "";
  position: absolute;
  left: 0;
  top: 24%;
  bottom: 24%;
  width: 3px;
  border-radius: 0 3px 3px 0;
  background: #4ade80;
}

.nav button.active .ico {
  background: #16a34a;
  color: #ffffff;
}

.side-foot {
  margin-top: auto;
  border-top: 1px solid rgba(255, 255, 255, 0.08);
  padding: 16px 8px 0;
  color: #8ea898;
  font-size: 11px;
  line-height: 1.6;
}

.side-foot strong {
  color: #dcebe2;
  font-weight: 600;
  display: block;
  margin-bottom: 2px;
}

/* MAIN & TOPBAR */
.main { margin-left: 256px; min-height: 100vh; }

.topbar {
  height: 70px;
  background: rgba(255, 255, 255, 0.85);
  backdrop-filter: blur(12px);
  -webkit-backdrop-filter: blur(12px);
  border-bottom: 1px solid var(--line);
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 0 32px;
  position: sticky;
  top: 0;
  z-index: 20;
}

:root[data-theme="dark"] .topbar {
  background: rgba(20, 31, 26, 0.85);
}

.crumb {
  font-size: 13px;
  font-weight: 500;
  color: var(--muted);
  display: flex;
  align-items: center;
  gap: 6px;
}

.crumb strong {
  color: var(--text);
  font-size: 14px;
  font-weight: 600;
}

.top-right { display: flex; align-items: center; gap: 10px; }

.pill-badge {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  background: var(--soft);
  color: var(--green);
  border: 1px solid rgba(22, 101, 52, 0.14);
  border-radius: 999px;
  padding: 6px 12px;
  font-size: 11px;
  font-weight: 600;
  letter-spacing: 0.03em;
}

.pill-badge .dot {
  width: 6px;
  height: 6px;
  border-radius: 50%;
  background: var(--green-light);
}

.theme-toggle {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  border: 1px solid var(--line);
  background: var(--panel);
  color: var(--text);
  border-radius: 999px;
  padding: 6px 12px;
  font-family: inherit;
  font-size: 11.5px;
  font-weight: 500;
  cursor: pointer;
  transition: border-color 0.18s ease, background 0.18s ease;
}

.theme-toggle:hover {
  border-color: var(--green-mid);
  background: var(--panel-alt);
}

.avatar {
  width: 34px;
  height: 34px;
  border-radius: 10px;
  background: var(--deep);
  color: #ffffff;
  display: grid;
  place-items: center;
  font-weight: 600;
  font-size: 13px;
}

/* CONTENT & HEADERS */
.content { max-width: 1440px; margin: auto; padding: 28px 32px 52px; }
.page { display: none; animation: fadeIn 0.2s ease; }
.page.active { display: block; }

@keyframes fadeIn {
  from { opacity: 0; transform: translateY(4px); }
  to { opacity: 1; transform: translateY(0); }
}

.page-head {
  display: flex;
  align-items: flex-end;
  justify-content: space-between;
  gap: 16px;
  margin-bottom: 24px;
}

.eyebrow {
  color: var(--green);
  font-size: 10.5px;
  font-weight: 600;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  margin-bottom: 4px;
}

.page-head h1 {
  font-size: 23px;
  font-weight: 600;
  letter-spacing: -0.025em;
  margin: 0 0 4px;
  color: var(--text);
}

.page-head p {
  margin: 0;
  color: var(--muted);
  font-size: 13px;
}

/* METRIC CARDS */
.cards {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 16px;
  margin-bottom: 18px;
}

.metric, .panel {
  background: var(--panel);
  border: 1px solid var(--line);
  border-radius: var(--radius);
  box-shadow: var(--shadow);
  transition: box-shadow 0.2s ease, border-color 0.2s ease;
}

.metric { padding: 18px 20px; }

.metric:hover, .panel:hover {
  box-shadow: var(--shadow-hover);
  border-color: rgba(22, 163, 74, 0.28);
}

.metric-top {
  display: flex;
  justify-content: space-between;
  align-items: center;
  color: var(--muted);
  font-size: 12px;
  font-weight: 500;
}

.metric-icon {
  width: 34px;
  height: 34px;
  display: grid;
  place-items: center;
  background: var(--soft);
  color: var(--green);
  border-radius: 10px;
  font-size: 15px;
}

.metric h2 {
  font-size: 23px;
  font-weight: 600;
  font-variant-numeric: tabular-nums;
  letter-spacing: -0.02em;
  margin: 12px 0 4px;
  color: var(--text);
  overflow-wrap: anywhere;
}

.metric small {
  font-size: 11.5px;
  color: var(--muted);
  display: block;
}

/* PANELS & GRIDS */
.panel { padding: 20px 22px; margin-bottom: 18px; }

.panel-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  margin-bottom: 16px;
}

.panel h3 {
  font-size: 15px;
  font-weight: 600;
  letter-spacing: -0.01em;
  margin: 0;
  color: var(--text);
}

.sub { font-size: 12px; color: var(--muted); margin-top: 3px; }
.two-col { display: grid; grid-template-columns: minmax(0, 1.35fr) minmax(300px, 0.95fr); gap: 18px; }
.three-col { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 14px; }

/* BUTTONS */
.btn {
  border: 0;
  border-radius: 10px;
  padding: 9px 15px;
  background: var(--green-mid);
  color: #ffffff;
  font-family: inherit;
  font-weight: 600;
  font-size: 12.5px;
  cursor: pointer;
  display: inline-flex;
  align-items: center;
  gap: 6px;
  transition: background 0.18s ease, opacity 0.18s ease;
}

.btn:hover { background: var(--green); }

.btn.light {
  background: var(--soft);
  color: var(--green);
  border: 1px solid rgba(22, 101, 52, 0.12);
}

.btn.light:hover { background: rgba(22, 163, 74, 0.14); }
.btn.red { background: var(--red); }
.btn.red:hover { opacity: 0.9; }
.btn:disabled { opacity: 0.5; cursor: not-allowed; }
.actions { display: flex; gap: 9px; flex-wrap: wrap; margin-top: 14px; }

/* CAMERA & MEDIA */
.camera-screen {
  background: #0d1410;
  border: 1px solid var(--line);
  border-radius: 12px;
  min-height: 300px;
  overflow: hidden;
  display: flex;
  align-items: center;
  justify-content: center;
}

.camera-screen img { width: 100%; max-height: 540px; object-fit: contain; }
.home-camera-screen { min-height: 265px; }
.home-camera-screen img, .home-media-grid .photo-preview { height: 285px; max-height: 285px; object-fit: contain; }

.camera-placeholder { text-align: center; color: #8ea396; padding: 34px; font-size: 12.5px; }
.camera-placeholder span {
  width: 48px;
  height: 48px;
  border-radius: 12px;
  background: rgba(255, 255, 255, 0.05);
  display: grid;
  place-items: center;
  font-size: 20px;
  margin: 0 auto 10px;
  color: #4ade80;
}

.photo-preview {
  width: 100%;
  border-radius: 12px;
  border: 1px solid var(--line);
  display: none;
  max-height: 340px;
  object-fit: contain;
  background: var(--panel-alt);
}

.status-box {
  padding: 13px 15px;
  border-radius: 12px;
  background: var(--panel-alt);
  border: 1px solid var(--line);
  margin-bottom: 10px;
}

.status-box label {
  font-size: 11px;
  font-weight: 500;
  color: var(--muted);
  display: block;
  margin-bottom: 4px;
}

.status-box strong {
  font-size: 13.5px;
  font-weight: 600;
  color: var(--text);
  overflow-wrap: anywhere;
}

.message { font-size: 12.5px; color: var(--muted); margin: 11px 0 0; }

/* BADGES */
.online {
  background: var(--soft);
  color: var(--green);
  border: 1px solid rgba(22, 101, 52, 0.16);
  border-radius: 999px;
  padding: 5px 11px;
  font-size: 10.5px;
  font-weight: 600;
  letter-spacing: 0.03em;
}

.online.is-live {
  background: var(--red-soft);
  color: var(--red);
  border-color: rgba(220, 38, 38, 0.25);
}

/* CHART, TABLES, INPUTS */
select, textarea {
  border: 1px solid var(--line);
  border-radius: 10px;
  padding: 9px 12px;
  background: var(--panel-alt);
  color: var(--text);
  font-family: inherit;
  font-size: 12.5px;
}

select:focus, textarea:focus {
  outline: none;
  border-color: var(--green-mid);
}

.chart-wrap { height: 285px; position: relative; }
.chart-wrap canvas { width: 100%; height: 100%; display: block; }
.chart-note { font-size: 11.5px; color: var(--muted); margin-top: 9px; }

.table-wrap { overflow: auto; }
table { width: 100%; border-collapse: collapse; min-width: 620px; font-size: 12.5px; font-variant-numeric: tabular-nums; }
th, td { text-align: left; padding: 13px 11px; border-bottom: 1px solid var(--line); white-space: nowrap; }
th { color: var(--muted); font-size: 11px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.05em; background: var(--panel-alt); }
tr:hover td { background: var(--panel-alt); }
a { color: var(--green); font-weight: 600; text-decoration: none; }
a:hover { text-decoration: underline; }

/* NOTIFICATIONS & GALLERY */
.notification-list { display: grid; gap: 10px; }
.notification-item {
  border: 1px solid var(--line);
  border-left: 3.5px solid var(--amber);
  border-radius: 12px;
  padding: 13px 15px;
  background: var(--panel-alt);
}
.notification-item.danger { border-left-color: var(--red); background: var(--red-soft); }
.notification-item h4 { margin: 0 0 4px; font-size: 13.5px; font-weight: 600; }
.notification-item p { margin: 0 0 5px; font-size: 12.5px; color: var(--muted); }
.notification-item small { font-size: 11px; color: var(--muted); font-variant-numeric: tabular-nums; }

.photo-grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 15px; }
.photo-card {
  border: 1px solid var(--line);
  border-radius: 14px;
  overflow: hidden;
  background: var(--panel-alt);
}
.photo-card img { width: 100%; height: 180px; object-fit: cover; background: #0d1410; display: block; }
.photo-info { padding: 13px 14px; }
.photo-info strong { font-size: 13.5px; font-weight: 600; display: block; margin-bottom: 4px; }
.photo-info small { font-size: 11px; color: var(--muted); font-variant-numeric: tabular-nums; }

.empty {
  padding: 30px;
  text-align: center;
  color: var(--muted);
  font-size: 12.5px;
  background: var(--panel-alt);
  border: 1px dashed var(--line);
  border-radius: 12px;
}

.pager { display: flex; justify-content: space-between; align-items: center; margin-top: 15px; }
.pager span { font-size: 12px; color: var(--muted); }

.settings-row {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 15px;
  padding: 14px 0;
  border-bottom: 1px solid var(--line);
  font-size: 13px;
}
.settings-row:last-child { border: 0; }
.settings-row strong { font-weight: 600; }
.settings-row span { color: var(--muted); font-size: 12.5px; }

/* CHAT BUBBLES */
.chat-bubble { padding: 12px 15px; border-radius: 14px; max-width: 88%; white-space: pre-wrap; line-height: 1.6; font-size: 13px; }
.chat-user { background: var(--green-mid); margin-left: auto; color: #ffffff; border-bottom-right-radius: 4px; }
.chat-ai { background: var(--panel-alt); border: 1px solid var(--line); color: var(--text); border-bottom-left-radius: 4px; }
.chat-meta { font-size: 10.5px; font-weight: 600; opacity: 0.78; margin-bottom: 4px; }

/* RESPONSIVE */
@media(max-width: 1100px) {
  .sidebar { width: 220px; }
  .main { margin-left: 220px; }
  .cards { grid-template-columns: repeat(2, 1fr); }
  .two-col { grid-template-columns: 1fr; }
  .photo-grid { grid-template-columns: repeat(2, 1fr); }
}

@media(max-width: 740px) {
  .sidebar { position: static; width: 100%; height: auto; padding: 13px; }
  .brand { padding: 0 4px 12px; }
  .nav-label, .side-foot { display: none; }
  .nav { display: flex; overflow-x: auto; padding-top: 10px; gap: 6px; }
  .nav button { width: auto; white-space: nowrap; padding: 9px 12px; }
  .nav button.active::before { display: none; }
  .main { margin-left: 0; }
  .topbar { height: 60px; padding: 0 16px; }
  .content { padding: 20px 16px 38px; }
  .cards { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; }
  .three-col { grid-template-columns: 1fr; }
  .photo-grid { grid-template-columns: 1fr; }
  .pill-badge, .theme-toggle #themeLabel { display: none; }
}

@media(max-width: 420px) {
  .cards { grid-template-columns: 1fr; }
}
</style>
</head>
<body>
<div class="app">
<aside class="sidebar">
  <div class="brand">
    <div class="brand-mark" aria-label="Logo Cabai VERDICAPS">
      <!-- Logo Cabai Ramping & Tajam -->
      <svg viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg" role="img" aria-hidden="true">
        <defs>
          <linearGradient id="chiliGrad" x1="44" y1="16" x2="14" y2="52" gradientUnits="userSpaceOnUse">
            <stop offset="0%" stop-color="#f87171"/>
            <stop offset="45%" stop-color="#dc2626"/>
            <stop offset="100%" stop-color="#7f1d1d"/>
          </linearGradient>
          <linearGradient id="stemGrad" x1="42" y1="8" x2="54" y2="22" gradientUnits="userSpaceOnUse">
            <stop offset="0%" stop-color="#86efac"/>
            <stop offset="100%" stop-color="#15803d"/>
          </linearGradient>
        </defs>
        <!-- Tangkai melengkung alami -->
        <path d="M45 15.5C47.5 10.5 52 8.5 56 9.5" stroke="url(#stemGrad)" stroke-width="3" stroke-linecap="round"/>
        <!-- Kelopak daun cabai bergerigi -->
        <path d="M38.5 17C39 13 42.5 11.5 46 13.5C48.5 16.5 48 20.5 44.5 22.5L42.5 20.5L40.5 22L39.5 19.5L38.5 17Z" fill="#22c55e"/>
        <!-- Badan cabai ramping melengkung ke ujung runcing -->
        <path d="M43.5 21C45.5 26 42.5 36.5 33.5 44.5C25.5 51.5 15 54 10.5 52.5C9.5 52.1 9.5 51.2 10.5 50.6C16.5 47.2 23.5 41.5 28.5 34C33 27.2 35.5 20.5 39 17.5C40.6 16.2 42.5 18.5 43.5 21Z" fill="url(#chiliGrad)"/>
        <!-- Kilau halus mengikuti lengkungan cabai -->
        <path d="M38.5 22.5C36 28.5 31 35.5 23.5 42" stroke="#fca5a5" stroke-width="1.8" stroke-linecap="round" opacity="0.65"/>
      </svg>
    </div>
    <div>
      <strong>VERDICAPS</strong>
      <small>SMART AGRICULTURE</small>
    </div>
  </div>
  <div class="nav-label">MENU UTAMA</div>
  <nav class="nav">
    <button class="active" data-page="home" onclick="showPage('home',this)"><span class="ico">⌂</span>Home</button>
    <button data-page="monitoring" onclick="showPage('monitoring',this)"><span class="ico">▣</span>Monitoring</button>
    <button data-page="diagnosis" onclick="showPage('diagnosis',this)"><span class="ico">✚</span>Diagnosis & Panduan</button>
    <button data-page="assistant" onclick="showPage('assistant',this)"><span class="ico">✧</span>VERDICAPS AI</button>
    <button data-page="analytics" onclick="showPage('analytics',this)"><span class="ico">▥</span>Analitik</button>
    <button data-page="photos" onclick="showPage('photos',this)"><span class="ico">▧</span>Log Foto</button>
    <button data-page="notifications" onclick="showPage('notifications',this)"><span class="ico">♧</span>Notifikasi</button>
    <button data-page="settings" onclick="showPage('settings',this)"><span class="ico">⚙</span>Pengaturan</button>
  </nav>
  <div class="side-foot">
    <strong>VERDICAPS v1.0</strong>
    Monitoring tanaman cabai berbasis IoT & AI
  </div>
</aside>

<div class="main">
<header class="topbar">
  <div class="crumb">VERDICAPS <strong id="currentPageTitle">/ Home</strong></div>
  <div class="top-right">
    <span class="pill-badge"><span class="dot"></span>SISTEM MONITORING</span>
    <button class="theme-toggle" id="themeToggle" type="button" onclick="toggleTheme()" aria-label="Ganti tema">
      <span id="themeIcon">☾</span><span id="themeLabel">Mode gelap</span>
    </button>
    <div class="avatar">V</div>
  </div>
</header>

<main class="content">
<section class="page active" id="page-home">
 <div class="page-head">
   <div><div class="eyebrow">OVERVIEW</div><h1>Dashboard Utama</h1><p>Ringkasan kondisi dan aktivitas pemantauan tanaman cabai.</p></div>
   <button class="btn light" onclick="refreshAll()">↻ Perbarui data</button>
 </div>
 <div class="cards">
  <div class="metric"><div class="metric-top">Kelembapan Tanah <span class="metric-icon">💧</span></div><h2 id="soilMoisture">--%</h2><small id="soilTime">Menunggu data sensor</small></div>
  <div class="metric"><div class="metric-top">Status Kamera <span class="metric-icon">◉</span></div><h2 id="homeCameraStatus">Standby</h2><small>Xiaomi C301 · RTSP</small></div>
  <div class="metric"><div class="metric-top">Hasil Deteksi AI <span class="metric-icon">⌕</span></div><h2 id="detection">Belum ada</h2><small>Confidence: <span id="confidence">0%</span></small></div>
  <div class="metric"><div class="metric-top">Foto Tersimpan <span class="metric-icon">▧</span></div><h2 id="photoCount">0</h2><small>Riwayat pemeriksaan</small></div>
 </div>
 <div class="two-col home-media-grid">
  <div class="panel">
    <div class="panel-head"><div><h3>Live Camera</h3><div class="sub">Pantauan langsung area tanaman cabai · Xiaomi C301</div></div><span class="online" id="homeCameraBadge">● STANDBY</span></div>
    <div class="camera-screen home-camera-screen"><div class="camera-placeholder" id="homeLivePlaceholder"><span>◉</span>Live camera belum dimulai</div><img id="homeLiveVideo" alt="Live camera VERDICAPS" style="display:none"></div>
    <div class="actions"><button class="btn" onclick="startLive()">▶ Mulai live</button><button class="btn red" onclick="stopLive()">■ Stop</button><button class="btn light" onclick="showPage('monitoring')">Buka monitoring</button></div>
    <p class="message" id="homeCameraMessage">Kamera dalam keadaan standby</p>
  </div>
  <div class="panel">
    <div class="panel-head"><div><h3>Foto Pemeriksaan Terakhir</h3><div class="sub">Dokumentasi hasil analisis AI</div></div><button class="btn light" onclick="showPage('photos')">Semua foto</button></div>
    <p id="photoPlaceholder" class="empty">Belum ada foto pemeriksaan</p>
    <img id="latestPhoto" class="photo-preview" alt="Foto pemeriksaan terakhir">
    <div class="status-box" style="margin-top:14px"><label>Status Sistem AI</label><strong id="aiStatus">Menunggu pemeriksaan</strong></div>
    <div class="status-box"><label>Foto otomatis berikutnya</label><strong id="nextPhoto">Memuat jadwal...</strong></div>
  </div>
 </div>
 <div class="panel">
   <div class="panel-head"><div><h3>Grafik Kelembapan Tanah</h3><div class="sub">Data historis dari InfluxDB · Garis merah menandai batas kering 30%</div></div><button class="btn light" onclick="showPage('analytics')">Lihat analitik</button></div>
   <div class="chart-wrap"><canvas id="homeSoilChart"></canvas></div>
   <div class="chart-note" id="homeChartNote">Memuat data sensor...</div>
 </div>
 <div class="panel">
   <div class="panel-head"><div><h3>Aktivitas dan Peringatan Terbaru</h3><div class="sub">Informasi terbaru dari sistem VERDICAPS</div></div><button class="btn light" onclick="showPage('notifications')">Lihat semua</button></div>
   <div id="homeNotifications" class="notification-list"><div class="empty">Memuat aktivitas...</div></div>
 </div>
</section>

<section class="page" id="page-monitoring">
 <div class="page-head"><div><div class="eyebrow">REAL-TIME</div><h1>Monitoring Kamera & AI</h1><p>Pantau area tanaman melalui kamera dan jalankan pemeriksaan AI.</p></div></div>
 <div class="panel">
   <div class="panel-head"><div><h3>Live Camera — Xiaomi C301</h3><div class="sub">Streaming kamera melalui go2rtc</div></div><span class="online" id="cameraBadge">● STANDBY</span></div>
   <div class="camera-screen"><div class="camera-placeholder" id="livePlaceholder"><span>◉</span>Live video belum dimulai</div><img id="liveVideo" alt="Live Video VERDICAPS" style="display:none"></div>
   <div class="actions"><button class="btn" onclick="startLive()">▶ MULAI LIVE VIDEO</button><button class="btn red" onclick="stopLive()">■ STOP VIDEO</button><button class="btn light" id="captureButton" onclick="capturePhoto()">▣ AMBIL FOTO SEKARANG</button></div>
   <p class="message" id="cameraMessage">Sistem siap digunakan</p>
 </div>
 <div class="three-col">
   <div class="metric"><div class="metric-top">Hasil Deteksi <span class="metric-icon">⌕</span></div><h2 id="monitorDetection">Belum ada</h2><small>Hasil pemeriksaan terakhir</small></div>
   <div class="metric"><div class="metric-top">Confidence AI <span class="metric-icon">%</span></div><h2 id="monitorConfidence">0%</h2><small>Tingkat keyakinan model</small></div>
   <div class="metric"><div class="metric-top">Status AI <span class="metric-icon">✦</span></div><h2 id="monitorAIStatus">Standby</h2><small>YOLO detection</small></div>
 </div>
 <div class="panel" style="margin-top:18px">
   <div class="panel-head"><div><h3>Analisis Foto & Rekomendasi Gemini</h3><div class="sub">Setelah Ambil Foto, foto terbaru di Log Foto otomatis dianalisis Gemini.</div></div><span class="online" id="captureGeminiBadge">● MENUNGGU FOTO</span></div>
   <div id="captureGeminiResult" class="status-box"><strong>Gemini siap menganalisis foto terbaru.</strong><p class="message">Tekan Ambil Foto Sekarang. Setelah foto tersimpan di Log Foto, Gemini akan otomatis memberikan analisis dan panduan.</p></div>
 </div>
</section>

<section class="page" id="page-diagnosis">
 <div class="page-head"><div><div class="eyebrow">PLANT HEALTH GUIDE</div><h1>Diagnosis & Panduan Penanganan</h1><p>Informasi awal berdasarkan kelas yang dikenali model YOLO VERDICAPS.</p></div></div>
 <div class="panel">
  <div class="panel-head"><div><h3>Hasil deteksi terakhir</h3><div class="sub">Mengambil hasil terbaru dari sistem AI</div></div><button class="btn light" onclick="updateDiagnosisFromStatus()">↻ Perbarui</button></div>
  <div class="three-col"><div class="status-box"><label>Kelas terdeteksi</label><strong id="diagLatestClass">Belum ada data</strong></div><div class="status-box"><label>Confidence</label><strong id="diagLatestConfidence">0%</strong></div><div class="status-box"><label>Catatan</label><strong id="diagLatestNote">Menunggu hasil AI</strong></div></div>
  <p class="message">Hasil YOLO merupakan indikasi visual, bukan diagnosis pasti. Periksa kondisi tanaman secara langsung sebelum melakukan tindakan.</p>
  <div class="status-box" style="margin-top:14px"><label>Analisis foto otomatis dari Gemini</label><div id="diagnosisGeminiReport" style="white-space:pre-wrap;line-height:1.65;margin-top:8px">Belum ada hasil analisis Gemini. Buka Log Foto lalu analisis foto terakhir.</div></div>
 </div>
 <div class="panel">
  <div class="panel-head"><div><h3>Pilih kelas untuk melihat panduan</h3><div class="sub">Panduan awal untuk empat kelas pada dataset Chili Plant Disease V4</div></div><select id="diagnosisClass" onchange="renderDiseaseGuide()"><option value="healthy chili">Healthy chili · Cabai sehat</option><option value="leaf curl">Leaf curl · Daun keriting</option><option value="leaf spot">Leaf spot · Bercak daun</option><option value="yellowish">Yellowish · Daun menguning</option></select></div>
  <div id="diseaseGuideContent"></div>
 </div>
 <div class="panel"><h3>Alur pemeriksaan yang disarankan</h3><div class="three-col"><div class="status-box"><label>01 · Amati</label><strong>Periksa daun bagian atas dan bawah serta kondisi batang.</strong></div><div class="status-box"><label>02 · Konfirmasi</label><strong>Bandingkan gejala pada beberapa daun dan tanaman.</strong></div><div class="status-box"><label>03 · Tindak lanjuti</label><strong>Catat foto, pantau penyebaran, dan konsultasikan bila memburuk.</strong></div></div></div>
</section>

<section class="page" id="page-assistant">
 <div class="page-head"><div><div class="eyebrow">GEMINI POWERED ASSISTANT</div><h1>VERDICAPS AI Assistant</h1><p>Konsultasi tanaman cabai dengan konteks hasil deteksi YOLO dan data sensor yang tersedia.</p></div><span class="online">● AI ASSISTANT</span></div>
 <div class="panel">
  <div class="panel-head"><div><h3>Asisten pertanian cabai</h3><div class="sub">Tanyakan gejala, pencegahan, perawatan, atau interpretasi hasil monitoring.</div></div><button class="btn light" onclick="clearGeminiChat()">Hapus percakapan</button></div>
  <div class="status-box" style="margin-bottom:14px"><label>Konteks sistem saat ini</label><strong id="geminiContext">Mengambil status deteksi dan sensor saat kamu mengirim pesan.</strong></div>
  <div id="geminiChatMessages" class="notification-list" aria-live="polite"><div class="empty">Halo! Saya VERDICAPS AI. Silakan tanyakan hal seputar tanaman cabai.</div></div>
  <form id="geminiChatForm" onsubmit="sendGeminiMessage(event)" style="margin-top:16px"><label for="geminiPrompt" style="display:block;font-size:12px;font-weight:600;margin-bottom:7px">Pesan kamu</label><textarea id="geminiPrompt" rows="3" maxlength="2000" placeholder="Contoh: Apa langkah awal jika daun cabai menunjukkan bercak?" style="width:100%;resize:vertical" required></textarea><div class="actions"><button class="btn" id="geminiSendButton" type="submit">Kirim ke Gemini</button><span class="message" id="geminiChatStatus">API key diatur melalui file .env.</span></div></form>
  <p class="message">Saran AI bersifat informasi awal. Pastikan gejala secara langsung dan ikuti rekomendasi petugas pertanian untuk tindakan pengendalian.</p>
 </div>
</section>

<section class="page" id="page-analytics">
 <div class="page-head"><div><div class="eyebrow">DATA & INSIGHT</div><h1>Analitik Kelembapan Tanah</h1><p>Amati perubahan kelembapan tanah berdasarkan data yang tersimpan di InfluxDB.</p></div><select id="soilRange" onchange="loadSoilHistory()"><option value="1h">1 jam terakhir</option><option value="6h">6 jam terakhir</option><option value="12h">12 jam terakhir</option><option value="24h" selected>24 jam terakhir</option><option value="7d">7 hari terakhir</option><option value="30d">30 hari terakhir</option></select></div>
 <div class="cards"><div class="metric"><div class="metric-top">Kelembapan Terbaru <span class="metric-icon">💧</span></div><h2 id="analyticsMoisture">--%</h2><small>Nilai terakhir dari sensor</small></div><div class="metric"><div class="metric-top">Nilai ADC <span class="metric-icon">⌁</span></div><h2 id="soilRaw">--</h2><small>Data pembacaan sensor</small></div><div class="metric"><div class="metric-top">Jumlah Sampel <span class="metric-icon">▤</span></div><h2 id="soilSamples">0</h2><small>Dalam rentang terpilih</small></div><div class="metric"><div class="metric-top">Database <span class="metric-icon">◉</span></div><h2 id="analyticsDbStatus">--</h2><small>InfluxDB</small></div></div>
 <div class="panel"><div class="panel-head"><div><h3>Tren Kelembapan Tanah (%)</h3><div class="sub" id="analyticsRangeLabel">24 jam terakhir</div></div><button class="btn light" onclick="loadSoilHistory()">↻ Muat ulang</button></div><div class="chart-wrap"><canvas id="analyticsSoilChart"></canvas></div><div class="chart-note" id="analyticsChartNote">Grafik mengambil data langsung dari InfluxDB.</div></div>
</section>

<section class="page" id="page-photos">
 <div class="page-head"><div><div class="eyebrow">DOKUMENTASI</div><h1>Log Foto Pemeriksaan</h1><p>Galeri dokumentasi foto hasil pemeriksaan manual dan otomatis.</p></div><button class="btn light" onclick="updateDashboard()">↻ Perbarui</button></div>
 <div class="panel"><div class="panel-head"><div><h3>Galeri Foto</h3><div class="sub" id="photoGalleryCount">0 foto tersimpan</div></div><button class="btn" id="analyzeLatestPhotoButton" onclick="analyzeLatestLogPhoto()">↻ Analisis ulang foto terakhir</button></div><div class="status-box" style="margin-bottom:14px"><label>Hasil analisis Gemini untuk foto terakhir</label><div id="latestLogGeminiResult" style="white-space:pre-wrap;line-height:1.65;margin-top:8px">Hasil analisis otomatis dari pengambilan foto terakhir akan muncul di sini. Kamu juga dapat menjalankan analisis ulang.</div><p class="message" id="latestLogGeminiStatus">Gemini otomatis memproses foto manual maupun terjadwal jika YOLO mendeteksi gejala penyakit.</p></div><div id="photoGallery" class="photo-grid"><div class="empty">Belum ada foto pemeriksaan.</div></div></div>
 <div class="panel"><div class="panel-head"><div><h3>Detail Riwayat Pemeriksaan</h3><div class="sub">Waktu, sumber, hasil deteksi, dan confidence</div></div></div><div class="table-wrap"><table><thead><tr><th>Waktu</th><th>Sumber</th><th>Hasil Deteksi</th><th>Confidence</th><th>Foto</th></tr></thead><tbody id="history"><tr><td colspan="5">Belum ada riwayat pemeriksaan</td></tr></tbody></table></div><div class="pager"><button class="btn light" id="historyPrev" onclick="changeHistoryPage(-1)" disabled>← Sebelumnya</button><span id="historyPageLabel">Halaman 1 dari 1 · 0 data</span><button class="btn light" id="historyNext" onclick="changeHistoryPage(1)" disabled>Berikutnya →</button></div></div>
</section>

<section class="page" id="page-notifications">
 <div class="page-head"><div><div class="eyebrow">SYSTEM ALERTS</div><h1>Notifikasi Sistem</h1><p>Riwayat peringatan kelembapan tanah dan hasil pemantauan tanaman.</p></div></div>
 <div class="panel"><div class="panel-head"><div><h3>Pemberitahuan</h3><div class="sub" id="notificationSummary">Memuat pemberitahuan...</div></div><button class="btn light" onclick="updateNotifications()">↻ Perbarui</button></div><div id="notificationList" class="notification-list"><div class="empty">Belum ada pemberitahuan</div></div></div>
</section>

<section class="page" id="page-settings">
 <div class="page-head"><div><div class="eyebrow">SYSTEM CONFIGURATION</div><h1>Pengaturan Sistem</h1><p>Informasi layanan yang digunakan oleh VERDICAPS.</p></div></div>
 <div class="panel"><div class="panel-head"><div><h3>Koneksi dan Perangkat</h3><div class="sub">Informasi konfigurasi saat ini</div></div></div><div class="settings-row"><strong>Kamera</strong><span>Xiaomi C301 melalui go2rtc</span></div><div class="settings-row"><strong>AI Model</strong><span>YOLO · best.pt</span></div><div class="settings-row"><strong>Database</strong><span>InfluxDB</span></div><div class="settings-row"><strong>Sensor</strong><span>Soil Moisture · ESP32-WROOM</span></div><div class="settings-row"><strong>Jadwal foto otomatis</strong><span>07.00 · 12.00 · 16.00 WIB</span></div><div class="actions"><button class="btn" onclick="testInflux()">Tes koneksi InfluxDB</button></div><p class="message" id="influxTestMessage">Tekan tombol untuk memeriksa koneksi database.</p></div>
 <div class="panel"><h3>Informasi VERDICAPS</h3><p class="message">VERDICAPS merupakan sistem monitoring tanaman cabai berbasis IoT dan AI untuk membantu pemantauan kelembapan tanah serta dokumentasi gejala penyakit tanaman.</p></div>
</section>
</main></div></div>

<script>
function applyTheme(theme){
  document.documentElement.setAttribute('data-theme',theme);
  const dark=theme==='dark';
  const icon=document.getElementById('themeIcon');
  const label=document.getElementById('themeLabel');
  if(icon)icon.textContent=dark?'☀':'☾';
  if(label)label.textContent=dark?'Mode terang':'Mode gelap';
  try{localStorage.setItem('verdicaps-theme',theme);}catch(error){}
  if(typeof soilRows!=='undefined'){
    drawSoilChart('homeSoilChart',soilRows);
    drawSoilChart('analyticsSoilChart',soilRows);
  }
}
function toggleTheme(){
  const current=document.documentElement.getAttribute('data-theme')||'light';
  applyTheme(current==='dark'?'light':'dark');
}
(function initTheme(){
  let saved='light';
  try{saved=localStorage.getItem('verdicaps-theme')||'light';}catch(error){}
  document.documentElement.setAttribute('data-theme',saved);
})();

function showPage(page,button){
  document.querySelectorAll('.page').forEach(p=>p.classList.remove('active'));
  const target=document.getElementById('page-'+page);
  if(target)target.classList.add('active');
  document.querySelectorAll('.nav button').forEach(b=>b.classList.toggle('active',b.dataset.page===page));
  const names={home:'Home',monitoring:'Monitoring',diagnosis:'Diagnosis & Panduan',assistant:'VERDICAPS AI',analytics:'Analitik',photos:'Log Foto',notifications:'Notifikasi',settings:'Pengaturan'};
  document.getElementById('currentPageTitle').innerText='/ '+(names[page]||page);
  if(page==='analytics')loadSoilHistory();
  if(page==='diagnosis'){renderDiseaseGuide();updateDiagnosisFromStatus();}
}

const diseaseGuides={
 'healthy chili':{title:'Cabai sehat',summary:'Kelas ini menunjukkan ciri visual tanaman yang dikenali model sebagai sehat. Tetap lakukan pemantauan rutin karena tidak semua gangguan terlihat pada satu foto.',signs:['Daun tampak relatif hijau dan tidak menunjukkan gejala mencolok pada gambar.','Periksa juga batang, pucuk, dan bagian bawah daun.'],actions:['Pertahankan penyiraman sesuai kebutuhan tanaman dan kondisi tanah.','Jaga kebersihan area tanam serta lakukan pemeriksaan berkala.','Pantau perubahan warna, bentuk daun, dan pertumbuhan pucuk.'],avoid:['Jangan menganggap satu hasil deteksi sehat menjamin seluruh tanaman bebas penyakit.']},
 'leaf curl':{title:'Daun keriting',summary:'Daun menggulung atau berubah bentuk dapat berkaitan dengan beberapa penyebab, termasuk hama pengisap, infeksi virus, atau stres lingkungan. YOLO hanya mengenali pola visual.',signs:['Daun menggulung, mengerut, atau berubah bentuk.','Pertumbuhan pucuk dapat tampak tidak normal atau terhambat.'],actions:['Periksa sisi bawah daun dan pucuk untuk melihat kemungkinan kutu daun atau kutu kebul.','Amati apakah gejala muncul pada satu tanaman atau menyebar ke tanaman lain.','Bersihkan gulma inang dan gunakan bibit sehat.','Jika gejala menyebar, minta pemeriksaan petugas/penyuluh pertanian untuk memastikan penyebabnya.'],avoid:['Jangan langsung menyemprot pestisida tanpa memastikan organisme penyebab.','Hindari mengambil keputusan hanya berdasarkan label AI.']},
 'leaf spot':{title:'Bercak daun',summary:'Bercak pada daun dapat disebabkan oleh patogen yang berbeda atau faktor non-infeksi. Bentuk bercak saja belum cukup untuk memastikan penyebabnya.',signs:['Terdapat bercak atau titik dengan warna berbeda dari jaringan daun.','Bercak dapat bertambah atau menyatu ketika kondisi mendukung.'],actions:['Periksa pola bercak pada beberapa daun dan dokumentasikan foto.','Kurangi kebasahan daun berkepanjangan; arahkan penyiraman ke media tanam.','Buang bagian tanaman yang rusak berat secara hati-hati dan jangan biarkan sisa tanaman sakit menumpuk di kebun.','Bersihkan alat setelah digunakan dan pantau tanaman di sekitarnya.','Mintalah konfirmasi penyebab jika gejala terus berkembang sebelum memilih fungisida atau perlakuan lain.'],avoid:['Jangan menggunakan fungisida secara rutin tanpa identifikasi penyebab dan petunjuk label.']},
 'yellowish':{title:'Daun menguning',summary:'Daun menguning adalah gejala umum yang dapat berkaitan dengan air berlebih atau kurang, gangguan akar, kekurangan unsur hara, penuaan daun, maupun penyakit.',signs:['Warna daun berubah menjadi kuning sebagian atau menyeluruh.','Perhatikan apakah daun tua atau daun muda yang lebih dahulu menguning.'],actions:['Periksa kelembapan tanah dan pastikan drainase berjalan baik.','Amati pola menguning: daun tua, daun muda, satu sisi tanaman, atau seluruh tanaman.','Periksa akar dan batang jika tanaman layu atau pertumbuhannya terhambat.','Sesuaikan penyiraman berdasarkan kondisi tanah; lakukan pemupukan berdasarkan kebutuhan dan rekomendasi budidaya setempat.'],avoid:['Jangan langsung menambah pupuk tanpa mengetahui penyebabnya.','Jangan menyiram lebih banyak hanya karena daun terlihat kuning.']}
};

function renderDiseaseGuide(){
  const key=document.getElementById('diagnosisClass').value;
  const g=diseaseGuides[key];
  if(!g)return;
  const list=(items)=>items.map(x=>'<li>'+escapeHTML(x)+'</li>').join('');
  document.getElementById('diseaseGuideContent').innerHTML=`<h2 style="font-size:19px;font-weight:600;margin:8px 0">${escapeHTML(g.title)}</h2><p class="message">${escapeHTML(g.summary)}</p><div class="two-col" style="margin-top:16px"><div class="status-box"><strong>Gejala yang perlu diamati</strong><ul>${list(g.signs)}</ul></div><div class="status-box"><strong>Langkah penanganan awal</strong><ol>${list(g.actions)}</ol></div></div><div class="status-box" style="margin-top:12px"><strong>Hal yang perlu dihindari</strong><ul>${list(g.avoid)}</ul></div>`;
}

async function updateDiagnosisFromStatus(){
  try{
    const r=await fetch('/api/status?t='+Date.now());
    const d=await r.json();
    const name=d.detection||'Belum ada deteksi';
    document.getElementById('diagLatestClass').innerText=name;
    document.getElementById('diagLatestConfidence').innerText=(d.confidence??0)+'%';
    document.getElementById('diagLatestNote').innerText=d.status||'Menunggu hasil AI';
    const report=d.gemini_analysis||'Belum ada hasil analisis Gemini. Buka Log Foto lalu analisis foto terakhir.';
    const reportBox=document.getElementById('diagnosisGeminiReport');
    if(reportBox)reportBox.innerText=report;
    const normalized=String(name).trim().toLowerCase();
    const key=Object.keys(diseaseGuides).find(k=>k===normalized);
    if(key){document.getElementById('diagnosisClass').value=key;renderDiseaseGuide();}
  }catch(e){
    document.getElementById('diagLatestNote').innerText='Data AI belum dapat dimuat';
  }
}

let geminiChatHistory=[];
function appendGeminiBubble(role,text){
  const box=document.getElementById('geminiChatMessages');
  const empty=box.querySelector('.empty');
  if(empty)empty.remove();
  const wrap=document.createElement('div');
  wrap.className='chat-bubble '+(role==='user'?'chat-user':'chat-ai');
  const meta=document.createElement('div');
  meta.className='chat-meta';
  meta.textContent=role==='user'?'Kamu':'VERDICAPS AI · Gemini';
  const body=document.createElement('div');
  body.textContent=text;
  wrap.appendChild(meta);
  wrap.appendChild(body);
  box.appendChild(wrap);
  box.scrollTop=box.scrollHeight;
}
function clearGeminiChat(){
  geminiChatHistory=[];
  document.getElementById('geminiChatMessages').innerHTML='<div class="empty">Percakapan dihapus. Silakan mulai konsultasi baru.</div>';
  document.getElementById('geminiChatStatus').innerText='Percakapan lokal dibersihkan.';
}
async function sendGeminiMessage(event){
  event.preventDefault();
  const input=document.getElementById('geminiPrompt');
  const button=document.getElementById('geminiSendButton');
  const status=document.getElementById('geminiChatStatus');
  const message=input.value.trim();
  if(!message)return;
  appendGeminiBubble('user',message);
  geminiChatHistory.push({role:'user',text:message});
  input.value='';
  button.disabled=true;
  button.innerText='Menghubungi Gemini...';
  status.innerText='Mengambil konteks sistem dan menunggu jawaban...';
  try{
    let detection={},soil={};
    try{const r=await fetch('/api/status');detection=await r.json();}catch(e){}
    try{const r=await fetch('/api/soil/latest');soil=await r.json();}catch(e){}
    const context={detection:detection.detection||'Belum ada deteksi',confidence:detection.confidence??0,soil_moisture:soil.data?.moisture??null,soil_time:soil.data?.time??null};
    document.getElementById('geminiContext').innerText='Deteksi: '+context.detection+' ('+context.confidence+'%) · Kelembapan tanah: '+(context.soil_moisture===null?'belum tersedia':context.soil_moisture+'%');
    const response=await fetch('/api/gemini/chat',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({message,history:geminiChatHistory.slice(-10,-1),context})});
    const data=await response.json();
    if(!response.ok||!data.success)throw new Error(data.message||'Gemini tidak dapat menjawab');
    appendGeminiBubble('assistant',data.reply);
    geminiChatHistory.push({role:'assistant',text:data.reply});
    geminiChatHistory=geminiChatHistory.slice(-12);
    status.innerText='Jawaban diterima.';
  }catch(error){
    appendGeminiBubble('assistant','Maaf, belum bisa menjawab: '+error.message+' Periksa GEMINI_API_KEY dan koneksi internet pada backend.');
    status.innerText='Koneksi Gemini gagal.';
  }finally{
    button.disabled=false;
    button.innerText='Kirim ke Gemini';
  }
}

async function startLive(){
  const stamp=Date.now();
  const video=document.getElementById('liveVideo');
  const homeVideo=document.getElementById('homeLiveVideo');
  video.style.display='block';
  homeVideo.style.display='block';
  document.getElementById('livePlaceholder').style.display='none';
  document.getElementById('homeLivePlaceholder').style.display='none';
  video.src='/video_feed?t='+stamp;
  homeVideo.src='/video_feed?t='+stamp;
  document.getElementById('cameraMessage').innerText='Live kamera aktif — mengaktifkan deteksi YOLO...';
  document.getElementById('homeCameraMessage').innerText='Live camera aktif';
  document.getElementById('homeCameraStatus').innerText='Live';
  const b1=document.getElementById('cameraBadge');
  const b2=document.getElementById('homeCameraBadge');
  b1.innerText='● LIVE'; b1.classList.add('is-live');
  b2.innerText='● LIVE'; b2.classList.add('is-live');
  try{
    const response=await fetch('/api/live-ai/start',{method:'POST'});
    const data=await response.json();
    if(!response.ok||!data.success)throw new Error(data.message||'Live AI gagal aktif');
    document.getElementById('cameraMessage').innerText='Live kamera dan deteksi YOLO aktif (pemeriksaan berkala)';
    document.getElementById('homeCameraMessage').innerText='Live camera dan AI aktif';
  }catch(error){
    document.getElementById('cameraMessage').innerText=error.message;
    document.getElementById('homeCameraMessage').innerText=error.message;
  }
}

async function stopLive(){
  const video=document.getElementById('liveVideo');
  const homeVideo=document.getElementById('homeLiveVideo');
  video.src=''; homeVideo.src='';
  video.style.display='none'; homeVideo.style.display='none';
  document.getElementById('livePlaceholder').style.display='block';
  document.getElementById('homeLivePlaceholder').style.display='block';
  try{await fetch('/api/live-ai/stop',{method:'POST'});}catch(error){console.log('Gagal menghentikan Live AI:',error);}
  document.getElementById('cameraMessage').innerText='Live video dan deteksi AI dihentikan';
  document.getElementById('homeCameraMessage').innerText='Kamera dalam keadaan standby';
  document.getElementById('homeCameraStatus').innerText='Standby';
  const b1=document.getElementById('cameraBadge');
  const b2=document.getElementById('homeCameraBadge');
  b1.innerText='● STANDBY'; b1.classList.remove('is-live');
  b2.innerText='● STANDBY'; b2.classList.remove('is-live');
}

async function capturePhoto(){
  const button=document.getElementById('captureButton');
  const message=document.getElementById('cameraMessage');
  const resultBox=document.getElementById('captureGeminiResult');
  const badge=document.getElementById('captureGeminiBadge');
  button.disabled=true;
  button.innerText='MEMPROSES FOTO + GEMINI...';
  message.innerText='Mengambil foto dan menjalankan YOLO. Hanya deteksi penyakit yang diteruskan ke Gemini...';
  badge.innerText='● GEMINI SEDANG MENGANALISIS';
  resultBox.style.whiteSpace='pre-wrap';
  resultBox.innerText='Foto sedang diproses. Mohon tunggu hasil YOLO dan analisis Gemini.';
  try{
    const response=await fetch('/api/capture',{method:'POST'});
    const data=await response.json();
    if(!response.ok||!data.success)throw new Error(data.message||'Gagal mengambil foto');
    const analysis=data.result?.gemini_analysis||'Foto tersimpan.';
    resultBox.innerText=analysis;
    badge.innerText=analysis.startsWith('Tidak dikirim ke Gemini')?'● TIDAK ADA GEJALA PENYAKIT':(analysis.startsWith('Analisis Gemini gagal')||analysis.startsWith('Analisis Gemini belum')||analysis.startsWith('Analisis Gemini tidak tersedia')?'● GEMINI BELUM BERHASIL':'● ANALISIS SELESAI');
    message.innerText=data.message||'Foto berhasil disimpan dan dianalisis YOLO + Gemini.';
    const logOutput=document.getElementById('latestLogGeminiResult');
    if(logOutput)logOutput.innerText=analysis;
    const logStatus=document.getElementById('latestLogGeminiStatus');
    if(logStatus)logStatus.innerText='Foto terbaru · '+(data.result?.time||'Baru saja')+' · '+(data.result?.detection||'');
    await updateDashboard();
    await updateDiagnosisFromStatus();
  }catch(error){
    message.innerText=error.message;
    badge.innerText='● GAGAL';
    resultBox.innerText=error.message;
  }finally{
    button.disabled=false;
    button.innerText='▣ AMBIL FOTO SEKARANG';
  }
}

async function analyzeLatestLogPhoto(){
  const button=document.getElementById('analyzeLatestPhotoButton');
  const output=document.getElementById('latestLogGeminiResult');
  const status=document.getElementById('latestLogGeminiStatus');
  button.disabled=true;
  button.innerText='Gemini sedang menganalisis...';
  status.innerText='Mengambil foto paling baru dari Log Foto dan mengirimkannya ke Gemini.';
  output.innerText='Mohon tunggu, analisis sedang berjalan...';
  try{
    const response=await fetch('/api/gemini/analyze-latest',{method:'POST'});
    const data=await response.json();
    if(!response.ok||!data.success)throw new Error(data.message||'Analisis gagal');
    output.innerText=data.analysis||'Gemini tidak memberikan jawaban.';
    status.innerText='Selesai · '+(data.time||'Foto terbaru')+' · '+(data.detection||'');
    const captureBox=document.getElementById('captureGeminiResult');
    if(captureBox)captureBox.innerText=output.innerText;
    const badge=document.getElementById('captureGeminiBadge');
    if(badge)badge.innerText='● ANALISIS SELESAI';
    await updateDiagnosisFromStatus();
  }catch(error){
    output.innerText=error.message;
    status.innerText='Analisis belum berhasil. Periksa API Key, kuota, dan koneksi internet.';
  }finally{
    button.disabled=false;
    button.innerText='↻ Analisis ulang foto terakhir';
  }
}

async function updateSoilMoisture(){
  try{
    const response=await fetch('/api/soil/latest?t='+Date.now());
    const data=await response.json();
    if(!response.ok||!data.success||!data.data){
      document.getElementById('soilTime').innerText=data.message||'Belum ada data kelembapan tanah';
      return;
    }
    const moisture=Number(data.data.moisture);
    document.getElementById('soilMoisture').innerText=moisture+'%';
    document.getElementById('analyticsMoisture').innerText=moisture+'%';
    document.getElementById('soilRaw').innerText=data.data.raw;
    document.getElementById('soilTime').innerText='Data terakhir: '+(data.data.time||'tersedia');
  }catch(error){
    document.getElementById('soilTime').innerText='Gagal mengambil data soil moisture';
  }
}

async function updateNotifications(){
  const container=document.getElementById('notificationList');
  const summary=document.getElementById('notificationSummary');
  try{
    const response=await fetch('/api/notifications?t='+Date.now());
    const result=await response.json();
    if(!response.ok||!result.success)throw new Error(result.message||'Gagal mengambil pemberitahuan');
    const items=result.data||[];
    summary.innerText=items.length+' pemberitahuan terbaru';
    const markup=items.length?items.slice(0,30).map(item=>`<div class="notification-item ${item.severity==='danger'?'danger':''}"><h4>${escapeHTML(item.title)}</h4><p>${escapeHTML(item.message)}</p><small>${escapeHTML(item.time)} · ${escapeHTML(item.category)}</small></div>`).join(''):'<div class="empty">Belum ada peringatan. Kondisi sistem akan dipantau otomatis.</div>';
    container.innerHTML=markup;
    document.getElementById('homeNotifications').innerHTML=items.length?items.slice(0,3).map(item=>`<div class="notification-item ${item.severity==='danger'?'danger':''}"><h4>${escapeHTML(item.title)}</h4><p>${escapeHTML(item.message)}</p><small>${escapeHTML(item.time)} · ${escapeHTML(item.category)}</small></div>`).join(''):'<div class="empty">Belum ada aktivitas atau peringatan terbaru.</div>';
  }catch(error){
    summary.innerText='Pemberitahuan tidak dapat dimuat';
    container.innerHTML='<div class="empty">Gagal mengambil pemberitahuan dari server.</div>';
  }
}

let historyPage=1;const historyPageSize=10;let historyCache=[];
function renderHistory(history){
  historyCache=Array.isArray(history)?history:[];
  const tbody=document.getElementById('history');
  const pageCount=Math.max(1,Math.ceil(historyCache.length/historyPageSize));
  historyPage=Math.min(historyPage,pageCount);
  const startIndex=(historyPage-1)*historyPageSize;
  const visibleItems=historyCache.slice(startIndex,startIndex+historyPageSize);
  tbody.innerHTML=historyCache.length?visibleItems.map(item=>`<tr><td>${escapeHTML(item.time||'-')}</td><td>${escapeHTML(item.source||'-')}</td><td>${escapeHTML(item.detection||'-')}</td><td>${Number(item.confidence||0).toFixed(2)}%</td><td><a href="/photo/${encodeURIComponent(item.photo)}" target="_blank">Lihat foto</a></td></tr>`).join(''):'<tr><td colspan="5">Belum ada riwayat pemeriksaan yang valid</td></tr>';
  document.getElementById('historyPageLabel').innerText=`Halaman ${historyPage} dari ${pageCount} · ${historyCache.length} data`;
  document.getElementById('historyPrev').disabled=historyPage<=1;
  document.getElementById('historyNext').disabled=historyPage>=pageCount;
  document.getElementById('photoCount').innerText=historyCache.length;
  document.getElementById('photoGalleryCount').innerText=historyCache.length+' foto tersimpan';
  const gallery=document.getElementById('photoGallery');
  gallery.innerHTML=historyCache.length?historyCache.slice(0,60).map(item=>{
    const analysis=item.gemini_analysis||'Belum ada analisis Gemini.';
    return `<div class="photo-card"><a href="/photo/${encodeURIComponent(item.photo)}" target="_blank"><img loading="lazy" src="/photo/${encodeURIComponent(item.photo)}" alt="Foto pemeriksaan"></a><div class="photo-info"><strong>${escapeHTML(item.detection||'Tidak teridentifikasi')}</strong><small>${escapeHTML(item.time||'-')} · ${escapeHTML(item.source||'-')} · ${Number(item.confidence||0).toFixed(2)}%</small><div class="message" style="white-space:pre-wrap;max-height:190px;overflow:auto;margin-top:8px"><b>Analisis Gemini</b><br>${escapeHTML(analysis)}</div></div></div>`;
  }).join(''):'<div class="empty" style="grid-column:1/-1">Belum ada foto pemeriksaan.</div>';
  if(historyCache.length){
    const latest=historyCache[0];
    const output=document.getElementById('latestLogGeminiResult');
    const status=document.getElementById('latestLogGeminiStatus');
    if(output)output.innerText=latest.gemini_analysis||'Foto terbaru tidak dikirim ke Gemini karena tidak ada gejala penyakit yang terdeteksi.';
    if(status)status.innerText='Foto terbaru · '+(latest.time||'-')+' · '+(latest.detection||'-')+' · '+(latest.source||'-');
  }
}
function changeHistoryPage(direction){
  const pageCount=Math.max(1,Math.ceil(historyCache.length/historyPageSize));
  historyPage=Math.max(1,Math.min(pageCount,historyPage+direction));
  renderHistory(historyCache);
}

async function updateDashboard(){
  try{
    const response=await fetch('/api/status?t='+Date.now());
    const data=await response.json();
    const detection=data.detection||'Belum ada pemeriksaan';
    const confidence=(data.confidence??0)+'%';
    document.getElementById('detection').innerText=detection;
    document.getElementById('confidence').innerText=confidence;
    document.getElementById('monitorDetection').innerText=detection;
    document.getElementById('monitorConfidence').innerText=confidence;
    document.getElementById('aiStatus').innerText=data.status||'Menunggu pemeriksaan';
    document.getElementById('monitorAIStatus').innerText=data.status||'Standby';
    document.getElementById('nextPhoto').innerText=data.next_photo||'Tidak tersedia';
    const photo=document.getElementById('latestPhoto');
    const placeholder=document.getElementById('photoPlaceholder');
    if(data.photo){
      photo.src='/photo/'+encodeURIComponent(data.photo)+'?t='+Date.now();
      photo.onload=()=>{photo.style.display='block';placeholder.style.display='none';};
      photo.onerror=()=>{photo.style.display='none';placeholder.style.display='block';};
    }
    const historyResponse=await fetch('/api/history?t='+Date.now());
    const history=await historyResponse.json();
    renderHistory(history);
  }catch(error){
    console.log('Gagal memperbarui dashboard:',error);
  }
}

function escapeHTML(value){
  return String(value??'').replace(/[&<>"']/g,character=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#039;'}[character]));
}

function drawSoilChart(canvasId,rows){
  const canvas=document.getElementById(canvasId);
  if(!canvas)return;
  const dark=document.documentElement.getAttribute('data-theme')==='dark';
  const rect=canvas.getBoundingClientRect();
  const ratio=window.devicePixelRatio||1;
  canvas.width=Math.max(300,rect.width*ratio);
  canvas.height=Math.max(180,rect.height*ratio);
  const ctx=canvas.getContext('2d');
  ctx.scale(ratio,ratio);
  const w=canvas.width/ratio,h=canvas.height/ratio;
  ctx.clearRect(0,0,w,h);
  const values=rows.map(r=>Number(r.moisture)).filter(v=>Number.isFinite(v));
  if(values.length<1){
    ctx.fillStyle=dark?'#93a39a':'#64746b';
    ctx.font='500 12.5px Inter, sans-serif';
    ctx.textAlign='center';
    ctx.fillText('Belum ada data untuk rentang waktu ini',w/2,h/2);
    return;
  }
  const left=44,right=16,top=18,bottom=30,cw=w-left-right,ch=h-top-bottom;
  const min=Math.max(0,Math.floor((Math.min(...values,25)-10)/10)*10);
  const max=Math.min(100,Math.ceil((Math.max(...values,35)+10)/10)*10)||100;
  const lo=min===max?0:min,hi=min===max?100:max;

  ctx.font='500 10.5px Inter, sans-serif';
  ctx.textAlign='right';
  ctx.fillStyle=dark?'#7e9187':'#73857c';
  for(let i=0;i<=4;i++){
    const val=lo+(hi-lo)*i/4,y=top+ch-(ch*i/4);
    ctx.strokeStyle=dark?'rgba(255,255,255,0.06)':'rgba(15,36,25,0.06)';
    ctx.lineWidth=1;
    ctx.beginPath();ctx.moveTo(left,y);ctx.lineTo(w-right,y);ctx.stroke();
    ctx.fillText(val.toFixed(0)+'%',left-8,y+3.5);
  }

  if(30>=lo && 30<=hi){
    const y30=top+ch-(30-lo)/(hi-lo||1)*ch;
    ctx.save();
    ctx.setLineDash([5,5]);
    ctx.strokeStyle='#ef4444';
    ctx.lineWidth=1.2;
    ctx.beginPath();ctx.moveTo(left,y30);ctx.lineTo(w-right,y30);ctx.stroke();
    ctx.fillStyle='#ef4444';
    ctx.textAlign='right';
    ctx.fillText('Batas Kering 30%',w-right,y30-6);
    ctx.restore();
  }

  const pts=rows.map((r,i)=>({
    x:left+(rows.length===1?cw/2:i*cw/(rows.length-1)),
    y:top+ch-(Number(r.moisture)-lo)/(hi-lo||1)*ch
  })).filter(p=>Number.isFinite(p.y));

  if(pts.length){
    if(pts.length>1){
      const grad=ctx.createLinearGradient(0,top,0,top+ch);
      grad.addColorStop(0,'rgba(22, 163, 74, 0.22)');
      grad.addColorStop(1,'rgba(22, 163, 74, 0.0)');
      ctx.beginPath();
      ctx.moveTo(pts[0].x,top+ch);
      pts.forEach(p=>ctx.lineTo(p.x,p.y));
      ctx.lineTo(pts[pts.length-1].x,top+ch);
      ctx.closePath();
      ctx.fillStyle=grad;
      ctx.fill();
    }

    ctx.beginPath();
    pts.forEach((p,i)=>i?ctx.lineTo(p.x,p.y):ctx.moveTo(p.x,p.y));
    ctx.strokeStyle='#16a34a';
    ctx.lineWidth=2.3;
    ctx.lineJoin='round';
    ctx.stroke();

    const last=pts[pts.length-1];
    ctx.fillStyle='rgba(22, 163, 74, 0.22)';
    ctx.beginPath();ctx.arc(last.x,last.y,7,0,Math.PI*2);ctx.fill();
    ctx.fillStyle='#16a34a';
    ctx.beginPath();ctx.arc(last.x,last.y,3.8,0,Math.PI*2);ctx.fill();
  }

  ctx.textAlign='left';
  ctx.fillStyle=dark?'#7e9187':'#73857c';
  const firstTime=rows[0].time||'';
  const lastTime=rows[rows.length-1].time||'';
  ctx.fillText(formatChartTime(firstTime),left,h-8);
  ctx.textAlign='right';
  ctx.fillText(formatChartTime(lastTime),w-right,h-8);
}

function formatChartTime(value){
  if(!value)return'';
  const d=new Date(value);
  if(Number.isNaN(d.getTime()))return String(value).slice(0,16);
  return d.toLocaleString('id-ID',{day:'2-digit',month:'short',hour:'2-digit',minute:'2-digit'});
}

let soilRows=[];
async function loadSoilHistory(){
  const range=document.getElementById('soilRange').value;
  const labels={'1h':'1 jam terakhir','6h':'6 jam terakhir','12h':'12 jam terakhir','24h':'24 jam terakhir','7d':'7 hari terakhir','30d':'30 hari terakhir'};
  document.getElementById('analyticsRangeLabel').innerText=labels[range];
  try{
    const response=await fetch('/api/soil/history?range='+range+'&t='+Date.now());
    const result=await response.json();
    if(!response.ok||!result.success)throw new Error(result.message||'InfluxDB belum dapat diakses');
    soilRows=result.data||[];
    document.getElementById('soilSamples').innerText=soilRows.length;
    document.getElementById('analyticsDbStatus').innerText='Terhubung';
    document.getElementById('analyticsChartNote').innerText=soilRows.length+' sampel berhasil dibaca dari InfluxDB.';
    document.getElementById('homeChartNote').innerText=soilRows.length+' sampel pada rentang '+labels[range]+'.';
    drawSoilChart('analyticsSoilChart',soilRows);
    drawSoilChart('homeSoilChart',soilRows);
  }catch(error){
    soilRows=[];
    document.getElementById('soilSamples').innerText='0';
    document.getElementById('analyticsDbStatus').innerText='Offline';
    document.getElementById('analyticsChartNote').innerText=error.message;
    document.getElementById('homeChartNote').innerText=error.message;
    drawSoilChart('analyticsSoilChart',[]);
    drawSoilChart('homeSoilChart',[]);
  }
}

async function testInflux(){
  const label=document.getElementById('influxTestMessage');
  label.innerText='Memeriksa koneksi InfluxDB...';
  try{
    const response=await fetch('/api/influx/test?t='+Date.now());
    const result=await response.json();
    label.innerText=result.message||(result.success?'InfluxDB terhubung':'Koneksi gagal');
  }catch(error){
    label.innerText='Gagal menghubungi endpoint InfluxDB.';
  }
}

async function refreshAll(){
  await Promise.all([updateDashboard(),updateSoilMoisture(),updateNotifications(),loadSoilHistory()]);
}

applyTheme(document.documentElement.getAttribute('data-theme')||'light');
updateDashboard();
updateSoilMoisture();
updateNotifications();
loadSoilHistory();
setInterval(updateDashboard,5000);
setInterval(updateSoilMoisture,5000);
setInterval(updateNotifications,10000);
setInterval(loadSoilHistory,60000);
window.addEventListener('resize',()=>{
  drawSoilChart('homeSoilChart',soilRows);
  if(document.getElementById('page-analytics').classList.contains('active'))drawSoilChart('analyticsSoilChart',soilRows);
});
</script>
</body>
</html>
"""


# =========================================================
# 11. ROUTE DASHBOARD
# =========================================================

@app.route("/")
def index():

    return render_template_string(HTML)


# =========================================================
# GEMINI API: ASISTEN KONSULTASI VERDICAPS
# =========================================================
@app.route("/api/gemini/chat", methods=["POST"])
def api_gemini_chat():
    if genai is None:
        return jsonify({"success": False, "message": "SDK Gemini belum terpasang. Jalankan: pip install -U google-genai"}), 503
    if not GEMINI_API_KEY:
        return jsonify({"success": False, "message": "GEMINI_API_KEY belum diatur pada file .env"}), 503

    payload = request.get_json(silent=True) or {}
    message = str(payload.get("message", "")).strip()
    if not message or len(message) > 2000:
        return jsonify({"success": False, "message": "Pesan wajib diisi dan maksimal 2000 karakter."}), 400

    history = payload.get("history", [])
    if not isinstance(history, list):
        history = []
    history_lines = []
    for item in history[-10:]:
        if isinstance(item, dict):
            role = "Pengguna" if item.get("role") == "user" else "VERDICAPS AI"
            text_value = str(item.get("text", ""))[:2000]
            if text_value:
                history_lines.append(f"{role}: {text_value}")

    context = payload.get("context", {})
    if not isinstance(context, dict):
        context = {}
    system_prompt = (
        "Kamu adalah VERDICAPS AI, asisten edukasi budidaya tanaman cabai. "
        "Jawab dalam bahasa Indonesia yang jelas, praktis, dan tidak berlebihan. "
        "Gunakan data konteks sistem hanya sebagai informasi pendukung. "
        "Hasil YOLO adalah indikasi visual, bukan diagnosis pasti; jangan mengklaim penyakit terkonfirmasi. "
        "Jangan mengarang data sensor, dosis pestisida, atau kepastian penyebab. "
        "Jika informasi belum cukup, minta foto/gejala tambahan atau sarankan konfirmasi kepada penyuluh pertanian. "
        "Utamakan pengamatan, sanitasi kebun, dan praktik budidaya aman. "
        f"Konteks VERDICAPS saat ini: {json.dumps(context, ensure_ascii=False)}. "
        + ("Riwayat percakapan:\n" + "\n".join(history_lines) if history_lines else "")
    )
    try:
        client = genai.Client(api_key=GEMINI_API_KEY)
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=system_prompt + "\nPertanyaan pengguna: " + message
        )
        reply = (response.text or "").strip()
        if not reply:
            raise RuntimeError("Gemini mengembalikan jawaban kosong")
        return jsonify({"success": True, "reply": reply, "model": GEMINI_MODEL})
    except Exception as error:
        print("[GEMINI API ERROR]", error)
        return jsonify({"success": False, "message": "Gagal menghubungi Gemini. Periksa API key, kuota, nama model, dan koneksi internet."}), 502
    finally:
        try:
            client.close()
        except Exception:
            pass


# =========================================================
# 12. ROUTE LIVE VIDEO
# =========================================================

@app.route("/video_feed")
def video_feed():

    return Response(
        generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
        headers={
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "Pragma": "no-cache",
            "Connection": "keep-alive"
        }
    )


# =========================================================
# ROUTE KONTROL LIVE AI
# =========================================================

@app.route("/api/live-ai/start", methods=["POST"])
def api_live_ai_start():
    start_live_ai()
    return jsonify({"success": True, "message": "Live AI aktif"})


@app.route("/api/live-ai/stop", methods=["POST"])
def api_live_ai_stop():
    stop_live_ai()
    return jsonify({"success": True, "message": "Live AI dihentikan"})


# =========================================================
# 13. ROUTE FOTO MANUAL
# =========================================================

@app.route(
    "/api/capture",
    methods=["POST"]
)
def manual_capture():

    success, result = capture_and_detect(
        source="manual"
    )

    if not success:

        return jsonify({

            "success": False,

            "message": result

        }), 500

    return jsonify({

        "success": True,

        "message": (
            "Foto tersimpan. YOLO mendeteksi gejala penyakit dan Gemini telah menganalisisnya."
            if result.get("disease_detected")
            else "Foto tersimpan dan dianalisis YOLO. Tidak ada gejala penyakit, jadi foto tidak dikirim ke Gemini."
        ),

        "result": result

    })


# =========================================================
# GEMINI: ANALISIS FOTO TERBARU DARI LOG FOTO
# =========================================================
@app.route("/api/gemini/analyze-latest", methods=["POST"])
def api_gemini_analyze_latest():
    if genai is None:
        return jsonify({"success": False, "message": "SDK Gemini belum terpasang. Jalankan: pip install -U google-genai"}), 503
    if not GEMINI_API_KEY:
        return jsonify({"success": False, "message": "GEMINI_API_KEY belum diatur pada file .env"}), 503

    history = load_history()
    if not history:
        return jsonify({"success": False, "message": "Log Foto masih kosong. Ambil foto terlebih dahulu."}), 404

    latest_item = history[0]
    if not is_disease_class(latest_item.get("detection", "")):
        return jsonify({
            "success": False,
            "message": "Foto ini tidak memiliki deteksi penyakit dari YOLO, jadi tidak dikirim ke Gemini.",
            "detection": latest_item.get("detection")
        }), 400
    filename = os.path.basename(str(latest_item.get("photo", "")))
    if not filename:
        return jsonify({"success": False, "message": "Nama foto terakhir tidak valid."}), 400

    photo_path = os.path.join(PHOTO_FOLDER, filename)
    if not os.path.isfile(photo_path):
        return jsonify({"success": False, "message": "File foto terakhir tidak ditemukan di folder Log Foto."}), 404

    frame = cv2.imread(photo_path)
    if frame is None:
        return jsonify({"success": False, "message": "Foto terakhir gagal dibaca."}), 500

    try:
        # Konversi confidence dari format persen pada riwayat ke skala 0-1.
        confidence_value = float(latest_item.get("confidence", 0) or 0) / 100.0
        analysis = analyze_capture_with_gemini(
            frame,
            latest_item.get("detection", "Tidak terdeteksi"),
            confidence_value,
            {"keterangan": "Data sensor tidak dilampirkan pada analisis foto ini."}
        )
        latest_item["gemini_analysis"] = analysis
        latest_item["gemini_analyzed_at"] = format_time(current_time())
        save_history(history)

        # Perbarui status dashboard hanya jika foto yang dianalisis memang foto terbaru.
        if latest_status.get("photo") == filename:
            latest_status["gemini_analysis"] = analysis

        failed = analysis.startswith((
            "Analisis Gemini gagal", "Analisis Gemini belum", "Analisis Gemini tidak tersedia"
        ))
        return jsonify({
            "success": not failed,
            "message": analysis if failed else "Foto terakhir berhasil dianalisis Gemini.",
            "photo": filename,
            "time": latest_item.get("time"),
            "detection": latest_item.get("detection"),
            "confidence": latest_item.get("confidence"),
            "analysis": analysis
        }), (503 if failed else 200)
    except Exception as error:
        print("[GEMINI LATEST PHOTO ERROR]", error)
        return jsonify({"success": False, "message": "Gagal menganalisis foto terakhir: " + str(error)[:250]}), 500


# =========================================================
# 14. ROUTE STATUS
# =========================================================

@app.route("/api/status")
def api_status():

    return jsonify(latest_status)


# =========================================================
# 15. ROUTE RIWAYAT
# =========================================================

@app.route("/api/history")
def api_history():
    # load_history() sudah menyaring data lama yang tidak lengkap.
    return jsonify(load_history())


# =========================================================
# ROUTE PEMBERITAHUAN DASHBOARD
# =========================================================

@app.route("/api/notifications", methods=["GET"])
def api_notifications():
    with notification_lock:
        items = load_notifications()
    return jsonify({"success": True, "data": items})


# =========================================================
# ROUTE INFLUXDB: TES KONEKSI
# =========================================================

@app.route("/api/influx/test", methods=["GET"])
def api_influx_test():
    if not influx_ready():
        return jsonify({
            "success": False,
            "message": "InfluxDB belum dikonfigurasi. Periksa file .env dan token."
        }), 503

    try:
        health = influx_client.health()
        if str(health.status).lower() != "pass":
            raise RuntimeError("InfluxDB belum berstatus sehat")

        test_point = (
            Point("verdicaps_connection")
            .field("connection", "success")
            .time(datetime.now(timezone.utc), WritePrecision.S)
        )
        influx_write_api.write(
            bucket=INFLUX_BUCKET,
            org=INFLUX_ORG,
            record=test_point
        )
        return jsonify({
            "success": True,
            "message": "InfluxDB terhubung dan data uji berhasil disimpan"
        })
    except Exception as error:
        print("[INFLUXDB TEST ERROR]", error)
        return jsonify({"success": False, "message": str(error)}), 503


# =========================================================
# ROUTE INFLUXDB: TERIMA DATA SOIL MOISTURE DARI APK
# =========================================================

@app.route("/api/soil", methods=["POST"])
def api_receive_soil():
    if not influx_ready():
        return jsonify({"success": False, "message": "InfluxDB belum siap"}), 503

    data = request.get_json(silent=True) or {}
    try:
        raw = float(data["raw"])
        moisture = float(data["moisture"])
        if (not math.isfinite(raw) or not math.isfinite(moisture)
                or raw < 0 or raw > 4095 or moisture < 0 or moisture > 100):
            raise ValueError("Nilai raw harus 0-4095 dan moisture harus 0-100")
    except (KeyError, TypeError, ValueError) as error:
        return jsonify({"success": False, "message": str(error)}), 400

    try:
        point = (
            Point("soil_moisture")
            .tag("device", "esp32-wroom")
            .field("raw", int(round(raw)))
            .field("moisture", moisture)
            .time(datetime.now(timezone.utc), WritePrecision.S)
        )
        influx_write_api.write(
            bucket=INFLUX_BUCKET,
            org=INFLUX_ORG,
            record=point
        )
        check_soil_notification(moisture)
        return jsonify({
            "success": True,
            "message": "Data soil moisture berhasil disimpan",
            "data": {"raw": int(round(raw)), "moisture": moisture}
        })
    except Exception as error:
        print("[INFLUXDB SOIL WRITE ERROR]", error)
        return jsonify({"success": False, "message": "Gagal menyimpan data soil moisture"}), 503


# =========================================================
# ROUTE INFLUXDB: DATA SOIL MOISTURE TERBARU
# =========================================================

@app.route("/api/soil/latest", methods=["GET"])
def api_soil_latest():
    if not influx_ready():
        return jsonify({"success": False, "message": "InfluxDB belum siap", "data": None}), 503

    flux = f"""from(bucket: "{INFLUX_BUCKET}")
  |> range(start: -30d)
  |> filter(fn: (r) => r["_measurement"] == "soil_moisture")
  |> filter(fn: (r) => r["_field"] == "raw" or r["_field"] == "moisture")
  |> last()
  |> pivot(rowKey:["_time"], columnKey:["_field"], valueColumn:"_value")
  |> sort(columns:["_time"], desc:true)
  |> limit(n:1)"""
    try:
        tables = influx_query_api.query(query=flux, org=INFLUX_ORG)
        for table in tables:
            for record in table.records:
                values = record.values
                return jsonify({
                    "success": True,
                    "data": {
                        "raw": values.get("raw"),
                        "moisture": values.get("moisture"),
                        "time": record.get_time().astimezone().strftime("%d-%m-%Y %H:%M:%S")
                    }
                })
        return jsonify({"success": True, "data": None, "message": "Belum ada data soil moisture"})
    except Exception as error:
        print("[INFLUXDB SOIL QUERY ERROR]", error)
        return jsonify({"success": False, "data": None, "message": "Gagal membaca data soil moisture"}), 503


# =========================================================
# ROUTE INFLUXDB: RIWAYAT SOIL MOISTURE
# =========================================================

@app.route("/api/soil/history", methods=["GET"])
def api_soil_history():
    if not influx_ready():
        return jsonify({"success": False, "message": "InfluxDB belum siap", "data": []}), 503

    allowed_ranges = {"1h", "6h", "12h", "24h", "7d", "30d"}
    selected_range = request.args.get("range", "24h")
    if selected_range not in allowed_ranges:
        return jsonify({"success": False, "message": "Range tidak valid", "data": []}), 400

    flux = f"""from(bucket: "{INFLUX_BUCKET}")
  |> range(start: -{selected_range})
  |> filter(fn: (r) => r["_measurement"] == "soil_moisture")
  |> filter(fn: (r) => r["_field"] == "raw" or r["_field"] == "moisture")
  |> pivot(rowKey:["_time"], columnKey:["_field"], valueColumn:"_value")
  |> sort(columns:["_time"])"""
    try:
        tables = influx_query_api.query(query=flux, org=INFLUX_ORG)
        rows = []
        for table in tables:
            for record in table.records:
                values = record.values
                rows.append({
                    "time": record.get_time().astimezone().isoformat(),
                    "raw": values.get("raw"),
                    "moisture": values.get("moisture")
                })
        return jsonify({"success": True, "range": selected_range, "data": rows})
    except Exception as error:
        print("[INFLUXDB SOIL HISTORY ERROR]", error)
        return jsonify({"success": False, "message": "Gagal membaca riwayat soil moisture", "data": []}), 503


# =========================================================
# 16. ROUTE FOTO
# =========================================================

@app.route("/photo/<path:filename>")
def show_photo(filename):

    return send_from_directory(
        PHOTO_FOLDER,
        filename
    )


# =========================================================
# 17. ROUTE FOTO TERAKHIR
# =========================================================

@app.route("/latest_photo")
def latest_photo():

    history = load_history()

    if not history:

        return jsonify({
            "message": "Belum ada foto"
        }), 404

    filename = history[0]["photo"]

    return send_from_directory(
        PHOTO_FOLDER,
        filename
    )


# =========================================================
# 18. MENJALANKAN SISTEM
# =========================================================

if __name__ == "__main__":

    print()
    print("======================================")
    print("       VERDICAPS AI DASHBOARD")
    print("======================================")

    print("XIAOMI C301:", CAMERA_URL)
    print("LIVE VIDEO: Flask /video_feed")
    print("LIVE AI   : YOLO otomatis saat live video aktif")
    print("MODEL     :", MODEL_PATH)
    print("GEMINI    :", GEMINI_MODEL, "| API key:", "TERPASANG" if GEMINI_API_KEY else "BELUM DIATUR")
    print("INFLUXDB  :", INFLUX_URL, "| bucket:", INFLUX_BUCKET)
    print("SOIL API  : POST /api/soil")
    print("FONNTE    :", "AKTIF" if FONNTE_ENABLED else "NONAKTIF")
    print("WA TARGET :", "TERPASANG" if FONNTE_TARGET else "BELUM DIATUR")
    print("SOIL LIMIT:", f"{SOIL_DRY_THRESHOLD:.1f}%")
    print(
        "AUTO FOTO : Setiap hari pukul "
        "07.00, 12.00, 16.00 WIB"
    )

    print("======================================")

    scheduler_thread = threading.Thread(
        target=automatic_photo_worker,
        daemon=True
    )

    scheduler_thread.start()

    app.run(
        host="0.0.0.0",
        port=5000,
        debug=False,
        threaded=True,
        use_reloader=False
    )
