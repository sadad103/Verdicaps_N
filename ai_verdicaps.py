import cv2
from ultralytics import YOLO

# Memuat model AI VERDICAPS
model = YOLO("best.pt")

# Alamat streaming ESP32-CAM
URL = "http://10.35.128.82:81/stream"

# Membuka kamera
cap = cv2.VideoCapture(URL)

if not cap.isOpened():
    print("Kamera ESP32-CAM tidak terhubung!")
    exit()

print("VERDICAPS AI AKTIF!")
print("Tekan Q untuk keluar.")

while True:
    ret, frame = cap.read()

    if not ret:
        print("Gagal mengambil gambar dari kamera.")
        break

    # Deteksi penyakit daun cabai
    results = model.predict(
        source=frame,
        conf=0.25,
        imgsz=640,
        verbose=False
    )

    # Menampilkan hasil deteksi
    annotated_frame = results[0].plot()

    cv2.imshow("VERDICAPS - AI Chili Disease Detection", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()