"""
YOLOv8 Sürücü Kontrol Sistemi - Gerçek Zamanlı Kamera Tespiti
==============================================================
OpenCV ile webcam görüntüsü üzerinde eğitilmiş modeli çalıştırır.
Sınıflar: Open Eye, Closed Eye, Cigarette, Phone, Seatbelt
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import time
from pathlib import Path

import cv2
from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_CANDIDATES = [
    PROJECT_ROOT / "rapor" / "best.pt",
    PROJECT_ROOT / "runs" / "detect" / "driver_control" / "weights" / "best.pt",
]

CAMERA_INDEX = 0
CONF_THRESHOLD = 0.45
USE_CPU = False
IMG_SIZE = 640

CLASS_COLORS = {
    "Open Eye": (0, 200, 0),
    "Closed Eye": (0, 0, 255),
    "Cigarette": (0, 140, 255),
    "Phone": (255, 0, 255),
    "Seatbelt": (255, 200, 0),
}

ALERT_CLASSES = {"Closed Eye", "Cigarette", "Phone"}


def find_model_path() -> Path:
    for path in MODEL_CANDIDATES:
        if path.exists():
            return path
    raise FileNotFoundError(
        "Model bulunamadı. Önce train.py ile eğitim yapın veya best.pt yolunu kontrol edin."
    )


def draw_detections(frame, result):
    """Tespit kutularını ve etiketleri OpenCV ile çizer."""
    names = result.names
    boxes = result.boxes

    if boxes is None or len(boxes) == 0:
        return frame, set()

    detected_classes = set()

    for box in boxes:
        conf = float(box.conf[0])
        if conf < CONF_THRESHOLD:
            continue

        cls_id = int(box.cls[0])
        label = names[cls_id]
        detected_classes.add(label)

        x1, y1, x2, y2 = map(int, box.xyxy[0])
        color = CLASS_COLORS.get(label, (255, 255, 255))

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        text = f"{label} {conf:.2f}"
        (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        cv2.rectangle(frame, (x1, y1 - th - baseline - 6), (x1 + tw + 4, y1), color, -1)
        cv2.putText(
            frame, text, (x1 + 2, y1 - baseline - 4),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2,
        )

    return frame, detected_classes


def draw_status_overlay(frame, fps, detected_classes):
    """FPS ve uyarı mesajlarını ekrana yazar."""
    h, w = frame.shape[:2]

    cv2.putText(
        frame, f"FPS: {fps:.1f}", (10, 28),
        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2,
    )

    alerts = [cls for cls in detected_classes if cls in ALERT_CLASSES]
    if alerts:
        msg = "UYARI: " + ", ".join(alerts)
        cv2.rectangle(frame, (0, h - 50), (w, h), (0, 0, 180), -1)
        cv2.putText(
            frame, msg, (10, h - 18),
            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2,
        )

    cv2.putText(
        frame, "Cikis: Q", (w - 120, 28),
        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1,
    )


def main():
    model_path = find_model_path()
    device = "cpu" if USE_CPU else 0

    print("=" * 60)
    print("YOLOv8 Sürücü Kontrol - Gerçek Zamanlı Tespit")
    print("=" * 60)
    print(f"Model: {model_path}")
    print(f"Cihaz: {'CPU' if USE_CPU else 'GPU'}")
    print(f"Kamera: {CAMERA_INDEX}")
    print("Çıkmak için 'Q' tuşuna basın.")
    print("=" * 60)

    model = YOLO(str(model_path))
    cap = cv2.VideoCapture(CAMERA_INDEX)

    if not cap.isOpened():
        raise RuntimeError(f"Kamera acilamadi (index={CAMERA_INDEX}). Baska bir index deneyin.")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    prev_time = time.perf_counter()
    window_name = "Surucu Kontrol - YOLOv8"

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Kare okunamadi, cikiliyor...")
                break

            results = model.predict(
                frame,
                imgsz=IMG_SIZE,
                conf=CONF_THRESHOLD,
                device=device,
                verbose=False,
            )

            annotated, detected = draw_detections(frame.copy(), results[0])

            now = time.perf_counter()
            fps = 1.0 / max(now - prev_time, 1e-6)
            prev_time = now

            draw_status_overlay(annotated, fps, detected)
            cv2.imshow(window_name, annotated)

            if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("Kamera kapatildi.")


if __name__ == "__main__":
    main()
