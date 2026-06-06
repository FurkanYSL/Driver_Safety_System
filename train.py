"""
YOLOv8 Sürücü Kontrol Sistemi - Model Eğitimi
=============================================
Bu script YOLOv8 kullanarak sürücü davranışı tespiti için model eğitir.
Sınıflar: Open Eye, Closed Eye, Cigarette, Phone, Seatbelt
"""

# OpenMP libiomp5md.dll çakışmasını önle (NumPy/MKL ile)
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import csv
import json
import shutil
from datetime import datetime
from pathlib import Path

from ultralytics import YOLO


# Yapılandırma
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_YAML = PROJECT_ROOT / "Dataset" / "data.yaml"
REPORT_DIR = PROJECT_ROOT / "rapor"
MODEL_SIZE = "s"  # n, s, m, l, x - n en hızlı, x en doğru

# torchvision NMS CUDA hatası alırsanız: pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu118
USE_CPU = False


def train_model():
    """YOLOv8 modelini eğitir."""
    print("=" * 60)
    print("YOLOv8 Sürücü Kontrol Sistemi - Model Eğitimi")
    print("=" * 60)
    
    if not DATA_YAML.exists():
        raise FileNotFoundError(f"Veri seti bulunamadı: {DATA_YAML}")
    
    # data.yaml'daki path'i mutlak yol ile güncelle (Ultralytics yanlış dizin kullanıyor)
    dataset_path = DATA_YAML.parent.resolve()
    with open(DATA_YAML, "r", encoding="utf-8") as f:
        data_config = f.read()
    # path satırını güncelle (Unix-style slash Ultralytics için daha güvenilir)
    path_str = str(dataset_path).replace("\\", "/")
    if "path:" in data_config:
        lines = data_config.split("\n")
        new_lines = [f"path: {path_str}" if line.strip().startswith("path:") else line for line in lines]
        data_config = "\n".join(new_lines)
        with open(DATA_YAML, "w", encoding="utf-8") as f:
            f.write(data_config)
    
    # Model yükle (YOLOv8n - nano, hızlı eğitim için)
    model = YOLO(f"yolov8{MODEL_SIZE}.pt")
    
    # Eğitim (epochs: tam eğitim için 100, hızlı test için 10)
    train_device = "cpu" if USE_CPU else 0
    print(f"Eğitim cihazı: {'CPU' if USE_CPU else 'GPU'}")
    train_amp = not USE_CPU  # AMP sadece GPU'da
    results = model.train(
        data=str(DATA_YAML),
        epochs=100,
        imgsz=640,
        batch=32 if USE_CPU else 16,
        patience=20,
        save=True,
        device=train_device,
        amp=train_amp,
        project=str(PROJECT_ROOT / "runs" / "detect"),
        name="driver_control",
        exist_ok=True,
        pretrained=True,
        optimizer="AdamW",
        verbose=True,
        seed=42,
        deterministic=True,
        plots=True,
    )
    
    return results, model


def generate_report(model, results):
    """Eğitim sonrası rapor ve metrikleri oluşturur."""
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    
    # En son eğitim çıktı klasörünü bul
    run_dir = PROJECT_ROOT / "runs" / "detect" / "driver_control"
    if not run_dir.exists():
        # Alternatif: en son oluşturulan klasör
        detect_dir = PROJECT_ROOT / "runs" / "detect"
        if detect_dir.exists():
            dirs = sorted(detect_dir.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True)
            run_dir = dirs[0] if dirs else run_dir
    
    print(f"\nRapor oluşturuluyor: {REPORT_DIR}")
    
    # Validation çalıştır ve metrikleri al (grafikler runs/detect/val'e kaydedilir)
    metrics = model.val(data=str(DATA_YAML), save_hybrid=False)
    
    # Metrikleri topla (Ultralytics BoxMetrics yapısı)
    box = metrics.box
    p_mean = float(getattr(box, 'mp', 0) or 0)
    r_mean = float(getattr(box, 'mr', 0) or 0)
    map50 = float(getattr(box, 'map50', 0) or 0)
    map5095 = float(getattr(box, 'map', 0) or 0)
    
    report_data = {
        "eğitim_tarihi": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "model": f"YOLOv8{MODEL_SIZE}",
        "sınıflar": ["Open Eye", "Closed Eye", "Cigarette", "Phone", "Seatbelt"],
        "metrikler": {
            "precision": p_mean,
            "recall": r_mean,
            "mAP50": map50,
            "mAP50-95": map5095,
        },
        "sınıf_bazlı_metrikler": {}
    }
    
    # F1-Score hesapla: F1 = 2 * (P * R) / (P + R)
    if p_mean + r_mean > 0:
        report_data["metrikler"]["f1_score"] = 2 * (p_mean * r_mean) / (p_mean + r_mean)
    else:
        report_data["metrikler"]["f1_score"] = 0.0
    
    # Sınıf bazlı metrikler
    p_list = getattr(box, 'p', None)
    r_list = getattr(box, 'r', None)
    ap50_list = getattr(box, 'ap50', None)
    if p_list is not None and len(p_list) > 0:
        for i, class_name in enumerate(report_data["sınıflar"]):
            p_val = float(p_list[i]) if i < len(p_list) else 0
            r_val = float(r_list[i]) if r_list is not None and i < len(r_list) else 0
            f1 = 2 * (p_val * r_val) / (p_val + r_val) if (p_val + r_val) > 0 else 0
            ap50_val = float(ap50_list[i]) if ap50_list is not None and i < len(ap50_list) else 0
            report_data["sınıf_bazlı_metrikler"][class_name] = {
                "precision": p_val,
                "recall": r_val,
                "f1_score": f1,
                "mAP50": ap50_val,
            }
    
    # Metrikleri JSON olarak kaydet
    with open(REPORT_DIR / "metrikler.json", "w", encoding="utf-8") as f:
        json.dump(report_data, f, indent=2, ensure_ascii=False)
    
    # Rapor için CSV tablosu (Excel'e aktarılabilir)
    with open(REPORT_DIR / "metrikler.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["Metrik", "Değer"])
        writer.writerow(["Precision", f"{report_data['metrikler']['precision']:.4f}"])
        writer.writerow(["Recall", f"{report_data['metrikler']['recall']:.4f}"])
        writer.writerow(["F1-Score", f"{report_data['metrikler']['f1_score']:.4f}"])
        writer.writerow(["mAP50", f"{report_data['metrikler']['mAP50']:.4f}"])
        writer.writerow(["mAP50-95", f"{report_data['metrikler']['mAP50-95']:.4f}"])
        writer.writerow([])
        writer.writerow(["Sınıf", "Precision", "Recall", "F1-Score", "mAP50"])
        for cls, m in report_data["sınıf_bazlı_metrikler"].items():
            writer.writerow([cls, f"{m['precision']:.4f}", f"{m['recall']:.4f}", f"{m['f1_score']:.4f}", f"{m['mAP50']:.4f}"])
    
    # Rapor metnini oluştur
    report_text = f"""
╔══════════════════════════════════════════════════════════════╗
║     YOLOv8 SÜRÜCÜ KONTROL SİSTEMİ - EĞİTİM RAPORU           ║
╚══════════════════════════════════════════════════════════════╝

Eğitim Tarihi: {report_data['eğitim_tarihi']}
Model: {report_data['model']}

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
GENEL METRİKLER
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  Precision:     {report_data['metrikler']['precision']:.4f}
  Recall:        {report_data['metrikler']['recall']:.4f}
  F1-Score:      {report_data['metrikler']['f1_score']:.4f}
  mAP50:         {report_data['metrikler']['mAP50']:.4f}
  mAP50-95:      {report_data['metrikler']['mAP50-95']:.4f}

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
SINIF BAZLI METRİKLER
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""
    
    for class_name, m in report_data["sınıf_bazlı_metrikler"].items():
        report_text += f"\n  {class_name}:\n"
        report_text += f"    Precision: {m['precision']:.4f}  Recall: {m['recall']:.4f}  F1: {m['f1_score']:.4f}\n"
    
    report_text += "\n" + "━" * 66 + "\n"
    
    # Raporu kaydet
    with open(REPORT_DIR / "rapor.txt", "w", encoding="utf-8") as f:
        f.write(report_text)
    
    print(report_text)
    
    # Grafikleri rapor klasörüne kopyala (eğitim çıktıları)
    if run_dir.exists():
        for f in run_dir.glob("*.png"):
            shutil.copy2(f, REPORT_DIR / f.name)
            print(f"  Kopyalandı: {f.name}")
    
    # Validation grafikleri - runs/detect/ altındaki tüm val* klasörlerini tara
    detect_dir = PROJECT_ROOT / "runs" / "detect"
    if detect_dir.exists():
        for subdir in detect_dir.iterdir():
            if subdir.is_dir() and "val" in subdir.name.lower():
                for f in subdir.glob("*.png"):
                    dst = REPORT_DIR / f.name
                    if not dst.exists() or f.stat().st_mtime > dst.stat().st_mtime:
                        shutil.copy2(f, dst)
                        print(f"  Kopyalandı ({subdir.name}): {f.name}")
    
    weights_dir = run_dir / "weights"
    if weights_dir.exists():
        best_model = weights_dir / "best.pt"
        if best_model.exists():
            shutil.copy2(best_model, REPORT_DIR / "best.pt")
            print(f"  En iyi model kopyalandı: best.pt")
    
    return report_data


def main():
    """Ana eğitim ve raporlama akışı."""
    try:
        # Eğitim
        results, model = train_model()
        
        # Rapor oluştur
        report = generate_report(model, results)
        
        print("\n" + "=" * 60)
        print("EĞİTİM TAMAMLANDI!")
        print(f"Rapor ve grafikler: {REPORT_DIR}")
        print("=" * 60)
        print("\nRapor klasöründeki dosyalar:")
        print("  - rapor.txt          : Metin raporu")
        print("  - metrikler.json     : Tüm metrikler (JSON)")
        print("  - confusion_matrix.png")
        print("  - confusion_matrix_normalized.png")
        print("  - F1_curve.png")
        print("  - P_curve.png")
        print("  - R_curve.png")
        print("  - PR_curve.png")
        print("  - results.png        : Eğitim grafikleri")
        print("  - best.pt            : En iyi model ağırlıkları")
        
    except Exception as e:
        print(f"\nHATA: {e}")
        raise


if __name__ == "__main__":
    main()
