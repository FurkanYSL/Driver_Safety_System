# YOLOv8 Sürücü Kontrol Sistemi - Model Eğitimi

Bu proje, sürücü davranışı tespiti için YOLOv8 kullanır. Tespit edilen sınıflar:
- **Open Eye** (Açık Göz)
- **Closed Eye** (Kapalı Göz)
- **Cigarette** (Sigara)
- **Phone** (Telefon)
- **Seatbelt** (Emniyet Kemeri)

## Kurulum

```bash
pip install -r requirements.txt
```

## Eğitim Çalıştırma

```bash
python train.py
```

veya Windows'ta:

```bash
py train.py
```

## Eğitim Parametreleri

`train.py` içindeki `train_model()` fonksiyonunda değiştirebilirsiniz:
- **epochs**: 50 (tam eğitim için 100 yapabilirsiniz)
- **MODEL_SIZE**: "n" (n=nano/hızlı, s=small, m=medium, l=large, x=extra/doğru)
- **batch**: 16 (GPU belleğine göre ayarlayın)
- **patience**: 20 (erken durdurma)

## Eğitim Sonrası Rapor

Eğitim tamamlandığında `rapor/` klasöründe şunlar oluşur:

| Dosya | Açıklama |
|-------|----------|
| `rapor.txt` | Metin formatında özet rapor |
| `metrikler.json` | Tüm metrikler (JSON) |
| `metrikler.csv` | Excel'e aktarılabilir tablo |
| `confusion_matrix.png` | Karmaşıklık matrisi |
| `confusion_matrix_normalized.png` | Normalize karmaşıklık matrisi |
| `F1_curve.png` | F1-Score eğrisi |
| `P_curve.png` | Precision eğrisi |
| `R_curve.png` | Recall eğrisi |
| `PR_curve.png` | Precision-Recall eğrisi |
| `results.png` | Eğitim loss/accuracy grafikleri |
| `best.pt` | En iyi model ağırlıkları |

## Rapor Metrikleri

- **Precision**: Doğru tespitlerin oranı
- **Recall**: Tüm gerçek nesnelerin tespit oranı
- **F1-Score**: Precision ve Recall'ın harmonik ortalaması
- **mAP50**: IoU 0.50 eşiğinde ortalama hassasiyet
- **mAP50-95**: IoU 0.50–0.95 aralığında ortalama hassasiyet

## Veri Seti Yapısı

```
Dataset/
├── data.yaml
├── train/
│   ├── images/
│   └── labels/
├── valid/
│   ├── images/
│   └── labels/
└── test/
    ├── images/
    └── labels/
```

## Sonraki Adım: Gerçek Zamanlı Kontrol

Eğitim tamamlandıktan sonra `rapor/best.pt` modeli gerçek zamanlı sürücü kontrol sistemi için kullanılabilir.
