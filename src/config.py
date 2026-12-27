import os
import cv2

PROJE_KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BAYRAK_KLASORU = os.path.join(PROJE_KOK, "bayraklar")

HEDEF_BOYUT = (100, 60)

YONLER = [
    "normal", "90° döndürülmüş", "180° döndürülmüş", "270° döndürülmüş",
    "aynalı", "aynalı + 90°", "aynalı + 180°", "aynalı + 270°",
]
DONDUR = [None, cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_180, cv2.ROTATE_90_COUNTERCLOCKWISE]

# Tanıma eşikleri ve ağırlıkları (tüm ayarlar tek yerde)
LAB_OLCEK = 100.0        # Bu uzaklıkta lab skoru 0 olur
LAB_AGIRLIK = 0.10
ADAY_SAYISI_K = 12
COKLU_ESIK = 0.86
TEKLI_GUVEN_ESIK = 0.90
ADAY_FARK_ESIK = 0.03 # Liderle arasındaki fark bundan küçükse aday olarak göster

# Çizim renkleri (BGR)
RENKLER = [
    (0, 255, 0), (255, 0, 0), (0, 0, 255),
    (0, 200, 255), (255, 0, 255), (255, 255, 0),
]
