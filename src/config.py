import os
import cv2

PROJE_KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BAYRAK_KLASORU = os.path.join(PROJE_KOK, "bayraklar")

HEDEF_BOYUT = (100, 60)

YONLER = [
    "normal", "270° döndürülmüş", "180° döndürülmüş","90° döndürülmüş" ,
    "aynalı", "aynalı + 90°", "aynalı + 180°", "aynalı + 270°",
]
DONDUR = [None, cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_180, cv2.ROTATE_90_COUNTERCLOCKWISE]

# Tanıma eşikleri ve ağırlıkları
ADAY_SAYISI_K = 30      # Örtüşme skoru ile yeniden sıralanacak aday sayısı

COKLU_ESIK = 0.72       # Çoklu sahnede bayrak kabul eşiği
TEKLI_GUVEN_ESIK = 0.85  # Güvenilir eşleşme eşiği
ADAY_FARK_ESIK = 0.05    # Liderle fark bundan küçükse adayları birlikte göster

# Çizim renkleri (BGR)
RENKLER = [
    (0, 255, 0), (255, 0, 0), (0, 0, 255),
    (0, 200, 255), (255, 0, 255), (255, 255, 0),
]
