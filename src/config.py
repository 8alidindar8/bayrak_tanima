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
LAB_OLCEK = 60.0         # Bu Lab uzaklığında Lab skoru 0 olur
LAB_AGIRLIK = 0.45       # Renk kesişimi (%55) + kayma toleranslı Lab (%45)
LAB_KAYMA_CEZA = 0.5     # 1 hücre kaydırma için küçük eşitlik bozucu ceza
ADAY_SAYISI_K = 25       # Lab ile yeniden sıralanacak aday sayısı

YON_CEZA = 0.025         # Döndürülmüş/aynalı yön cezası
DIK_YATAY_CEZA = 0.06   # Kutu şekliyle çelişen yön cezası (yatay kutuda 90/270°, dik kutuda 0/180°)

COKLU_ESIK = 0.62        # Çoklu sahnede bayrak kabul eşiği
TEKLI_GUVEN_ESIK = 0.70  # Güvenilir eşleşme eşiği
ADAY_FARK_ESIK = 0.05    # Liderle fark bundan küçükse adayları birlikte göster

# Çizim renkleri (BGR)
RENKLER = [
    (0, 255, 0), (255, 0, 0), (0, 0, 255),
    (0, 200, 255), (255, 0, 255), (255, 255, 0),
]
