import cv2
import numpy as np
from src.config import HEDEF_BOYUT, DONDUR


def duzelt(img, maske=None):
    """Dalgayı sütun bazlı düzleştirir."""
    if maske is None or not (0.15 <= np.mean(maske > 0) <= 0.98):
        return cv2.resize(img, HEDEF_BOYUT)
    h, w = maske.shape
    sutunlar = []
    for x in range(w):
        ys = np.where(maske[:, x] > 0)[0]
        if len(ys) >= 0.3 * h:
            sutunlar.append(cv2.resize(img[ys[0]:ys[-1] + 1, x:x + 1], (1, HEDEF_BOYUT[1])))
    if len(sutunlar) >= 10:
        return cv2.resize(np.hstack(sutunlar), HEDEF_BOYUT)
    return cv2.resize(img, HEDEF_BOYUT)

def egik_duzelt(img, maske):
    """Belirgin şekilde eğik (çapraz) duran dikdörtgen bayrağı döndürüp düzleştirir."""
    if maske is None:
        return None
    kont, _ = cv2.findContours(maske, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not kont:
        return None
    en_buyuk = max(kont, key=cv2.contourArea)
    alan = cv2.contourArea(en_buyuk)
    h, w = maske.shape
    if alan < 0.2 * h * w:
        return None

    rect = cv2.minAreaRect(en_buyuk)
    (_, _), (rw, rh), aci = rect
    dik_alan = rw * rh
    if dik_alan <= 0:
        return None

    # Düz/hafif dalgalı bayraklara (<15°) veya dikdörtgene benzemeyen şekillere dokunma
    aci_sapma = min(abs(aci), abs(90 - abs(aci)))
    if aci_sapma < 15 or (alan / dik_alan) < 0.78:
        return None

    # Köşeler zaten çevresel sıradadır; uzun kenarı her zaman üst kenar (p[0]->p[1]) yap
    p = cv2.boxPoints(rect).astype(np.float32)
    if np.linalg.norm(p[1] - p[0]) < np.linalg.norm(p[2] - p[1]):
        p = np.roll(p, -1, axis=0)

    tw, th = HEDEF_BOYUT
    hedef = np.array([[0, 0], [tw - 1, 0], [tw - 1, th - 1], [0, th - 1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(p, hedef)

    duz_img = cv2.warpPerspective(img, M, HEDEF_BOYUT, borderMode=cv2.BORDER_REPLICATE)
    duz_maske = cv2.warpPerspective(maske, M, HEDEF_BOYUT, borderValue=0)
    return duzelt(duz_img, duz_maske)

def renk_imzasi(img):
    """HSV tabanlı 8 sınıflı renk dağılımı."""
    H, S, V = [c.astype(int) for c in cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2HSV))]
    r = (S >= 80) & (V > 60)
    sinif = [
        r & ((H <= 7) | (H >= 168)),
        r & (H > 7) & (H <= 18),
        r & (H > 18) & (H <= 38),
        r & (H > 38) & (H <= 85),
        r & (H > 85) & (H <= 135),
        r & (H > 135) & (H < 168),
        (S < 80) & (V > 100),
        (V <= 60) | ((S < 80) & (V <= 100)),
    ]
    return np.sqrt([s.mean() for s in sinif]).astype(np.float32)


def bolge_imzasi(img):
    """Tüm bayrak + 3 yatay + 3 dikey şeridin renk imzası (56 değer)."""
    p = [img, img[:20], img[20:40], img[40:], img[:, :33], img[:, 33:66], img[:, 66:]]
    return np.concatenate([renk_imzasi(x) for x in p])


def baskin_renk(img):
    """Bayrakta en çok bulunan rengin oranı (1 = tek renk)."""
    return float((renk_imzasi(cv2.resize(img, HEDEF_BOYUT)) ** 2).max())


def yonler(img):
    """Resmin 8 duruşunu üretir (4 döndürme x aynalı/aynasız)."""
    sonuc = []
    for ayna in (False, True):
        t = cv2.flip(img, 1) if ayna else img
        for d in DONDUR:
            sonuc.append(t if d is None else cv2.resize(cv2.rotate(t, d), HEDEF_BOYUT))
    return sonuc


def lab_izgara(img, gx=12, gy=8):
    """Bayrağı 12x8 Lab ızgarasına indirir. Parlaklık, gölge için yüzdelik uzatmayla düzeltilir."""
    lab = cv2.cvtColor(
        cv2.GaussianBlur(cv2.resize(img, HEDEF_BOYUT), (5, 5), 0),
        cv2.COLOR_BGR2LAB,
    ).astype(np.float32)
    L = lab[:, :, 0]
    lo, hi = np.percentile(L, 2), np.percentile(L, 98)
    if hi - lo > 60:  # tek renkli bayrakta uzatma yapma (gürültüyü büyütür)
        lab[:, :, 0] = np.clip((L - lo) / (hi - lo), 0, 1) * 255
    return cv2.resize(lab, (gx, gy), interpolation=cv2.INTER_AREA)


def lab_uzaklik(a, b):
    """Hücre başına renk farkının ortalaması (parlaklık yarı ağırlıklı)."""
    d = a - b
    return float(np.sqrt((0.5 * d[:, :, 0]) ** 2 + d[:, :, 1] ** 2 + d[:, :, 2] ** 2).mean())
