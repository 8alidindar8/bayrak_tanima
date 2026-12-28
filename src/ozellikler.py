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

def _dort_kose_bul(kontur):
    """Konturdan 4 köşeli bir dış dörtgen çıkarabiliyorsa döndürür, yoksa None."""
    zarf = cv2.convexHull(kontur)
    cevre = cv2.arcLength(zarf, True)
    alan = cv2.contourArea(zarf)
    if cevre <= 0 or alan <= 0:
        return None
    for oran in (0.02, 0.03, 0.04, 0.06, 0.08):
        yaklasik = cv2.approxPolyDP(zarf, oran * cevre, True)
        if len(yaklasik) == 4 and cv2.isContourConvex(yaklasik):
            if cv2.contourArea(yaklasik) / alan >= 0.80:
                return yaklasik.reshape(4, 2).astype(np.float32)
    return None


def egik_duzelt(img, maske):
    """Eğik/paralelkenar duran bayrağı 4 köşesinden (bulunamazsa kutusundan) düzleştirir."""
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

    aci_sapma = min(abs(aci), abs(90 - abs(aci)))
    if aci_sapma < 15:
        return None

    pts = _dort_kose_bul(en_buyuk)
    if pts is not None:
        pts = koseleri_sirala(pts)
    else:
        if (alan / dik_alan) < 0.78:
            return None
        p = cv2.boxPoints(rect).astype(np.float32)
        if np.linalg.norm(p[1] - p[0]) < np.linalg.norm(p[2] - p[1]):
            p = np.roll(p, -1, axis=0)
        if (p[0, 1] + p[1, 1]) > (p[2, 1] + p[3, 1]):
            p = np.roll(p, 2, axis=0)
        if p[0, 0] > p[1, 0]:
            p = p[[1, 0, 3, 2]]
        pts = p

    tw, th = HEDEF_BOYUT
    hedef = np.array([[0, 0], [tw - 1, 0], [tw - 1, th - 1], [0, th - 1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(pts, hedef)
    duz_img = cv2.warpPerspective(img, M, HEDEF_BOYUT, borderMode=cv2.BORDER_REPLICATE)
    duz_maske = cv2.warpPerspective(maske, M, HEDEF_BOYUT, borderValue=0)
    return duzelt(duz_img, duz_maske)

def renk_imzasi(img):
    """HSV tabanlı 8 sınıflı doğrusal renk oranları (toplamı 1.0)."""
    H, S, V = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2HSV))
    r = (S >= 60) & (V > 60)  # açık mavi (Arjantin vb.) beyaza kaçmasın
    sinif = [
        r & ((H <= 7) | (H >= 168)),
        r & (H > 7) & (H <= 18),
        r & (H > 18) & (H <= 38),
        r & (H > 38) & (H <= 85),
        r & (H > 85) & (H <= 135),
        r & (H > 135) & (H < 168),
        (S < 60) & (V > 100),
        (V <= 60) | ((S < 60) & (V <= 100)),
    ]
    return np.array([s.mean() for s in sinif], dtype=np.float32)


def bolge_imzasi(img):
    """Tam bayrak + 3 yatay + 3 dikey + 4 kadran renk oranları (11 x 8 = 88 değer)."""
    if img.shape[:2] != (HEDEF_BOYUT[1], HEDEF_BOYUT[0]):
        img = cv2.resize(img, HEDEF_BOYUT)
    p = [
        img,
        img[:20], img[20:40], img[40:],
        img[:, :33], img[:, 33:66], img[:, 66:],
        img[:30, :50], img[:30, 50:], img[30:, :50], img[30:, 50:],
    ]
    return np.concatenate([renk_imzasi(x) for x in p])


def baskin_renk(img):
    """Bayrakta en çok bulunan rengin oranı (1 = tek renk)."""
    return float(renk_imzasi(cv2.resize(img, HEDEF_BOYUT)).max())


def yonler(img):
    """Resmin 8 duruşunu üretir (4 döndürme x aynalı/aynasız)."""
    sonuc = []
    for ayna in (False, True):
        t = cv2.flip(img, 1) if ayna else img
        for d in DONDUR:
            sonuc.append(t if d is None else cv2.resize(cv2.rotate(t, d), HEDEF_BOYUT))
    return sonuc



def koseleri_sirala(koseler):
    """4 köşeyi saat yönünde [sol-üst, sağ-üst, sağ-alt, sol-alt] sırasına koyar."""
    pts = np.array(koseler, dtype=np.float32)
    merkez = pts.mean(axis=0)
    acilar = np.arctan2(pts[:, 1] - merkez[1], pts[:, 0] - merkez[0])
    pts = pts[np.argsort(acilar)]
    bas = int(np.argmin(pts[:, 0] + pts[:, 1]))
    return np.roll(pts, -bas, axis=0)


def perspektif_kes(sahne, koseler):
    """4 köşeli (yamuk/eğik) seçimi dik 100x60 dikdörtgene düzleştirir."""
    pts = koseleri_sirala(koseler)
    tw, th = HEDEF_BOYUT
    hedef = np.array([[0, 0], [tw - 1, 0], [tw - 1, th - 1], [0, th - 1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(pts, hedef)
    return cv2.warpPerspective(sahne, M, HEDEF_BOYUT, borderMode=cv2.BORDER_REPLICATE)