import os, cv2, numpy as np
from ulkeler import ulkeler

klasor = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bayraklar")

# ---------- 1) Veritabanı ----------
def hazirla(yol):
    veri = np.fromfile(yol, np.uint8)
    img = cv2.imdecode(veri, cv2.IMREAD_UNCHANGED) if veri.size else None
    if img is None: return None
    if img.ndim == 2: img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 2: img = cv2.cvtColor(img[:, :, 0], cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        y, x = np.where(img[:, :, 3] > 0)
        if len(y): img = img[y.min():y.max()+1, x.min():x.max()+1]
        a = img[:, :, 3:4].astype(np.float32) / 255.0
        img = (img[:, :, :3].astype(np.float32) * a + 255.0 * (1.0 - a)).astype(np.uint8)
    return cv2.resize(img[:, :, :3], (100, 60))

kodlar, resimler = [], []
for dosya in sorted(os.listdir(klasor)):
    kod = dosya[:-4].upper()
    if dosya.lower().endswith(".png") and len(kod) == 2 and kod.isalpha():
        r = hazirla(os.path.join(klasor, dosya))
        if r is not None: kodlar.append(kod); resimler.append(r)

# ---------- 2) Renk imzası ----------
def renk_imzasi(img):
    H, S, V = [c.astype(int) for c in cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2HSV))]
    r = (S >= 80) & (V > 60)
    sinif = [r & ((H <= 7) | (H >= 168)), r & (H > 7) & (H <= 18), r & (H > 18) & (H <= 38),
            r & (H > 38) & (H <= 85), r & (H > 85) & (H <= 135), r & (H > 135) & (H < 168),
            (S < 80) & (V > 100), (V <= 60) | ((S < 80) & (V <= 100))]
    return np.sqrt([s.mean() for s in sinif]).astype(np.float32)

# ---------- Deneme ----------
if __name__ == "__main__":
    print(f"Yüklenen bayrak sayısı: {len(kodlar)}")
    adlar = ["kırmızı", "turuncu", "sarı", "yeşil", "mavi", "mor", "beyaz", "siyah"]
    k = kodlar[0]
    print(f"\n{ulkeler.get(k, k)} bayrağının renk imzası (karekökü alınmış oranlar):")
    for ad, d in zip(adlar, renk_imzasi(resimler[0])):
        print(f"  {ad:8s}: {d:.2f}")