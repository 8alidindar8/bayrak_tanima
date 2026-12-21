import os, cv2, numpy as np, matplotlib.pyplot as plt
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

# ---------- 2) Bayrağı sahnede bulma (GrabCut) ----------
def bolge_bul(sahne, alan_min=0.10, kenar_oran=0.20):
    cv2.setRNGSeed(0)
    h, w = sahne.shape[:2]
    dy, dx = max(8, int(h * kenar_oran)), max(8, int(w * kenar_oran))
    if h <= 2 * dy + 2 or w <= 2 * dx + 2:
        return np.full((h, w), 255, np.uint8), (0, 0, w, h)
    m = np.full((h, w), cv2.GC_PR_BGD, np.uint8)
    m[dy:h-dy, dx:w-dx] = cv2.GC_PR_FGD
    m[:8] = m[-8:] = cv2.GC_BGD
    m[:, :8] = m[:, -8:] = cv2.GC_BGD
    try:
        cv2.grabCut(sahne, m, None, np.zeros((1, 65)), np.zeros((1, 65)), 5, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return np.full((h, w), 255, np.uint8), (0, 0, w, h)
    on = np.where((m == cv2.GC_FGD) | (m == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    on = cv2.morphologyEx(on, cv2.MORPH_OPEN, np.ones((15, 15), np.uint8))
    on = cv2.morphologyEx(on, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    kont, _ = cv2.findContours(on, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if kont:
        zarf = cv2.convexHull(max(kont, key=cv2.contourArea))
        if cv2.contourArea(zarf) / (h * w) >= alan_min:
            maske = np.zeros((h, w), np.uint8)
            cv2.drawContours(maske, [zarf], -1, 255, cv2.FILLED)
            return maske, cv2.boundingRect(zarf)
    return np.full((h, w), 255, np.uint8), (0, 0, w, h)

# ---------- 3) Dalgayı düzleştirme ----------
def duzelt(img, maske=None):
    if maske is None or not (0.15 <= np.mean(maske > 0) <= 0.98):
        return cv2.resize(img, (100, 60))
    h, w = maske.shape
    sutunlar = []
    for x in range(w):
        ys = np.where(maske[:, x] > 0)[0]
        if len(ys) >= 0.3 * h:
            sutunlar.append(cv2.resize(img[ys[0]:ys[-1]+1, x:x+1], (1, 60)))
    return cv2.resize(np.hstack(sutunlar), (100, 60)) if len(sutunlar) >= 10 else cv2.resize(img, (100, 60))

# ---------- 4) Renk imzası ----------
def renk_imzasi(img):
    H, S, V = [c.astype(int) for c in cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2HSV))]
    r = (S >= 80) & (V > 60)
    sinif = [r & ((H <= 7) | (H >= 168)), r & (H > 7) & (H <= 18), r & (H > 18) & (H <= 38),
            r & (H > 38) & (H <= 85), r & (H > 85) & (H <= 135), r & (H > 135) & (H < 168),
            (S < 80) & (V > 100), (V <= 60) | ((S < 80) & (V <= 100))]
    return np.sqrt([s.mean() for s in sinif]).astype(np.float32)

def bolge_imzasi(img):
    p = [img, img[:20], img[20:40], img[40:], img[:, :33], img[:, 33:66], img[:, 66:]]
    return np.concatenate([renk_imzasi(x) for x in p])

db_imza = [bolge_imzasi(img) for img in resimler]

# ---------- 5) Tanıma ----------
def tani(kirp, kirp_maske=None):
    k = bolge_imzasi(duzelt(kirp, kirp_maske))
    skor = [float(np.clip(1 - np.abs(k - d).mean(), 0, 1)) for d in db_imza]
    return [(skor[i], i) for i in np.argsort(skor)[::-1]]

def tani_sahne(sahne, tam_bonus=0.0):
    h, w = sahne.shape[:2]
    tam = tani(sahne)
    adaylar = [(tam[0][0] + tam_bonus, tam, np.full((h, w), 255, np.uint8), (0, 0, w, h))]
    for kenar in (0.20, 0.05):
        maske, (x, y, bw, bh) = bolge_bul(sahne, kenar_oran=kenar)
        if bw * bh < 0.98 * h * w:
            kirp = tani(sahne[y:y+bh, x:x+bw], maske[y:y+bh, x:x+bw])
            adaylar.append((kirp[0][0], kirp, maske, (x, y, bw, bh)))
    _, sira, m, kutu = max(adaylar, key=lambda a: a[0])
    return sira, m, kutu

def emoji(kod):
    return "".join(chr(0x1F1E6 + ord(c) - 65) for c in kod) if len(kod) == 2 and kod.isalpha() else "🏳️"

# ---------- 6) Çalıştır ----------
def goster(dosya_adi):
    yol = os.path.join(os.path.dirname(klasor), dosya_adi)
    veri = np.fromfile(yol, np.uint8)
    sahne = cv2.imdecode(veri, cv2.IMREAD_UNCHANGED) if veri.size else None
    if sahne is None: raise FileNotFoundError(f"Görsel okunamadı: {yol}")
    if sahne.dtype == np.uint16: sahne = (sahne / 256).astype(np.uint8)
    if sahne.ndim == 2: sahne = cv2.cvtColor(sahne, cv2.COLOR_GRAY2BGR)
    elif sahne.shape[2] == 2: sahne = cv2.cvtColor(sahne[:, :, 0], cv2.COLOR_GRAY2BGR)
    elif sahne.shape[2] == 4:
        a = sahne[:, :, 3:4].astype(np.float32) / 255.0
        sahne = (sahne[:, :, :3].astype(np.float32) * a + 255.0 * (1.0 - a)).astype(np.uint8)
    sahne = cv2.resize(sahne, (500, max(1, int(sahne.shape[0] * 500 / sahne.shape[1]))))

    sira, maske, (x, y, w, h) = tani_sahne(sahne)
    adaylar = [(s, i) for s, i in sira[:3] if sira[0][0] - s < 0.03]

    print("Sonuç:" if len(adaylar) == 1 else "⚠️ Emin değilim, olası bayraklar:")
    for s, i in adaylar:
        print(f"  {emoji(kodlar[i])} {ulkeler.get(kodlar[i], kodlar[i])}: %{s*100:.1f}")

    cikti = sahne.copy()
    cv2.rectangle(cikti, (x, y), (x + w - 1, y + h - 1), (0, 255, 0), 2)
    fig, ax = plt.subplots(1, 2 + len(adaylar), figsize=(4 * (2 + len(adaylar)), 3))
    ax[0].imshow(maske, cmap="gray", vmin=0, vmax=255); ax[0].set_title("Maske")
    ax[1].imshow(cv2.cvtColor(cikti, cv2.COLOR_BGR2RGB)); ax[1].set_title("Bulunan bölge")
    for a, (s, i) in zip(ax[2:], adaylar):
        a.imshow(cv2.cvtColor(resimler[i], cv2.COLOR_BGR2RGB))
        a.set_title(f"{ulkeler.get(kodlar[i], kodlar[i])}")
    for a in ax: a.axis("off")
    plt.tight_layout()
    plt.show()

goster("rusya1.jpeg")  # Test etmek istediğin görselin adını buraya yaz