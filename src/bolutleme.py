import cv2
import numpy as np


def bolge_bul(sahne, alan_min=0.10, kenar_oran=0.20):
    """Tekli sahnede GrabCut ile bayrağın maskesini ve kutusunu bulur."""
    cv2.setRNGSeed(0)
    h, w = sahne.shape[:2]
    dy, dx = max(8, int(h * kenar_oran)), max(8, int(w * kenar_oran))
    if h <= 2 * dy + 2 or w <= 2 * dx + 2:
        return np.full((h, w), 255, np.uint8), (0, 0, w, h)
    m = np.full((h, w), cv2.GC_PR_BGD, np.uint8)
    m[dy:h - dy, dx:w - dx] = cv2.GC_PR_FGD
    m[:8] = m[-8:] = cv2.GC_BGD
    m[:, :8] = m[:, -8:] = cv2.GC_BGD
    try:
        cv2.grabCut(sahne, m, None, np.zeros((1, 65)), np.zeros((1, 65)), 5, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return np.full((h, w), 255, np.uint8), (0, 0, w, h)
    on = np.where((m == cv2.GC_FGD) | (m == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    on = cv2.morphologyEx(on, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    on = cv2.morphologyEx(on, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    kont, _ = cv2.findContours(on, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if kont:
        zarf = cv2.convexHull(max(kont, key=cv2.contourArea))
        if cv2.contourArea(zarf) / (h * w) >= alan_min:
            maske = np.zeros((h, w), np.uint8)
            cv2.drawContours(maske, [zarf], -1, 255, cv2.FILLED)
            return maske, cv2.boundingRect(zarf)
    return np.full((h, w), 255, np.uint8), (0, 0, w, h)


def arka_plan_uzakligi(sahne, serit=12, k=6):
    """Her pikselin kenarlardan tahmin edilen arka plana uzaklığını hesaplar."""
    h, w = sahne.shape[:2]
    bulanik = cv2.GaussianBlur(sahne, (5, 5), 0).astype(np.float32)
    yy, xx = np.mgrid[0:h, 0:w]
    ozellik = np.stack(
        [np.ones_like(xx), xx / w, yy / h, (xx / w) ** 2, (xx / w) * (yy / h), (yy / h) ** 2],
        axis=-1,
    ).reshape(-1, 6).astype(np.float32)
    kenar = np.zeros((h, w), bool)
    kenar[:serit] = kenar[-serit:] = True
    kenar[:, :serit] = kenar[:, -serit:] = True
    idx = np.where(kenar.ravel())[0]
    renk = bulanik.reshape(-1, 3)
    secili = idx
    for _ in range(2):  # kötü uyan kenar piksellerini atarak iki tur
        katsayi, *_ = np.linalg.lstsq(ozellik[secili], renk[secili], rcond=None)
        hata = np.linalg.norm(ozellik[idx] @ katsayi - renk[idx], axis=1)
        secili = idx[hata <= np.percentile(hata, 80)]
    yuzey = (ozellik @ katsayi).reshape(h, w, 3)
    uzak_yuzey = np.linalg.norm(bulanik - yuzey, axis=2)
    kriter = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
    _, _, merkez = cv2.kmeans(renk[secili][::3], k, None, kriter, 3, cv2.KMEANS_PP_CENTERS)
    uzak_renk = np.min([np.linalg.norm(bulanik - c, axis=2) for c in merkez], axis=0)
    return np.minimum(uzak_yuzey, uzak_renk)


def bolgeler_bul(sahne, esik=45, alan_min=0.01):
    """Çoklu sahnede arka plandan ayrılan aday parçaları döndürür."""
    cv2.setRNGSeed(0)
    h, w = sahne.shape[:2]
    uzak = arka_plan_uzakligi(sahne)
    m = np.full((h, w), cv2.GC_PR_BGD, np.uint8)
    m[uzak > esik] = cv2.GC_PR_FGD
    m[uzak > 2.5 * esik] = cv2.GC_FGD
    m[uzak < 0.4 * esik] = cv2.GC_BGD
    m[:8] = m[-8:] = cv2.GC_BGD
    m[:, :8] = m[:, -8:] = cv2.GC_BGD
    if not np.any((m == cv2.GC_FGD) | (m == cv2.GC_PR_FGD)):
        return []
    try:
        cv2.grabCut(sahne, m, None, np.zeros((1, 65)), np.zeros((1, 65)), 5, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return []
    on = np.where((m == cv2.GC_FGD) | (m == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    on = cv2.morphologyEx(on, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    on = cv2.morphologyEx(on, cv2.MORPH_OPEN, np.ones((15, 15), np.uint8))
    on = cv2.morphologyEx(on, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    kont, _ = cv2.findContours(on, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    sonuc = []
    for kn in kont:
        if cv2.contourArea(kn) < alan_min * h * w:
            continue
        zarf = cv2.convexHull(kn)
        x, y, bw, bh = cv2.boundingRect(zarf)
        maske = np.zeros((h, w), np.uint8)
        cv2.drawContours(maske, [zarf], -1, 255, cv2.FILLED)
        sonuc.append((maske, (x, y, bw, bh)))
    return sorted(sonuc, key=lambda s: s[1][0])


def yakin(a, b, oran=1.2):
    """İki parçanın kutuları birbirine yakın mı?"""
    (xa, ya, wa, ha), (xb, yb, wb, hb) = a, b
    bx = max(0, max(xa, xb) - min(xa + wa, xb + wb))
    by = max(0, max(ya, yb) - min(ya + ha, yb + hb))
    return bx <= oran * min(wa, wb) and by <= oran * min(ha, hb)


def birlesim(grup, h, w):
    """Parçaları birleştirip tek bir dış zarf çıkarır."""
    m = np.zeros((h, w), np.uint8)
    for p, _ in grup:
        m |= p
    kont, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    zarf = cv2.convexHull(np.vstack(kont))
    m = np.zeros((h, w), np.uint8)
    cv2.drawContours(m, [zarf], -1, 255, cv2.FILLED)
    return m, cv2.boundingRect(zarf)


def kesisim(a, b):
    """İki kutunun ortak alanı."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    iw = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    ih = max(0, min(ay + ah, by + bh) - max(ay, by))
    return iw * ih


def genisletmeler(kutu, diger_kutular, h, w):
    """Kutuyu farklı oranlarda büyütüp aday kutular üretir."""
    x, y, bw, bh = kutu
    for sx in (1, 1.5, 1.75, 2, 2.5, 3):
        for sy in (1, 1.5, 1.75, 2, 2.5, 3):
            if sx == 1 and sy == 1:
                continue
            nw, nh = int(bw * sx), int(bh * sy)
            if not (0.6 <= nw / nh <= 2.5):
                continue
            for ax, ay in ((.5, .5), (0, .5), (1, .5), (.5, 0), (.5, 1)):
                nx, ny = int(x - (nw - bw) * ax), int(y - (nh - bh) * ay)
                if nx < 0 or ny < 0 or nx + nw > w or ny + nh > h:
                    continue
                if any(kesisim((nx, ny, nw, nh), d) > 0.2 * d[2] * d[3] for d in diger_kutular):
                    continue
                yield (nx, ny, nw, nh)


def ust_uste(a, b, tol=0.08):
    """Dikey üst üste, sol ve sağ kenarları hizalı iki kutu mu?"""
    (xa, ya, wa, ha), (xb, yb, wb, hb) = a, b
    m = tol * max(wa, wb)
    bosluk = max(ya, yb) - min(ya + ha, yb + hb)
    return abs(xa - xb) <= m and abs((xa + wa) - (xb + wb)) <= m and bosluk <= 1.5 * min(ha, hb)


def daire_mi(pm, kutu):
    """Parça yuvarlak mı? (Japonya'nın kırmızı dairesi gibi)"""
    x, y, bw, bh = kutu
    if not (0.8 <= bw / bh <= 1.25):
        return False
    kont, _ = cv2.findContours(pm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not kont:
        return False
    k = max(kont, key=cv2.contourArea)
    cevre = cv2.arcLength(k, True)
    return cevre > 0 and 4 * np.pi * cv2.contourArea(k) / cevre ** 2 > 0.85


def daire_kutulari(kutu, digerleri, h, w):
    """Daire biçimli parçanın çevresinde olası bayrak kutuları üretir."""
    x, y, bw, bh = kutu
    cx, cy, d = x + bw / 2, y + bh / 2, (bw + bh) / 2
    for f in (0.6, 0.5, 0.4, 0.33):  # daire çapı / bayrak yüksekliği
        nh = int(d / f)
        for oran in (1.5, 1.667, 2.0):
            nw = int(nh * oran)
            nx, ny = int(cx - nw / 2), int(cy - nh / 2)
            if nx < 0 or ny < 0 or nx + nw > w or ny + nh > h:
                continue
            if any(kesisim((nx, ny, nw, nh), dg) > 0.2 * dg[2] * dg[3] for dg in digerleri):
                continue
            yield (nx, ny, nw, nh)


def uzatmalar(kutu, uzak, digerleri, h, w, bg=45):
    """Kutuyu arka plana benzeyen yönlere uzatır (beyaz şeridi arka planla karışmış bayraklar için)."""
    x, y, bw, bh = kutu
    for oran in (0.25, 0.33, 0.5, 0.75, 1.0):
        dy, dx = int(bh * oran), int(bw * oran)
        secenek = {
            "U": ((x, y - dy, bw, dy), (x, y - dy, bw, bh + dy)),
            "D": ((x, y + bh, bw, dy), (x, y, bw, bh + dy)),
            "L": ((x - dx, y, dx, bh), (x - dx, y, bw + dx, bh)),
            "R": ((x + bw, y, dx, bh), (x, y, bw + dx, bh)),
        }
        for serit, yeni in secenek.values():
            sx, sy, sw, sh = serit
            if sw < 4 or sh < 4 or sx < 0 or sy < 0 or sx + sw > w or sy + sh > h:
                continue
            if np.mean(uzak[sy:sy + sh, sx:sx + sw] < bg) < 0.85:
                continue
            if any(kesisim(yeni, d) > 0.2 * d[2] * d[3] for d in digerleri):
                continue
            yield yeni
