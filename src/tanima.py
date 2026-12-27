from itertools import combinations
import cv2
import numpy as np
from src.config import (
    HEDEF_BOYUT, LAB_OLCEK, LAB_AGIRLIK, ADAY_SAYISI_K,
    COKLU_ESIK, YON_CEZA, DIK_YATAY_CEZA,
)
from src.ozellikler import (
    duzelt, egik_duzelt, yonler, lab_izgara, lab_kaymali_uzaklik,
    bolge_imzasi, baskin_renk, koseleri_sirala, perspektif_kes,
)
from src.bolutleme import (
    bolge_bul, bolgeler_bul, yakin, birlesim, kesisim, ust_uste,
)


def _hazirla_duz(kirp, kirp_maske=None):
    """Eğikliği veya dalgayı düzleştirip kutunun dik/yatay durumunu döndürür."""
    egik_duz = egik_duzelt(kirp, kirp_maske)
    if egik_duz is not None:
        return egik_duz, False, False
    h_k, w_k = kirp.shape[:2]
    dik = h_k > 1.5 * w_k
    yatay = w_k > 1.25 * h_k
    return cv2.resize(duzelt(kirp, kirp_maske), HEDEF_BOYUT), dik, yatay


def tani_imza(duz, db, ceza=YON_CEZA):
    """Bhattacharyya katsayısıyla 8 yönü (döndürme + ayna) karşılaştırır."""
    db_sqrt = np.sqrt(np.maximum(np.array(db["imza"]), 0.0))
    bolge_sayisi = db_sqrt.shape[1] // 8
    en_iyi = {}
    for y, r in enumerate(yonler(duz)):
        c = ceza if y else 0.0
        q_sqrt = np.sqrt(np.maximum(bolge_imzasi(r), 0.0))
        skor = (db_sqrt * q_sqrt).sum(axis=1) / bolge_sayisi - c
        for i, s in enumerate(skor):
            if i not in en_iyi or s > en_iyi[i][0]:
                en_iyi[i] = (float(np.clip(s, 0, 1)), y)
    return sorted([(s, i, y) for i, (s, y) in en_iyi.items()], reverse=True)


def tani_imza(duz, db, ceza=YON_CEZA):
    """Bhattacharyya katsayısıyla 8 yönü (döndürme + ayna) karşılaştırır."""
    db_sqrt = np.sqrt(np.maximum(np.array(db["imza"]), 0.0))
    bolge_sayisi = db_sqrt.shape[1] // 8
    en_iyi = {}
    for y, r in enumerate(yonler(duz)):
        c = ceza if y else 0.0
        q_sqrt = np.sqrt(np.maximum(bolge_imzasi(r), 0.0))
        skor = (db_sqrt * q_sqrt).sum(axis=1) / bolge_sayisi - c
        for i, s in enumerate(skor):
            if i not in en_iyi or s > en_iyi[i][0]:
                en_iyi[i] = (float(np.clip(s, 0, 1)), y)
    return sorted([(s, i, y) for i, (s, y) in en_iyi.items()], reverse=True)



def tani(kirp, db, kirp_maske=None, K=ADAY_SAYISI_K, agirlik=LAB_AGIRLIK):
    """Bhattacharyya ile ilk K adayı seçer, kayma toleranslı Lab ile yeniden sıralar."""
    duz, dik, yatay = _hazirla_duz(kirp, kirp_maske)
    sira = tani_imza(duz, db)
    yon = yonler(duz)
    ilk = []
    for s, i, y in sira[:K]:
        d = lab_kaymali_uzaklik(lab_izgara(yon[y]), db["lab"][i])
        lab_skor = float(np.clip(1 - d / LAB_OLCEK, 0, 1))
        sekil_ceza = 0.0
        if dik and y % 4 in (0, 2):
            sekil_ceza = DIK_YATAY_CEZA
        elif yatay and y % 4 in (1, 3):
            sekil_ceza = DIK_YATAY_CEZA
        skor = max(0.0, (1 - agirlik) * s + agirlik * lab_skor - sekil_ceza)
        ilk.append((skor, i, y))
    ilk.sort(reverse=True)
    return ilk + sira[K:]


def tani_sahne(sahne, db, tam_bonus=0.0, debug=False):
    """Tekli sahnede tüm görseli ve iki farklı GrabCut kesimini yarıştırır."""
    h, w = sahne.shape[:2]
    tam = tani(sahne, db)
    adaylar = [(tam[0][0] + tam_bonus, tam, np.full((h, w), 255, np.uint8), (0, 0, w, h))]
    for kenar in (0.20, 0.05):
        maske, (x, y, bw, bh) = bolge_bul(sahne, kenar_oran=kenar)
        if bw * bh < 0.98 * h * w:
            kirp = tani(sahne[y:y + bh, x:x + bw], db, maske[y:y + bh, x:x + bw])
            adaylar.append((kirp[0][0], kirp, maske, (x, y, bw, bh)))
    _, sira, m, (x, y, bw, bh) = max(adaylar, key=lambda a: a[0])
    if debug:
        print(f"Tekli en iyi: {db['kodlar'][sira[0][1]]} skor={sira[0][0]:.3f}")
    return sira, m, (x, y, bw, bh)

def _etrafi_beyaz_mi(sahne, kutu, kalinlik=8, esik=0.70):
    """Kutunun hemen dışındaki ince çerçevenin ağırlıklı beyaz olup olmadığına bakar."""
    h, w = sahne.shape[:2]
    x, y, bw, bh = kutu
    x0, y0 = max(0, x - kalinlik), max(0, y - kalinlik)
    x1, y1 = min(w, x + bw + kalinlik), min(h, y + bh + kalinlik)

    hsv = cv2.cvtColor(sahne[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    beyaz = (hsv[:, :, 1] < 50) & (hsv[:, :, 2] > 200)

    maske = np.ones(beyaz.shape, dtype=bool)
    maske[y - y0:y + bh - y0, x - x0:x + bw - x0] = False
    cerceve = beyaz[maske]
    return cerceve.size > 0 and float(cerceve.mean()) >= esik


def beyaz_kenarli_adaylar(sahne, kutu, digerleri):
    """Beyaz zemine karışmış kenarlar için (Japonya, Polonya/Rusya vb.) az sayıda aday kutu üretir."""
    h, w = sahne.shape[:2]
    x, y, bw, bh = kutu
    cx, cy = x + bw / 2, y + bh / 2
    oran = bw / bh
    adaylar = []

    if 0.70 <= oran <= 1.40:
        # Japonya gibi ortada motifli bayraklar: merkeze göre 3:2 oranında büyüt
        for carpan in (1.67, 1.40):
            yh = int(round(bh * carpan))
            yw = int(round(yh * 1.5))
            nx = max(0, int(round(cx - yw / 2)))
            ny = max(0, int(round(cy - yh / 2)))
            adaylar.append((nx, ny, min(w - nx, yw), min(h - ny, yh)))
    elif oran >= 1.80:
        # Yatay beyaz şeridi kayıp bayraklar: yukarı ve aşağı doğru genişlet
        for carpan in (1.5, 2.0):
            ek = int(round((carpan - 1) * bh))
            ust_y = max(0, y - ek)
            alt_y2 = min(h, y + bh + ek)
            adaylar.append((x, ust_y, bw, (y + bh) - ust_y))
            adaylar.append((x, y, bw, alt_y2 - y))

    temiz = []
    for k in adaylar:
        if k[2] < 20 or k[3] < 20 or k == kutu or k in temiz:
            continue
        if any(kesisim(k, d) > 0.15 * d[2] * d[3] for d in digerleri):
            continue
        temiz.append(k)
    return temiz


def coklu_tani(
    sahne, db, esik=COKLU_ESIK, duz_ceza=0.06, birlesim_bonus=0.04, debug=False,
):
    """Çoklu sahnede bulunan parçaları ve yakın parça çiftlerini puanlayıp seçer."""
    h, w = sahne.shape[:2]
    parcalar = sorted(bolgeler_bul(sahne), key=lambda p: -p[1][2] * p[1][3])[:8]
    if debug:
        print(f"Bulunan parça sayısı: {len(parcalar)}")

    # Tekil parçalar ve birbirine yakın parça çiftleri
    gruplar = [[p] for p in parcalar]
    gruplar += [
        [parcalar[a], parcalar[b]]
        for a, b in combinations(range(len(parcalar)), 2)
        if yakin(parcalar[a][1], parcalar[b][1])
    ]

    degerli = []
    for grup in gruplar:
        maske, kutu = birlesim(grup, h, w)
        x, y, bw, bh = kutu
        if not (0.35 <= bw / bh <= 3.5):
            continue

        kirp = sahne[y:y + bh, x:x + bw]
        sira = tani(kirp, db, maske[y:y + bh, x:x + bw])
        skor = sira[0][0]
        if len(grup) == 2 and ust_uste(grup[0][1], grup[1][1]):
            skor += birlesim_bonus
        tek_renk = baskin_renk(kirp) > 0.85
        if tek_renk:
            skor -= duz_ceza

        if debug:
            etiket = "birlesim" if len(grup) > 1 else "parca"
            print(f"  [{etiket:8s}] kutu={kutu} {db['kodlar'][sira[0][1]]} skor={skor:.3f}")

        if skor >= esik:
            degerli.append((not tek_renk, skor, grup, sira, kutu, maske))

    for p in parcalar:
        _, kutu = p
        x, y, bw, bh = kutu
        kirp = sahne[y:y + bh, x:x + bw]
        if (baskin_renk(kirp) < 0.75 and bw / bh < 2.0) or not _etrafi_beyaz_mi(sahne, kutu):
            continue
        digerleri = [q[1] for q in parcalar if q is not p]
        for yeni_kutu in beyaz_kenarli_adaylar(sahne, kutu, digerleri):
            nx, ny, nw, nh = yeni_kutu
            if not (0.35 <= nw / nh <= 3.5):
                continue
            yeni_maske = np.zeros((h, w), np.uint8)
            yeni_maske[ny:ny + nh, nx:nx + nw] = 255
            yeni_kirp = sahne[ny:ny + nh, nx:nx + nw]
            sira = tani(yeni_kirp, db, yeni_maske[ny:ny + nh, nx:nx + nw])
            skor = sira[0][0]
            tek_renk = baskin_renk(yeni_kirp) > 0.85
            if debug:
                print(f"  [beyaz   ] kutu={yeni_kutu} {db['kodlar'][sira[0][1]]} skor={skor:.3f}")
            if skor >= esik:
                degerli.append((not tek_renk, skor, [p], sira, yeni_kutu, yeni_maske))

    # Çok renkli bayrakları (birleşmiş şeritler, beyaz büyütmeler) tek renkli parçalardan önce seç
    degerli.sort(key=lambda d: (d[0], d[1]), reverse=True)
    kullanilan, bulunan = set(), []
    for _, _, grup, sira, kutu, maske in degerli:
        ids = {id(p) for p in grup}
        if ids & kullanilan:
            continue
        if any(kesisim(kutu, b[1]) > 0.3 * min(kutu[2] * kutu[3], b[1][2] * b[1][3]) for b in bulunan):
            continue
        kullanilan |= ids
        bulunan.append((sira, kutu, maske))

    return sorted(bulunan, key=lambda b: b[1][0])


def elle_dortgen_tani(sahne, koseler, db, debug=False):
    """4 köşesi elle oturtulan dörtgeni perspektifle düzleştirip doğrudan tanır."""
    h, w = sahne.shape[:2]
    pts = koseleri_sirala(koseler)
    pts_int = np.round(pts).astype(np.int32)
    maske = np.zeros((h, w), np.uint8)
    cv2.fillPoly(maske, [pts_int], 255)
    x, y, bw, bh = cv2.boundingRect(pts_int)

    duz = perspektif_kes(sahne, pts)
    sira = tani(duz, db)
    if debug:
        print(f"Elle (4 köşe): {db['kodlar'][sira[0][1]]} skor={sira[0][0]:.3f}")
    return sira, (x, y, bw, bh), maske