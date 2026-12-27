from itertools import combinations
import cv2
import numpy as np
from src.config import (
    HEDEF_BOYUT, YONLER, LAB_OLCEK, LAB_AGIRLIK, ADAY_SAYISI_K, COKLU_ESIK,
)
from src.ozellikler import (
    duzelt, egik_duzelt, yonler, lab_izgara, lab_uzaklik, bolge_imzasi, baskin_renk,
)
from src.bolutleme import (
    bolge_bul, arka_plan_uzakligi, bolgeler_bul, yakin, birlesim, kesisim,
    genisletmeler, ust_uste, daire_mi, daire_kutulari, uzatmalar,
)


def tani_imza(duz, db, ceza=0.01, dik=False):
    """Sadece renk imzasıyla 8 yönü karşılaştırır (dik=True: kutu uzun ve dar)."""
    db_arr = np.array(db["imza"])
    en_iyi = {}
    for y, r in enumerate(yonler(duz)):
        c = ceza if y else 0.0
        if dik and y % 4 in (0, 2):
            c += 0.03
        skor = 1 - np.abs(db_arr - bolge_imzasi(r)).mean(axis=1) - c
        for i, s in enumerate(skor):
            if i not in en_iyi or s > en_iyi[i][0]:
                en_iyi[i] = (float(np.clip(s, 0, 1)), y)
    return sorted([(s, i, y) for i, (s, y) in en_iyi.items()], reverse=True)


def tani(kirp, db, kirp_maske=None, K=ADAY_SAYISI_K, agirlik=LAB_AGIRLIK):
    """Renk imzası ilk K adayı seçer, Lab ızgarası ile yeniden sıralar."""
    egik_duz = egik_duzelt(kirp, kirp_maske)
    if egik_duz is not None:
        dik = False
        duz = egik_duz
    else:
        dik = kirp.shape[0] > 1.8 * kirp.shape[1]
        duz = cv2.resize(duzelt(kirp, kirp_maske), HEDEF_BOYUT)
    sira = tani_imza(duz, db, dik=dik)
    yon = yonler(duz)
    ilk = []
    for s, i, y in sira[:K]:
        lab_skor = float(np.clip(1 - lab_uzaklik(lab_izgara(yon[y]), db["lab"][i]) / LAB_OLCEK, 0, 1))
        ilk.append(((1 - agirlik) * s + agirlik * lab_skor, i, y))
    ilk.sort(reverse=True)
    return ilk + sira[K:]


def teshis(kirp, db, kirp_maske=None, hedefler=("GR", "NO", "US", "PR"), agirlik=LAB_AGIRLIK):
    """Geçici hata ayıklama aracı: imza, Lab uzaklığı ve birleşik skoru ayrı ayrı yazdırır."""
    dik = kirp.shape[0] > 1.8 * kirp.shape[1]
    duz = cv2.resize(duzelt(kirp, kirp_maske), HEDEF_BOYUT)
    sira = tani_imza(duz, db, dik=dik)
    yon = yonler(duz)
    print("--- Teşhis ---")
    for s, i, y in sira:
        if db["kodlar"][i] in hedefler:
            d = lab_uzaklik(lab_izgara(yon[y]), db["lab"][i])
            ls = float(np.clip(1 - d / LAB_OLCEK, 0, 1))
            son = (1 - agirlik) * s + agirlik * ls
            print(f"  {db['kodlar'][i]} ({YONLER[y]:15s}) | imza={s:.3f} | d={d:.1f} | lab={ls:.3f} | birlesik={son:.3f}")


def tani_sahne(sahne, db, tam_bonus=0.0):
    """Tekli bayrak sahnesi: tüm görsel ve iki farklı GrabCut kesimini yarıştırır."""
    h, w = sahne.shape[:2]
    tam = tani(sahne, db)
    adaylar = [(tam[0][0] + tam_bonus, tam, np.full((h, w), 255, np.uint8), (0, 0, w, h))]
    for kenar in (0.20, 0.05):
        maske, (x, y, bw, bh) = bolge_bul(sahne, kenar_oran=kenar)
        if bw * bh < 0.98 * h * w:
            kirp = tani(sahne[y:y + bh, x:x + bw], db, maske[y:y + bh, x:x + bw])
            adaylar.append((kirp[0][0], kirp, maske, (x, y, bw, bh)))
    _, sira, m, kutu = max(adaylar, key=lambda a: a[0])
    # Geçici teşhis
    teshis(
        sahne[kutu[1]:kutu[1] + kutu[3], kutu[0]:kutu[0] + kutu[2]],
        db,
        m[kutu[1]:kutu[1] + kutu[3], kutu[0]:kutu[0] + kutu[2]],
        hedefler=("PT", "BY", "BR"),
    )
    return sira, m, kutu


def coklu_tani(
    sahne, db, esik=COKLU_ESIK, doluluk_esik=0.9, duz_ceza=0.06,
    taban_esik=0.93, kazanc=0.03, birlesim_bonus=0.04, debug=False,
):
    """Birden fazla bayrak bulunan sahnede aday bölgeleri bulup puanlar."""
    h, w = sahne.shape[:2]
    uzak = arka_plan_uzakligi(sahne)
    parcalar = sorted(bolgeler_bul(sahne), key=lambda p: -p[1][2] * p[1][3])[:8]
    if debug:
        print(f"Bulunan parça sayısı: {len(parcalar)}")
    daireler = {id(p) for p in parcalar if daire_mi(p[0], p[1])}
    gruplar = [[p] for p in parcalar]
    gruplar += [
        [parcalar[a], parcalar[b]]
        for a, b in combinations(range(len(parcalar)), 2)
        if yakin(parcalar[a][1], parcalar[b][1])
    ]
    degerli = []

    def ekle(grup, maske, kutu, ayar=0.0, en_az=0.0, etiket=""):
        x, y, bw, bh = kutu
        if not (0.35 <= bw / bh <= 3.5):
            return 0.0
        kirp = sahne[y:y + bh, x:x + bw]
        sira = tani(kirp, db, maske[y:y + bh, x:x + bw])
        skor = sira[0][0] + ayar
        if baskin_renk(kirp) > 0.85:
            skor -= duz_ceza
        if debug:
            print(f"  [{etiket:8s}] kutu={kutu} {db['kodlar'][sira[0][1]]} skor={skor:.3f}")
        if skor >= max(esik, en_az):
            degerli.append((skor, grup, sira, kutu, maske))
        return skor

    def dikdortgen(k):
        m = np.zeros((h, w), np.uint8)
        m[k[1]:k[1] + k[3], k[0]:k[0] + k[2]] = 255
        return m

    tek_skor = {}
    for grup in gruplar:
        if any(id(p) in daireler for p in grup):
            continue
        maske, kutu = birlesim(grup, h, w)
        bonus = birlesim_bonus if len(grup) == 2 and ust_uste(grup[0][1], grup[1][1]) else 0.0
        taban = ekle(grup, maske, kutu, ayar=bonus, etiket="birlesim" if len(grup) > 1 else "parca")
        if len(grup) == 1:
            tek_skor[id(grup[0])] = taban
        if taban < taban_esik:
            ids = {id(p) for p in grup}
            digerleri = [q[1] for q in parcalar if id(q) not in ids]
            for yeni in uzatmalar(kutu, uzak, digerleri, h, w):
                ekle(grup, dikdortgen(yeni), yeni, ayar=-0.02, en_az=taban + kazanc, etiket="uzatma")

    for p in parcalar:
        pm, (x, y, bw, bh) = p
        digerleri = [q[1] for q in parcalar if q is not p]
        if id(p) in daireler:
            for kutu in daire_kutulari((x, y, bw, bh), digerleri, h, w):
                ekle([p], dikdortgen(kutu), kutu, ayar=-0.02, etiket="daire")
            continue
        doluluk = np.count_nonzero(pm[y:y + bh, x:x + bw]) / (bw * bh)
        if doluluk >= doluluk_esik:
            continue
        taban = tek_skor.get(id(p), 0.0)
        if taban >= taban_esik:
            continue
        for kutu in genisletmeler((x, y, bw, bh), digerleri, h, w):
            ekle([p], dikdortgen(kutu), kutu, ayar=-0.02, en_az=taban + kazanc, etiket="buyutme")

    degerli.sort(key=lambda d: -d[0])
    kullanilan, bulunan = set(), []
    for _, grup, sira, kutu, maske in degerli:
        ids = {id(p) for p in grup}
        if ids & kullanilan:
            continue
        if any(kesisim(kutu, b[1]) > 0.3 * min(kutu[2] * kutu[3], b[1][2] * b[1][3]) for b in bulunan):
            continue
        kullanilan |= ids
        bulunan.append((sira, kutu, maske))
    return sorted(bulunan, key=lambda b: b[1][0])


def elle_tani(sahne, kutu, db):
    """Seçilen kutuda düz kutu ve kutu içi GrabCut dener; skoru yüksek olan kazanır."""
    h, w = sahne.shape[:2]
    x, y, bw, bh = kutu
    tam = np.zeros((h, w), np.uint8)
    tam[y:y + bh, x:x + bw] = 255
    adaylar = [(tani(sahne[y:y + bh, x:x + bw], db), tam)]

    cv2.setRNGSeed(0)
    m = np.zeros((h, w), np.uint8)
    try:
        cv2.grabCut(sahne, m, (x, y, bw, bh), np.zeros((1, 65)), np.zeros((1, 65)), 5, cv2.GC_INIT_WITH_RECT)
        on = np.where((m == cv2.GC_FGD) | (m == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
        on = cv2.morphologyEx(on, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
        kont, _ = cv2.findContours(on, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if kont:
            zarf = cv2.convexHull(max(kont, key=cv2.contourArea))
            if cv2.contourArea(zarf) > 0.3 * bw * bh:
                gm = np.zeros((h, w), np.uint8)
                cv2.drawContours(gm, [zarf], -1, 255, cv2.FILLED)
                adaylar.append((tani(sahne[y:y + bh, x:x + bw], db, gm[y:y + bh, x:x + bw]), gm))
    except cv2.error:
        pass

    sira, maske = max(adaylar, key=lambda a: a[0][0][0])
    # Geçici teşhis
    teshis(sahne[y:y + bh, x:x + bw], db, maske[y:y + bh, x:x + bw])
    return sira, (x, y, bw, bh), maske
