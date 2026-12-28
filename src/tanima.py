from itertools import combinations
import cv2
import numpy as np
import matplotlib.pyplot as plt
from src.config import HEDEF_BOYUT, YONLER, ADAY_SAYISI_K, COKLU_ESIK
from src.ulkeler import ulkeler
from src.ozellikler import (
    duzelt, egik_duzelt, yonler, bolge_imzasi, baskin_renk,
    koseleri_sirala, perspektif_kes,
)
from src.bolutleme import (
    bolge_bul, bolgeler_bul, yakin, birlesim, kesisim,
)


def _hazirla_duz(kirp, kirp_maske=None):
    """Eğikliği veya dalgayı düzleştirip standart boyuta getirir."""
    egik_duz = egik_duzelt(kirp, kirp_maske)
    if egik_duz is not None:
        return egik_duz
    return cv2.resize(duzelt(kirp, kirp_maske), HEDEF_BOYUT)


def _boyutla(img, hedef_sekil):
    """Görüntüyü hedef (yükseklik, genişlik) boyutuna getirir."""
    h, w = hedef_sekil[:2]
    return img if img.shape[:2] == (h, w) else cv2.resize(img, (w, h))


def _izinli_yonler(oran):
    """En/boy oranına göre izin verilen yön gruplarını (0/180 veya 90/270) döndürür."""
    if oran is None:
        return (0, 1, 2, 3)
    if oran >= 1.15:
        return (0, 2)       # Yatay bayrak -> 0° ve 180° (ve aynalıları)
    if oran <= 0.72:
        return (1, 3)       # Gerçek dik bayrak -> 90° ve 270° (ve aynalıları)
    return (0, 1, 2, 3)     # Kareye yakın (Nepal vb.) veya eğik -> tüm 8 yön


def _kutu_orani(kirp, kirp_maske=None):
    """Düz/dalgalı bayrağın ortalama yüksekliğine göre en/boy oranını döndürür; çapraz eğikse None."""
    h, w = kirp.shape[:2]
    if h < 1 or w < 1:
        return None
    if kirp_maske is None:
        return w / h

    yukseklikler = (kirp_maske > 0).sum(axis=0)
    dolu = yukseklikler[yukseklikler > 0]
    if len(dolu) < 0.7 * w:
        return None

    k1, k2 = int(0.08 * w), max(int(0.08 * w) + 1, int(0.20 * w))
    sol_oran = float(yukseklikler[k1:k2].mean()) / h
    sag_oran = float(yukseklikler[w - k2:w - k1].mean()) / h
    if sol_oran < 0.45 or sag_oran < 0.45:
        return None

    h_ort = float(dolu.mean())
    return None if h_ort < 1 else w / h_ort


def _dortgen_orani(pts):
    """Sıralanmış 4 köşenin gerçek ortalama en/boy oranını hesaplar."""
    en = (np.linalg.norm(pts[1] - pts[0]) + np.linalg.norm(pts[2] - pts[3])) / 2.0
    boy = (np.linalg.norm(pts[3] - pts[0]) + np.linalg.norm(pts[2] - pts[1])) / 2.0
    return float(en / max(boy, 1e-6))


def _renk_haritasi(yon_resimleri, db, izinli):
    """İzinli her yön için tüm bayrakların doğrusal renk kesişimini (0..1) hesaplar."""
    db_imza = np.maximum(np.array(db["imza"]), 0.0)
    bolge_sayisi = db_imza.shape[1] // 8
    harita = {}
    for y, r in enumerate(yon_resimleri):
        if y % 4 not in izinli:
            continue
        q_imza = np.maximum(bolge_imzasi(r), 0.0)
        harita[y] = np.clip(np.minimum(db_imza, q_imza).sum(axis=1) / bolge_sayisi, 0.0, 1.0)
    return harita


def ortusme_skoru(foto, referans, kayma=6):
    """Referansı foto üzerinde kaydırarak gölgeye dayanıklı renkli örtüşmeyi (0..1) döndürür."""
    foto = _boyutla(foto, referans.shape)
    if np.linalg.norm(foto) < 1.0 or np.linalg.norm(referans) < 1.0:
        return 0.0, (0, 0)
    foto_b = cv2.GaussianBlur(foto, (3, 3), 0)
    ref_b = cv2.GaussianBlur(referans, (3, 3), 0)
    buyuk = cv2.copyMakeBorder(foto_b, kayma, kayma, kayma, kayma, cv2.BORDER_REPLICATE)
    sonuc = cv2.matchTemplate(buyuk, ref_b, cv2.TM_CCORR_NORMED)
    _, en_yuksek, _, en_iyi_yer = cv2.minMaxLoc(sonuc)
    if not np.isfinite(en_yuksek):
        return 0.0, (0, 0)
    dx, dy = en_iyi_yer[0] - kayma, en_iyi_yer[1] - kayma
    return float(np.clip(en_yuksek, 0.0, 1.0)), (dx, dy)


def _en_iyi_eslesme(yon_resimleri, ref, renk_harita, idx, kayma=6, ayna_payi=0.015):
    """İzinli yönlerde (%50 renk kesişimi + %50 örtüşme) en iyi skoru; eşitlikte düz yönü döndürür."""
    en_iyi = (-1.0, 0, (0, 0), 0.0, 0.0)
    en_iyi_kars = -1.0
    for y in sorted(renk_harita.keys()):
        r_skor = float(renk_harita[y][idx])
        o_skor, kay = ortusme_skoru(yon_resimleri[y], ref, kayma=kayma)
        toplam = 0.5 * r_skor + 0.5 * o_skor
        kars = toplam - (ayna_payi if y >= 4 else 0.0)
        if kars > en_iyi_kars:
            en_iyi_kars = kars
            en_iyi = (toplam, y, kay, r_skor, o_skor)
    return en_iyi


def tani(kirp, db, kirp_maske=None, K=ADAY_SAYISI_K, kayma=6, oran=None):
    """En/boy yön filtresiyle ilk K adayı seçer; %50 renk + %50 örtüşme ile sıralar."""
    if oran is None:
        oran = _kutu_orani(kirp, kirp_maske)
    izinli = _izinli_yonler(oran)
    duz = _hazirla_duz(kirp, kirp_maske)
    yon = yonler(duz)
    renk_harita = _renk_haritasi(yon, db, izinli)

    en_iyi_renk = np.max(np.vstack(list(renk_harita.values())), axis=0)
    adaylar = np.argsort(-en_iyi_renk)[:K]

    sonuclar = []
    for i in adaylar:
        skor, en_iyi_yon, _, _, _ = _en_iyi_eslesme(
            yon, db["resimler"][int(i)], renk_harita, int(i), kayma=kayma
        )
        sonuclar.append((skor, int(i), en_iyi_yon))
    sonuclar.sort(reverse=True)
    return sonuclar


def tahminleri_kiyasla(duz, db, aday_kodlar=None, n=10, havuz=None, kayma=6, oran=None):
    """Aday havuzunu %50 renk + %50 örtüşme ile puanlar ve en iyi n adayı 2x5 çizer."""
    izinli = _izinli_yonler(oran)
    duz = cv2.resize(duz, HEDEF_BOYUT)
    yon = yonler(duz)
    renk_harita = _renk_haritasi(yon, db, izinli)

    if aday_kodlar:
        indeksler = [db["kodlar"].index(k.upper()) for k in aday_kodlar if k.upper() in db["kodlar"]]
    elif havuz is None:
        indeksler = list(range(len(db["kodlar"])))
    else:
        en_iyi_renk = np.max(np.vstack(list(renk_harita.values())), axis=0)
        indeksler = [int(i) for i in np.argsort(-en_iyi_renk)[:havuz]]

    sonuclar = []
    for i in indeksler:
        s, y, kay, r_s, o_s = _en_iyi_eslesme(yon, db["resimler"][i], renk_harita, i, kayma=kayma)
        sonuclar.append((s, i, y, kay, r_s, o_s))
    sonuclar.sort(reverse=True)

    if not sonuclar:
        print("Geçerli tahmin bulunamadı.")
        return []

    gosterilecek = sonuclar[:n]
    print(f"--- Kıyaslama ({len(sonuclar)} aday, ilk {len(gosterilecek)}) ---")
    sutun = min(5, len(gosterilecek))
    satir = int(np.ceil(len(gosterilecek) / sutun))

    fig = plt.figure("Tahmin kıyaslama", figsize=(3.2 * sutun, 2.5 * satir))
    fig.clear()
    fig.set_size_inches(3.2 * sutun, 2.5 * satir)
    eksenler = np.atleast_1d(fig.subplots(satir, sutun)).ravel()

    for idx, (s, i, y, (dx, dy), r_s, o_s) in enumerate(gosterilecek):
        kod = db["kodlar"][i]
        ad = ulkeler.get(kod, kod)
        yon_ad = "" if y == 0 else f" ({YONLER[y]})"
        print(f"  {idx + 1:2d}. {ad}{yon_ad}: %{s * 100:.1f} (renk={r_s * 100:.1f}%, ort={o_s * 100:.1f}%)")

        ref = db["resimler"][i]
        h, w = ref.shape[:2]
        r_boy = _boyutla(yon[y], ref.shape)
        buyuk = cv2.copyMakeBorder(r_boy, kayma, kayma, kayma, kayma, cv2.BORDER_REPLICATE)
        eslesen = buyuk[kayma + dy:kayma + dy + h, kayma + dx:kayma + dx + w]
        bindirilmis = cv2.addWeighted(eslesen, 0.5, ref, 0.5, 0)

        ax = eksenler[idx]
        ax.imshow(cv2.cvtColor(bindirilmis, cv2.COLOR_BGR2RGB))
        ax.set_title(f"{idx + 1}. {ad}\n%{s * 100:.1f}{yon_ad}", fontsize=9)
        ax.axis("off")

    for ax in eksenler[len(gosterilecek):]:
        ax.axis("off")
    fig.suptitle("Üst üste bindirilmiş tahmin kıyaslaması (%50 saydam)")
    fig.subplots_adjust(left=0.02, right=0.98, top=0.84, bottom=0.02, hspace=0.48, wspace=0.12)
    fig.canvas.draw_idle()
    return [(s, i, y) for s, i, y, _, _, _ in sonuclar]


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
        for carpan in (1.67, 1.40):
            yh = int(round(bh * carpan))
            yw = int(round(yh * 1.5))
            nx = max(0, int(round(cx - yw / 2)))
            ny = max(0, int(round(cy - yh / 2)))
            adaylar.append((nx, ny, min(w - nx, yw), min(h - ny, yh)))
    elif oran >= 1.80:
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


def tani_sahne(sahne, db, tam_bonus=0.0, debug=False):
    """Tekli sahnede tüm görseli, GrabCut kesimlerini ve arka plan ayrımını yarıştırır."""
    h, w = sahne.shape[:2]
    tam = tani(sahne, db)
    adaylar = [("tam", tam[0][0] + tam_bonus, tam, np.full((h, w), 255, np.uint8), (0, 0, w, h))]

    for kenar in (0.20, 0.05):
        maske, (x, y, bw, bh) = bolge_bul(sahne, kenar_oran=kenar)
        if bh > 0 and bw * bh < 0.98 * h * w:
            kirp = tani(sahne[y:y + bh, x:x + bw], db, maske[y:y + bh, x:x + bw])
            adaylar.append((f"kenar={kenar:.2f}", kirp[0][0], kirp, maske, (x, y, bw, bh)))

    parcalar = sorted(bolgeler_bul(sahne), key=lambda p: -p[1][2] * p[1][3])
    if parcalar:
        bg_maske, (x, y, bw, bh) = parcalar[0]
        temiz_m = cv2.morphologyEx(bg_maske, cv2.MORPH_OPEN, np.ones((1, 19), np.uint8))
        if cv2.countNonZero(temiz_m) >= 0.70 * cv2.countNonZero(bg_maske):
            bg_maske = temiz_m
            x, y, bw, bh = cv2.boundingRect(bg_maske)
        if bh > 0 and 0.05 * h * w <= bw * bh < 0.98 * h * w:
            kirp = tani(sahne[y:y + bh, x:x + bw], db, bg_maske[y:y + bh, x:x + bw])
            adaylar.append(("arkaplan", kirp[0][0], kirp, bg_maske, (x, y, bw, bh)))

        if (
            len(parcalar) >= 2
            and yakin(parcalar[0][1], parcalar[1][1])
            and parcalar[1][1][2] * parcalar[1][1][3] >= 0.03 * h * w
        ):
            bm, (x, y, bw, bh) = birlesim(parcalar[:2], h, w)
            if bh > 0 and 0.05 * h * w <= bw * bh < 0.98 * h * w:
                kirp = tani(sahne[y:y + bh, x:x + bw], db, bm[y:y + bh, x:x + bw])
                adaylar.append(("arkaplan2", kirp[0][0], kirp, bm, (x, y, bw, bh)))

    if debug:
        for ad, skor, s, _, kutu in adaylar:
            kod = db["kodlar"][s[0][1]]
            yon_yazi = "" if s[0][2] == 0 else f"({YONLER[s[0][2]]})"
            print(f"  [tekli:{ad:10s}] kutu={kutu} {kod}{yon_yazi} skor={skor:.3f}")

    _, _, sira, m, (x, y, bw, bh) = max(adaylar, key=lambda a: a[1])
    if debug:
        print(f"Tekli en iyi: {db['kodlar'][sira[0][1]]} skor={sira[0][0]:.3f}")
    return sira, m, (x, y, bw, bh)


def coklu_tani(sahne, db, esik=COKLU_ESIK, debug=False):
    """Çoklu sahnede parçaları, yakın parça çiftlerini ve beyaz kenarlı adayları puanlar."""
    h, w = sahne.shape[:2]
    parcalar = sorted(bolgeler_bul(sahne), key=lambda p: -p[1][2] * p[1][3])[:8]
    if debug:
        print(f"Bulunan parça sayısı: {len(parcalar)}")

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
        if bh < 1 or not (0.35 <= bw / bh <= 3.5):
            continue

        kirp = sahne[y:y + bh, x:x + bw]
        sira = tani(kirp, db, maske[y:y + bh, x:x + bw])
        if not sira:
            continue
        skor = sira[0][0]
        tek_renk = baskin_renk(kirp) > 0.85

        if debug:
            etiket = "birlesim" if len(grup) > 1 else "parca"
            oran = _kutu_orani(kirp, maske[y:y + bh, x:x + bw])
            oran_yazi = "None" if oran is None else f"{oran:.2f}"
            ilk3 = ", ".join(
                f"{db['kodlar'][i]}{'' if yn == 0 else f'({YONLER[yn]})'}:{s:.2f}"
                for s, i, yn in sira[:3]
            )
            print(f"  [{etiket:8s}] kutu={kutu} oran={oran_yazi} -> {ilk3}")

        if skor >= esik:
            degerli.append((not tek_renk, skor, grup, sira, kutu, maske))

    for p in parcalar:
        _, kutu = p
        x, y, bw, bh = kutu
        if bh < 1:
            continue
        kirp = sahne[y:y + bh, x:x + bw]
        if (baskin_renk(kirp) < 0.75 and bw / bh < 2.0) or not _etrafi_beyaz_mi(sahne, kutu):
            continue
        digerleri = [q[1] for q in parcalar if q is not p]
        for yeni_kutu in beyaz_kenarli_adaylar(sahne, kutu, digerleri):
            nx, ny, nw, nh = yeni_kutu
            if nh < 1 or not (0.35 <= nw / nh <= 3.5):
                continue
            yeni_maske = np.zeros((h, w), np.uint8)
            yeni_maske[ny:ny + nh, nx:nx + nw] = 255
            yeni_kirp = sahne[ny:ny + nh, nx:nx + nw]
            sira = tani(yeni_kirp, db, yeni_maske[ny:ny + nh, nx:nx + nw])
            if not sira:
                continue
            skor = sira[0][0]
            tek_renk = baskin_renk(yeni_kirp) > 0.85
            if debug:
                print(f"  [beyaz   ] kutu={yeni_kutu} {db['kodlar'][sira[0][1]]} skor={skor:.3f}")
            if skor >= esik:
                degerli.append((not tek_renk, skor, [p], sira, yeni_kutu, yeni_maske))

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


def elle_dortgen_tani(sahne, koseler, db, debug=False, kiyasla=False):
    """4 köşesi elle oturtulan dörtgeni düzleştirip tüm bayraklarla tanır."""
    h, w = sahne.shape[:2]
    pts = koseleri_sirala(koseler)
    pts_int = np.round(pts).astype(np.int32)
    maske = np.zeros((h, w), np.uint8)
    cv2.fillPoly(maske, [pts_int], 255)
    x, y, bw, bh = cv2.boundingRect(pts_int)

    oran = _dortgen_orani(pts)
    duz = perspektif_kes(sahne, pts)
    if debug:
        print(f"Elle en/boy={oran:.2f} -> izinli yönler: {_izinli_yonler(oran)}")
    if kiyasla:
        sira = tahminleri_kiyasla(duz, db, n=10, havuz=None, oran=oran)
    else:
        sira = tani(duz, db, K=len(db["kodlar"]), oran=oran)
    return sira, (x, y, bw, bh), maske
