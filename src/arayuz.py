import os
import tkinter as tk
from tkinter import filedialog
import cv2
import matplotlib.pyplot as plt
from matplotlib.widgets import Button, RectangleSelector
from src.config import PROJE_KOK, YONLER, RENKLER, TEKLI_GUVEN_ESIK, ADAY_FARK_ESIK
from src.ulkeler import ulkeler
from src.veritabani import sahne_oku
from src.tanima import tani_sahne, coklu_tani, elle_tani

BEKLEYEN = {}


def emoji(kod):
    return "".join(chr(0x1F1E6 + ord(c) - 65) for c in kod) if len(kod) == 2 and kod.isalpha() else "🏳️"


def adaylari_sec(sira, fark_esik=ADAY_FARK_ESIK, guven_esik=TEKLI_GUVEN_ESIK):
    """Yüksek güvende açık ara kazananı tek gösterir; yakın yarış veya düşük güvende adayları ekler."""
    if sira[0][0] < guven_esik:
        return sira[:3]
    yakin = [a for a in sira[:3] if sira[0][0] - a[0] < fark_esik]
    return yakin if yakin else sira[:1]


def dosya_sec(baslangic_klasor=PROJE_KOK):
    """Windows dosya seçme penceresini açar ve seçilen görselin tam yolunu döndürür."""
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    yol = filedialog.askopenfilename(
        parent=root,
        title="Test edilecek görseli seç",
        initialdir=baslangic_klasor,
        filetypes=[
            ("Görseller", "*.png *.jpg *.jpeg *.webp *.bmp"),
            ("Tüm dosyalar", "*.*"),
        ],
    )
    root.destroy()
    return yol


def elle_sec(sahne):
    """Kullanıcı fare ile bayrakların etrafına kutu çizer. ENTER: onayla, ESC: bitir."""
    buyuk = cv2.resize(sahne, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    kutular = cv2.selectROIs(
        "Bayragi sec (her secimden sonra ENTER, bitirmek icin ESC)",
        buyuk,
        showCrosshair=False,
    )
    cv2.destroyAllWindows()
    return [tuple(int(v // 2) for v in k) for k in kutular if k[2] > 10 and k[3] > 10]


def elle_arac(fig, ax_img, elle_aktif=True):
    """Pencerenin altına Elle seç / Ekle / Tanı ve Resim seç düğmelerini koyar."""
    referanslar = []

    def yeni_resim(_):
        BEKLEYEN["aksiyon"] = "resim_sec"
        plt.close(fig)

    if elle_aktif:
        durum = {"liste": [], "son": None}

        def kutu_al(ec, er):
            x0, y0, x1, y1 = ec.xdata, ec.ydata, er.xdata, er.ydata
            if None in (x0, y0, x1, y1):
                return
            durum["son"] = (int(min(x0, x1)), int(min(y0, y1)), int(abs(x1 - x0)), int(abs(y1 - y0)))

        rs = RectangleSelector(ax_img, kutu_al, useblit=True, button=[1], interactive=True, minspanx=10, minspany=10)
        rs.set_active(False)

        def ac(_):
            rs.set_active(True)
            print("Sol görüntüde bayrağın etrafına kutu çiz. Birden fazla bayrak varsa her kutudan sonra 'Ekle'ye bas. Bitince 'Tanı'.")

        def kutu_ekle(_):
            k = durum["son"]
            if k and k[2] > 10 and k[3] > 10:
                durum["liste"].append(k)
                durum["son"] = None
                print(f"{len(durum['liste'])} kutu eklendi.")

        def bitir(_):
            kutu_ekle(None)
            if not durum["liste"]:
                print("Önce bir kutu çiz.")
                return
            BEKLEYEN["aksiyon"] = "elle_tani"
            BEKLEYEN["kutular"] = list(durum["liste"])
            plt.close(fig)

        b1 = Button(fig.add_axes([0.01, 0.01, 0.10, 0.05]), "Elle seç")
        b2 = Button(fig.add_axes([0.12, 0.01, 0.10, 0.05]), "Ekle")
        b3 = Button(fig.add_axes([0.23, 0.01, 0.10, 0.05]), "Tanı")
        b1.on_clicked(ac)
        b2.on_clicked(kutu_ekle)
        b3.on_clicked(bitir)
        referanslar.extend([rs, b1, b2, b3])
        x_resim = 0.36
    else:
        x_resim = 0.01

    b_resim = Button(fig.add_axes([x_resim, 0.01, 0.12, 0.05]), "Resim seç")
    b_resim.on_clicked(yeni_resim)
    referanslar.append(b_resim)
    fig._elle = tuple(referanslar)  # referansları tut, yoksa düğmeler çalışmaz


def coklu_goster(sahne, bayraklar, db, dugme=True):
    kodlar, resimler = db["kodlar"], db["resimler"]
    print(f"{len(bayraklar)} bayrak bulundu:")
    cikti = sahne.copy()
    tum_adaylar = []

    for n, (sira, (x, y, w, h), maske) in enumerate(bayraklar, 1):
        adaylar = adaylari_sec(sira)
        tum_adaylar.append(adaylar)
        baslik = f"  {n}. bayrak:" if len(adaylar) == 1 else f"  {n}. bayrak (olası adaylar):"
        print(baslik)
        for s, i, yn in adaylar:
            ek = "" if yn == 0 else f" ({YONLER[yn]})"
            print(f"     {emoji(kodlar[i])} {ulkeler.get(kodlar[i], kodlar[i])}{ek}: %{s*100:.1f}")
        r = RENKLER[(n - 1) % len(RENKLER)]
        kont, _ = cv2.findContours(maske, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(cikti, kont, -1, r, 2)
        cv2.putText(cikti, str(n), (x + 5, y + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.9, r, 2)

    n = len(bayraklar)
    max_sutun = max(len(a) for a in tum_adaylar)
    fig = plt.figure(figsize=(max(9, 4 + 3 * max_sutun), 2.6 * n + 0.6))
    gs = fig.add_gridspec(n, 1 + max_sutun, width_ratios=[2.2] + [1] * max_sutun)
    a0 = fig.add_subplot(gs[:, 0])
    a0.imshow(cv2.cvtColor(cikti, cv2.COLOR_BGR2RGB))
    a0.set_title("Bulunan bayraklar")
    a0.axis("off")

    for r, adaylar in enumerate(tum_adaylar):
        for c, (s, i, yn) in enumerate(adaylar):
            a = fig.add_subplot(gs[r, 1 + c])
            a.imshow(cv2.cvtColor(resimler[i], cv2.COLOR_BGR2RGB))
            a.set_title(
                ulkeler.get(kodlar[i], kodlar[i]) + ("" if yn == 0 else f"\n{YONLER[yn]}"),
                fontsize=9,
                fontweight="bold" if c == 0 else "normal",
            )
            a.axis("off")

    plt.tight_layout()
    fig.subplots_adjust(bottom=0.09)
    elle_arac(fig, a0, elle_aktif=dugme)
    plt.show()


def goster(dosya_adi, db, elle=False, debug=False):
    kodlar, resimler = db["kodlar"], db["resimler"]
    sahne = sahne_oku(dosya_adi)

    if elle:
        kutular = elle_sec(sahne)
        if not kutular:
            print("Hiç bölge seçilmedi.")
            return sahne
        coklu_goster(sahne, [elle_tani(sahne, k, db) for k in kutular], db, dugme=False)
        return sahne

    bayraklar = coklu_tani(sahne, db, debug=debug)
    if len(bayraklar) >= 2:
        coklu_goster(sahne, bayraklar, db)
        return sahne

    sira, maske, (x, y, w, h) = tani_sahne(sahne, db)
    adaylar = adaylari_sec(sira)
    guvenilir = sira[0][0] >= TEKLI_GUVEN_ESIK

    if not guvenilir:
        print("⚠️ Güvenilir eşleşme bulunamadı, en yakın tahminler:")
    else:
        print("Sonuç:" if len(adaylar) == 1 else "⚠️ Emin değilim, olası bayraklar:")
    for s, i, yn in adaylar:
        ek = "" if yn == 0 else f" ({YONLER[yn]})"
        print(f"  {emoji(kodlar[i])} {ulkeler.get(kodlar[i], kodlar[i])}{ek}: %{s*100:.1f}")

    cikti = sahne.copy()
    cv2.rectangle(cikti, (x, y), (x + w - 1, y + h - 1), (0, 255, 0), 2)
    fig, ax = plt.subplots(1, 2 + len(adaylar), figsize=(4 * (2 + len(adaylar)), 3.4))
    ax[0].imshow(maske, cmap="gray", vmin=0, vmax=255)
    ax[0].set_title("Maske")
    ax[1].imshow(cv2.cvtColor(cikti, cv2.COLOR_BGR2RGB))
    ax[1].set_title("Bulunan bölge")
    for a, (s, i, yn) in zip(ax[2:], adaylar):
        a.imshow(cv2.cvtColor(resimler[i], cv2.COLOR_BGR2RGB))
        a.set_title(ulkeler.get(kodlar[i], kodlar[i]) + ("" if yn == 0 else f"\n{YONLER[yn]}"))
    for a in ax:
        a.axis("off")
    plt.tight_layout()
    fig.subplots_adjust(bottom=0.12)
    elle_arac(fig, ax[1], elle_aktif=True)
    plt.show()
    return sahne


def baslat(db, baslangic=None, debug=False):
    """Uygulamayı kapatmadan sırayla görsel seçip tanımayı sağlar."""
    son_klasor = PROJE_KOK
    dosya_yolu = baslangic

    while True:
        if dosya_yolu is None:
            secilen = dosya_sec(son_klasor)
            if not secilen:
                print("Görsel seçilmedi, program kapatılıyor.")
                break
            dosya_yolu = secilen

        son_klasor = (
            os.path.dirname(dosya_yolu)
            if os.path.isabs(dosya_yolu)
            else os.path.dirname(os.path.join(PROJE_KOK, dosya_yolu))
        )

        BEKLEYEN.clear()
        print(f"\n=== Görsel: {os.path.basename(dosya_yolu)} ===")
        try:
            sahne = goster(dosya_yolu, db, debug=debug)
        except FileNotFoundError as hata:
            print(f"⚠️ {hata}")
            dosya_yolu = None
            continue

        while True:
            aksiyon = BEKLEYEN.pop("aksiyon", None)
            if aksiyon == "elle_tani":
                kutular = BEKLEYEN.pop("kutular", [])
                if kutular:
                    coklu_goster(sahne, [elle_tani(sahne, k, db) for k in kutular], db, dugme=False)
                continue
            elif aksiyon == "resim_sec":
                yeni = dosya_sec(son_klasor)
                if yeni:
                    dosya_yolu = yeni
                    break  # yeni görseli aç
                print("Yeni görsel seçilmedi, önceki görsel açık kalıyor.")
                sahne = goster(dosya_yolu, db, debug=debug)
                continue
            else:
                return  # pencere X ile kapatıldı, programdan çık
