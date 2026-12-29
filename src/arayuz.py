import os
import tkinter as tk
from tkinter import filedialog
import subprocess
import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Button
from src.config import PROJE_KOK, YONLER, RENKLER, TEKLI_GUVEN_ESIK, ADAY_FARK_ESIK
from src.ulkeler import ulkeler
from src.veritabani import sahne_oku
from src.tanima import tani, tani_sahne, coklu_tani, elle_dortgen_tani

BEKLEYEN = {}


def emoji(kod):
    return "".join(chr(0x1F1E6 + ord(c) - 65) for c in kod) if len(kod) == 2 and kod.isalpha() else "🏳️"


def panoya_kopyala(kodlar_veya_kod):
    if isinstance(kodlar_veya_kod, str):
        em = emoji(kodlar_veya_kod)
    else:
        em = " ".join(emoji(k) for k in kodlar_veya_kod)

    subprocess.run(
        ["powershell", "-NoProfile", "-Command", "Set-Clipboard", "-Value", em],
        check=False,
    )


def dalgalandir_emoji(img_bgr, boyut=(140, 100), genlik=8, dalga_sayisi=1.0):
    """Düz bayrak PNG'sini sinüs dalgasıyla emoji gibi dalgalı RGBA (şeffaf) görsele çevirir."""
    w, h = boyut
    img = cv2.resize(img_bgr, (w, h), interpolation=cv2.INTER_AREA)

    # Üstte ve altta dalga için boşluk bırak (kesilmesin)
    pad = genlik + 4
    tuval = np.zeros((h + 2 * pad, w, 3), dtype=np.uint8)
    alfa = np.zeros((h + 2 * pad, w), dtype=np.uint8)
    tuval[pad:pad + h, :] = img
    alfa[pad:pad + h, :] = 255

    th, tw = tuval.shape[:2]
    xx, yy = np.meshgrid(np.arange(tw, dtype=np.float32), np.arange(th, dtype=np.float32))

    # Soldan sağa yumuşak sinüs dalgası
    ofset = genlik * np.sin(2 * np.pi * dalga_sayisi * xx / tw)
    map_x = xx
    map_y = yy - ofset

    dalga_bgr = cv2.remap(tuval, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    dalga_alfa = cv2.remap(alfa, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    # Dalga tepelerine ve çukurlarına hafif ışık/gölge efekti (gerçekçi emoji görünümü)
    egim = np.cos(2 * np.pi * dalga_sayisi * xx / tw)
    isik = 1.0 + 0.14 * egim[:, :, None]
    dalga_bgr = np.clip(dalga_bgr.astype(np.float32) * isik, 0, 255).astype(np.uint8)

    # Matplotlib için RGBA (şeffaf arka planlı) RGB çıktısı
    rgb = cv2.cvtColor(dalga_bgr, cv2.COLOR_BGR2RGB)
    return np.dstack([rgb, dalga_alfa])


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


class DortgenSecici:
    """Matplotlib ekseninde 4 köşesi ayrı ayrı sürüklenebilen dörtgen."""
    def __init__(self, ax, img_w, img_h, esik_px=18):
        self.ax = ax
        self.canvas = ax.figure.canvas
        self.w, self.h = img_w, img_h
        self.esik_px = esik_px
        self.secili = None
        self.degisti = False
        self.koseler = self._baslangic_koseleri()

        kapali = np.vstack([self.koseler, self.koseler[0]])
        (self.cizgi,) = ax.plot(kapali[:, 0], kapali[:, 1], "-", color="lime", lw=2)
        (self.noktalar,) = ax.plot(
            self.koseler[:, 0], self.koseler[:, 1], "o",
            color="yellow", markeredgecolor="black", markersize=9,
        )
        self.cid_bas = self.canvas.mpl_connect("button_press_event", self._basildi)
        self.cid_hareket = self.canvas.mpl_connect("motion_notify_event", self._hareket)
        self.cid_birak = self.canvas.mpl_connect("button_release_event", self._birakildi)
        self.canvas.draw_idle()

    def _baslangic_koseleri(self):
        x0, x1 = self.w * 0.25, self.w * 0.75
        y0, y1 = self.h * 0.25, self.h * 0.75
        return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float32)

    def _guncelle(self):
        kapali = np.vstack([self.koseler, self.koseler[0]])
        self.cizgi.set_data(kapali[:, 0], kapali[:, 1])
        self.noktalar.set_data(self.koseler[:, 0], self.koseler[:, 1])
        self.canvas.draw_idle()

    def sifirla(self):
        self.koseler = self._baslangic_koseleri()
        self.degisti = False
        self.secili = None
        self._guncelle()

    def _basildi(self, event):
        if event.inaxes != self.ax or event.button != 1:
            return
        if getattr(self.canvas.toolbar, "mode", ""):
            return
        ekran_pts = self.ax.transData.transform(self.koseler)
        uzaklik = np.hypot(ekran_pts[:, 0] - event.x, ekran_pts[:, 1] - event.y)
        i = int(np.argmin(uzaklik))
        if uzaklik[i] <= self.esik_px:
            self.secili = i

    def _hareket(self, event):
        if self.secili is None or event.inaxes != self.ax or event.xdata is None:
            return
        x = float(np.clip(event.xdata, 0, self.w - 1))
        y = float(np.clip(event.ydata, 0, self.h - 1))
        self.koseler[self.secili] = [x, y]
        self.degisti = True
        self._guncelle()

    def _birakildi(self, event):
        self.secili = None

    def kaldir(self):
        self.canvas.mpl_disconnect(self.cid_bas)
        self.canvas.mpl_disconnect(self.cid_hareket)
        self.canvas.mpl_disconnect(self.cid_birak)
        self.cizgi.remove()
        self.noktalar.remove()
        self.canvas.draw_idle()


def elle_arac(fig, ax_img, img_w, img_h, elle_aktif=True, sahne=None, im_obj=None, kopyala_kod=None):
    """Pencerenin altına 4 köşeli Elle seç / Ekle / Tanı, Resim seç ve Kopyala düğmelerini koyar."""
    referanslar = []

    def yeni_resim(_):
        BEKLEYEN["aksiyon"] = "resim_sec"
        plt.close(fig)

    if elle_aktif:
        durum = {"liste": [], "secici": None}

        def ac(_):
            if durum["secici"] is not None:
                return
            if im_obj is not None and sahne is not None:
                im_obj.set_data(cv2.cvtColor(sahne, cv2.COLOR_BGR2RGB))
            durum["secici"] = DortgenSecici(ax_img, img_w, img_h)
            print("Sarı 4 köşeyi bayrağın köşelerine sürükle. Başka bayrak varsa 'Ekle'ye bas, bitince 'Tanı'.")

        def kose_ekle(_):
            secici = durum["secici"]
            if secici is None:
                print("Önce 'Elle seç' düğmesine bas.")
                return
            k = secici.koseler.copy()
            durum["liste"].append(k)
            kapali = np.vstack([k, k[0]])
            ax_img.plot(kapali[:, 0], kapali[:, 1], "--", color="orange", lw=1.8)
            mx, my = k.mean(axis=0)
            ax_img.text(
                mx, my, str(len(durum["liste"])),
                color="white", fontsize=10, fontweight="bold", ha="center", va="center",
                bbox=dict(boxstyle="circle,pad=0.2", fc="orange", ec="black", lw=0.8),
            )
            print(f"{len(durum['liste'])} bayrak eklendi.")
            secici.sifirla()

        def bitir(_):
            secici = durum["secici"]
            if secici is not None and (secici.degisti or not durum["liste"]):
                durum["liste"].append(secici.koseler.copy())
            if not durum["liste"]:
                print("Önce 'Elle seç' düğmesine basıp köşeleri bayrağa oturt.")
                return
            BEKLEYEN["aksiyon"] = "elle_tani"
            BEKLEYEN["koseler"] = list(durum["liste"])
            plt.close(fig)

        b1 = Button(fig.add_axes([0.01, 0.01, 0.10, 0.05]), "Elle seç")
        b2 = Button(fig.add_axes([0.12, 0.01, 0.10, 0.05]), "Ekle")
        b3 = Button(fig.add_axes([0.23, 0.01, 0.10, 0.05]), "Tanı")
        b1.on_clicked(ac)
        b2.on_clicked(kose_ekle)
        b3.on_clicked(bitir)
        referanslar.extend([b1, b2, b3])
        x_resim = 0.36
    else:
        x_resim = 0.01

    b_resim = Button(fig.add_axes([x_resim, 0.01, 0.12, 0.05]), "Resim seç")
    b_resim.on_clicked(yeni_resim)
    referanslar.append(b_resim)

    if kopyala_kod:
        yazi = "Kopyala" if isinstance(kopyala_kod, str) else "Tümünü Kopyala"
        b_kopya = Button(fig.add_axes([x_resim + 0.13, 0.01, 0.14, 0.05]), yazi)
        b_kopya.on_clicked(lambda _: panoya_kopyala(kopyala_kod))
        referanslar.append(b_kopya)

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
    im0 = a0.imshow(cv2.cvtColor(cikti, cv2.COLOR_BGR2RGB))
    a0.set_title("Bulunan bayraklar")
    a0.axis("off")

    secilen_kodlar = {}   # {satir_no: secili_ulke_kodu}
    eksen_bilgi = {}      # {ax: (satir_no, ulke_kodu)}
    satir_eksenleri = {}  # {satir_no: [ax1, ax2, ...]}

    for r, adaylar in enumerate(tum_adaylar):
        for c, (s, i, yn) in enumerate(adaylar):
            a = fig.add_subplot(gs[r, 1 + c])
            a.imshow(dalgalandir_emoji(resimler[i]))
            a.set_title(
                ulkeler.get(kodlar[i], kodlar[i]) + ("" if yn == 0 else f"\n{YONLER[yn]}"),
                fontsize=9,
            )
            a.set_xticks([])
            a.set_yticks([])

            kod = kodlar[i]
            eksen_bilgi[a] = (r, kod)
            satir_eksenleri.setdefault(r, []).append(a)

            if c == 0:
                secilen_kodlar[r] = kod
                for spine in a.spines.values():
                    spine.set_edgecolor("lime")
                    spine.set_linewidth(2)
            else:
                for spine in a.spines.values():
                    spine.set_edgecolor("none")
                    spine.set_linewidth(0)

    def bayraga_tikla(event):
        if event.inaxes not in eksen_bilgi:
            return
        satir, kod = eksen_bilgi[event.inaxes]
        secilen_kodlar[satir] = kod
        for ax_s in satir_eksenleri[satir]:
            secili = ax_s == event.inaxes
            for spine in ax_s.spines.values():
                spine.set_edgecolor("lime" if secili else "none")
                spine.set_linewidth(2 if secili else 0)
        fig.canvas.draw_idle()

    fig.canvas.mpl_connect("button_press_event", bayraga_tikla)

    plt.tight_layout()
    fig.subplots_adjust(bottom=0.09)
    h_s, w_s = sahne.shape[:2]
    elle_arac(fig, a0, w_s, h_s, elle_aktif=dugme, sahne=sahne, im_obj=im0)

    b_kopya = Button(fig.add_axes([0.52, 0.01, 0.14, 0.05]), "Tümünü Kopyala")
    b_kopya.on_clicked(lambda _: panoya_kopyala([secilen_kodlar[k] for k in sorted(secilen_kodlar)]))
    fig._kopya = b_kopya

    plt.show()


def goster(dosya_adi, db, debug=False):
    kodlar, resimler = db["kodlar"], db["resimler"]
    sahne = sahne_oku(dosya_adi)

    tam_sira = tani(sahne, db)
    tam_skor = tam_sira[0][0]
    bayraklar = coklu_tani(sahne, db, debug=debug)
    ort_coklu = sum(b[0][0][0] for b in bayraklar) / len(bayraklar) if bayraklar else 0.0

    if debug:
        print(f"Tam resim: {kodlar[tam_sira[0][1]]} skor={tam_skor:.3f} | Çoklu adet={len(bayraklar)} ort={ort_coklu:.3f}")

    if len(bayraklar) >= 2:
        # Tüm resim zaten yüksek skorla tek bir bayrağa uyuyorsa iç parçalarına bölme
        if not (tam_skor >= 0.75 and tam_skor > ort_coklu):
            coklu_goster(sahne, bayraklar, db)
            return sahne

    sira, maske, (x, y, w, h) = tani_sahne(sahne, db, debug=debug, tam_sira=tam_sira)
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
    ax[0].axis("off")

    im1 = ax[1].imshow(cv2.cvtColor(cikti, cv2.COLOR_BGR2RGB))
    ax[1].set_title("Bulunan bölge")
    ax[1].axis("off")

    # Tıklayarak seçim için değişkenler
    secilen = {"kod": kodlar[adaylar[0][1]]}
    eksen_kod = {}
    aday_eksenleri = list(ax[2:])

    for c, (a, (s, i, yn)) in enumerate(zip(aday_eksenleri, adaylar)):
        a.imshow(dalgalandir_emoji(resimler[i]))
        a.set_title(ulkeler.get(kodlar[i], kodlar[i]) + ("" if yn == 0 else f"\n{YONLER[yn]}"))
        a.set_xticks([])
        a.set_yticks([])

        kod = kodlar[i]
        eksen_kod[a] = kod
        for spine in a.spines.values():
            spine.set_edgecolor("lime" if c == 0 else "none")
            spine.set_linewidth(2 if c == 0 else 0)

    def aday_tikla(event):
        if event.inaxes not in eksen_kod:
            return
        secilen["kod"] = eksen_kod[event.inaxes]
        for ax_s in aday_eksenleri:
            secili = ax_s == event.inaxes
            for spine in ax_s.spines.values():
                spine.set_edgecolor("lime" if secili else "none")
                spine.set_linewidth(2 if secili else 0)
        fig.canvas.draw_idle()

    fig.canvas.mpl_connect("button_press_event", aday_tikla)

    plt.tight_layout()
    fig.subplots_adjust(bottom=0.12)
    h_s, w_s = sahne.shape[:2]
    elle_arac(fig, ax[1], w_s, h_s, elle_aktif=True, sahne=sahne, im_obj=im1)

    b_kopya = Button(fig.add_axes([0.49, 0.01, 0.12, 0.05]), "Kopyala")
    b_kopya.on_clicked(lambda _: panoya_kopyala(secilen["kod"]))
    fig._kopya = b_kopya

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
        print(f"\n=== Görsel: {dosya_yolu} ===")
        try:
            sahne = goster(dosya_yolu, db, debug=debug)
        except FileNotFoundError as hata:
            print(f"⚠️ {hata}")
            dosya_yolu = None
            continue

        while True:
            aksiyon = BEKLEYEN.pop("aksiyon", None)
            if aksiyon == "elle_tani":
                koseler_listesi = BEKLEYEN.pop("koseler", [])
                if koseler_listesi:
                    coklu_goster(
                        sahne,
                        [elle_dortgen_tani(sahne, k, db, debug=debug) for k in koseler_listesi],
                        db,
                        dugme=False,
                    )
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
