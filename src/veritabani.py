import os
import cv2
import numpy as np
from src.config import PROJE_KOK, BAYRAK_KLASORU, HEDEF_BOYUT
from src.ozellikler import bolge_imzasi, lab_izgara
from PIL import Image, ImageOps, UnidentifiedImageError
from src.ulkeler import ulkeler



def hazirla(yol):
    """Referans bayrak PNG dosyasını okuyup beyaz zemin üzerinde standart boyuta getirir."""
    veri = np.fromfile(yol, np.uint8)
    img = cv2.imdecode(veri, cv2.IMREAD_UNCHANGED) if veri.size else None
    if img is None:
        return None
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 2:
        img = cv2.cvtColor(img[:, :, 0], cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        y, x = np.where(img[:, :, 3] > 0)
        if len(y):
            img = img[y.min():y.max() + 1, x.min():x.max() + 1]
        a = img[:, :, 3:4].astype(np.float32) / 255.0
        img = (img[:, :, :3].astype(np.float32) * a + 255.0 * (1.0 - a)).astype(np.uint8)
    return cv2.resize(img[:, :, :3], HEDEF_BOYUT)


def veritabani_yukle(klasor=BAYRAK_KLASORU):
    """Tüm referans bayrakları ve ön-hesaplanmış imzalarını sözlük olarak döndürür."""
    kodlar, resimler = [], []
    for dosya in sorted(os.listdir(klasor)):
        kod = dosya[:-4].upper()
        if dosya.lower().endswith(".png") and len(kod) == 2 and kod.isalpha() and kod in ulkeler:
            r = hazirla(os.path.join(klasor, dosya))
            if r is not None:
                kodlar.append(kod)
                resimler.append(r)
    return {
        "kodlar": kodlar,
        "resimler": resimler,
        "imza": [bolge_imzasi(img) for img in resimler],
        "lab": [lab_izgara(img) for img in resimler],
    }


def sahne_oku(dosya_adi):
    """Test fotoğrafını EXIF yön/ayna bilgisiyle okur ve genişliğini 500 px yapar."""
    yol = dosya_adi if os.path.isabs(dosya_adi) else os.path.join(PROJE_KOK, dosya_adi)
    try:
        with Image.open(yol) as ham:
            img = ImageOps.exif_transpose(ham)
            if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
                img = img.convert("RGBA")
                zemin = Image.new("RGBA", img.size, (255, 255, 255, 255))
                img = Image.alpha_composite(zemin, img)
            img = img.convert("RGB")
            sahne = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    except (OSError, UnidentifiedImageError) as hata:
        raise FileNotFoundError(f"Görsel okunamadı: {yol}") from hata
    return cv2.resize(sahne, (500, max(1, int(sahne.shape[0] * 500 / sahne.shape[1]))))
