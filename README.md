# Ülke Bayrağı Tanıma Sistemi (OpenCV)

Yapay zekâ modeli veya eğitim süreci gerektirmeden klasik görüntü işleme yöntemleriyle (GrabCut bölütleme, HSV renk imzası ve şablon eşleştirme) çalışan, çevrimdışı bir ülke bayrağı tanıma uygulaması. 197 ülke bayrağından oluşan referans veritabanıyla düz, dalgalı, döndürülmüş ve çoklu bayrak görsellerini tanır; eşleşen bayrakları arayüzde **dalgalı emoji stiliyle** önizler, tıklayarak seçme ve **panoya gerçek Unicode bayrak emojisi kopyalama** desteği sunar. Karmaşık arka planlı sahnelerde ise **Elle seç** aracıyla 4 köşeli kullanıcı destekli doğrulama sağlar.

# Özellikler

- **Çevrimdışı ve hafif:** Derin öğrenme modeli veya internet bağlantısı gerektirmez; OpenCV, NumPy ve Matplotlib ile çalışır.
- **Tekli ve çoklu tanıma:** Bir fotoğraftaki tek bayrağı ya da birden fazla bayrağı otomatik olarak bulup etiketler.
- **Yön dayanıklılığı:** Düz, 90°/180°/270° döndürülmüş ve aynalı bayrakları eşleştirir.
- **Yakın aday gösterimi:** Renk ve şerit düzeni birbirine çok benzeyen bayraklarda (ör. Romanya/Çad, Monako/Endonezya/Polonya, Nikaragua/Honduras/El Salvador) ilk 3 olası adayı skorlarıyla birlikte listeler.
- **Elle Seç (4 köşeli manuel seçim):** Otomatik maskelemenin bulut, direk, deniz veya uzak perspektif yüzünden zorlandığı sahnelerde bayrağın 4 köşesini sürükleyerek yeniden tanıma yapar.

## Özellikler

- **Çevrimdışı ve hafif:** Derin öğrenme modeli veya internet bağlantısı gerektirmez; OpenCV, NumPy, Matplotlib ve Pillow ile çalışır.
- **Tekli ve çoklu tanıma:** Bir fotoğraftaki tek bayrağı ya da birden fazla bayrağı otomatik olarak bulup etiketler.
- **Dalgalı bayrak önizleme (`dalgalandir_emoji`):** Dışarıdan hazır emoji görseli indirmeden, referans PNG bayraklarını `cv2.remap`, sinüs dalgası ve ışık/gölge efektiyle üç boyutlu dalgalı görünüme dönüştürür.
- **Tıklayarak seçme ve panoya kopyalama:**
  - Hem tekli hem çoklu sonuç ekranında aday bayrakların üzerine tıklayarak doğru bayrağı (**yeşil çerçeveyle**) seçebilirsiniz.
  - **Kopyala** (tekli mod) veya **Tümünü Kopyala** (çoklu mod) düğmesiyle seçili bayrakların Unicode emojilerini (`🇹🇷`, `🇺🇸 🇷🇺` vb.) doğrudan panoya kopyalayıp yapıştırabilirsiniz.
- **Yön dayanıklılığı:** Düz, 90°/180°/270° döndürülmüş ve aynalı bayrakları eşleştirir.
- **Yakın aday gösterimi:** Renk ve şerit düzeni birbirine çok benzeyen bayraklarda (ör. Romanya/Çad, Monako/Endonezya/Polonya, Nikaragua/Honduras/El Salvador) ilk 3 olası adayı skorlarıyla birlikte listeler.
- **Elle Seç (4 köşeli manuel seçim):** Otomatik maskelemenin bulut, direk, deniz veya uzak perspektif yüzünden zorlandığı sahnelerde bayrağın 4 köşesini sürükleyerek yeniden tanıma yapar.

# Proje Mimarisi ve Klasör Yapısı

```text
bayrak_tanima/
├── main.py              # Programı başlatan giriş dosyası
├── src/
│   ├── __init__.py      # src klasörünü Python paketi olarak tanımlar
│   ├── config.py        # Sabitler, eşik değerleri ve çizim renkleri
│   ├── ulkeler.py       # Ülke kodu -> Türkçe ülke adı sözlüğü
│   ├── veritabani.py    # Referans bayrakları ve test görsellerini okuma
│   ├── ozellikler.py    # Eğiklik/dalga düzeltme, HSV imzası ve Lab ızgarası
│   ├── bolutleme.py     # GrabCut maskeleme, arka plan ayırma ve kutu işlemleri 
│   ├── tanima.py        # Tekli, çoklu ve elle bayrak tanıma mantığı
│   └── arayuz.py        # Matplotlib arayüzü, dosya seçici ve terminal çıktısı
├── bayraklar/           # Referans PNG bayrak görselleri
├── ekran/               # Örnek sonuç ekran görüntüleri
├── test_duz/            # Düz bayrak test görselleri
├── test_ters/           # Döndürülmüş / aynalı bayrak testleri
├── test_dalgali/        # Dalgalı bayrak test görselleri
├── test_dalgaliTers/    # Ters ve dalgalı bayrak testleri
├── test_coklu/          # Çoklu bayrak test sahneleri
├── .gitignore
└── README.md
```

## Nasıl Çalışır?

1. **Veritabanı hazırlama (`src/veritabani.py`):** `bayraklar/` klasöründeki 2 harfli PNG dosyaları okunur, şeffaf alanlar beyaz zeminle birleştirilip `100×60` boyutuna getirilir ve ön hesaplanmış renk imzaları belleğe alınır. Test görselleri Pillow ile EXIF yönü düzeltilerek okunur ve genişliği `500 px` yapılır.
2. **Bölütleme (`src/bolutleme.py`):**
   - Tekli modda (`bolge_bul`) GrabCut ve `convexHull` kullanılarak en büyük bayrak bölgesi çıkarılır.
   - Çoklu modda (`bolgeler_bul`) kenarlardan tahmin edilen arka plan uzaklığı (polinom yüzey + `k-means`) ve GrabCut ile aday parçalar bulunur.
   - Eğik bayrakların sivri köşelerini korumak için morfolojik açma çekirdeği `(9, 9)` olarak kullanılır.
3. **Düzleştirme (`src/ozellikler.py`):** Belirgin eğik bayraklar `egik_duzelt` ile dikleştirilir, ardından `duzelt` sütun bazlı dalga düzleştirmesi yapar.
4. **Tanıma ve sıralama (`src/tanima.py`):**
   - Bayrağın tamamı, 3 yatay, 3 dikey ve 4 kadran bölgesinden (**11 bölge × 8 HSV renk sınıfı = 88 değer**) renk imzası çıkarılır.
   - En/boy oranına göre uygun yönler taranır ve doğrusal renk kesişimiyle en iyi `30` aday seçilir.
   - Bu ilk `30` aday, **%50 renk kesişimi + %50 örtüşme skoru** (`cv2.matchTemplate`, `TM_CCORR_NORMED`, `±6 px` kayma toleransı) ile yeniden sıralanır; eşitlik durumunda aynalı yönlere küçük bir pay (`0.015`) uygulanır.
5. **Arayüz, dalgalı önizleme ve emoji kopyalama (`src/arayuz.py`):** Eşleşen ülke kodu `src/ulkeler.py` üzerinden Türkçe ada dönüştürülür, `emoji()` ile Unicode bayrak emojisi üretilir ve sonuçlar hem terminalde hem Matplotlib penceresinde gösterilir.Sağdaki sonuç görselleri dalgalandir_emoji() fonksiyonuyla cv2.remap ve sinüs dalgası kullanılarak şeffaf arka planlı (RGBA) dalgalı bayraklara çevrilir.Kullanıcı, aday bayraklara tıklayarak yeşil çerçeveli seçimi değiştirebilir; Kopyala / Tümünü Kopyala düğmesi ile kopyalayabilir.

## Kurulum

Depoyu klonlayın ve proje klasörüne geçin:

```bash
git clone [https://github.com/8alidindar8/bayrak_tanima.git](https://github.com/8alidindar8/bayrak_tanima.git)
cd bayrak_tanima
```

Gerekli paketleri yükleyin:

```bash
pip install opencv-python numpy matplotlib pillow
```

## Kullanım

VS Code'da `main.py` dosyasını açıp sağ üstteki **Çalıştır (▷)** düğmesine basın veya proje klasöründe (`bayrak_tanima`) terminali açıp şu komutu çalıştırın:

```bash
python main.py
```

- **Görsel seçme:** Açılışta dosya seçme penceresi gelir (`.png`, `.jpg`, `.jpeg`, `.webp`, `.bmp`). Sonuç ekranındaki **Resim seç** düğmesiyle programı kapatmadan başka görselleri test edebilirsiniz. Pencereyi **X** ile kapattığınızda program sonlanır.
- **Bayrak seçme ve emoji kopyalama:** Birden fazla aday gösterildiğinde varsayılan olarak ilk sıradaki bayrak yeşil çerçeveyle seçili gelir. Doğru bayrak başka bir sıradaysa üzerine tıklayarak seçimi değiştirebilirsiniz.Tekli ekranda Kopyala, çoklu ekranda Tümünü Kopyala düğmesine bastığınızda seçili bayrakların gerçek Unicode emojileri panoya kopyalanır.
- **Elle seçim:** Otomatik tespitin yetersiz kaldığı veya perspektif/eğik duran sahnelerde **Elle seç** düğmesine basın. Ekranda beliren dörtgenin 4 sarı köşesini ayrı ayrı bayrağın köşelerine sürükleyin. Birden fazla bayrak varsa her seçimden sonra **Ekle**'ye basın, bitince **Tanı**'ya tıklayın.
- **Sabit görselle açma:** İsterseniz `main.py` içindeki `baslat(db)` satırını aşağıdaki gibi değiştirerek programı doğrudan belirli bir görselle açabilir veya terminalde aday skorlarını görmek için `debug=True` verebilirsiniz:
  ```python
  baslat(db, baslangic="gorsel.png", debug=True)
  ```
- Varsayılan `baslat(db)` kullanımında `debug=False` aktiftir ve terminal sade kalır.

## Önemli Ayarlar (`src/config.py`)

| Parametre | Varsayılan | Açıklama |
| :--- | :---: | :--- |
| `HEDEF_BOYUT` | `(100, 60)` | Karşılaştırma öncesi standart bayrak boyutu |
| `ADAY_SAYISI_K` | `30` | Renk kesişimiyle seçilip örtüşme skoruyla yeniden sıralanan aday sayısı |
| `COKLU_ESIK` | `0.72` | Çoklu sahnede bir kutunun bayrak sayılması için alt skor eşiği |
| `TEKLI_GUVEN_ESIK` | `0.85` | Güvenilir eşleşme kabul edilen minimum skor |
| `ADAY_FARK_ESIK` | `0.05` | Liderle fark bu değerin altındaysa adaylar birlikte gösterilir |

## Örnek Sonuçlar

### Başarılı
![Başarılı örnek](ekran/basarili.png)

### Başarısız
![Başarısız örnek](ekran/basarisiz.png)

### Elle Seç ile Kurtarma Akışı (Başarılı / Başarısız)

Otomatik maskelemenin karmaşık arka plan, bulut veya uzak bayraklar yüzünden zorlandığı durumlarda **Elle Seç** aracı devreye girer:
1. **Otomatik deneme (Başarısız / Eksik):** Sahnedeki bayrak yanlış kutulanır veya eksik kalır (ör. bulutun maskeye yapıştığı tekli dalgalı sahneler ya da deniz/dağ arka planlı çoklu sahneler).

![Otomatik deneme sonucu](ekran/basarisiz.png)

2. **Manuel seçim (`Elle seç`):** Sarı 4 köşe bayrağın gerçek sınırlarına sürüklenir; birden fazla bayrak varsa her biri için **Ekle** düğmesine basılır.

![Manuel 4 köşe seçimi](ekran/ellesec3.png)

3. **Yeniden tanıma (`Tanı`):** Seçilen bölgeler perspektif olarak düzeltilip ayrı ayrı eşleştirilir ve doğru adaylar listelenir.

![Manuel seçim sonrası tanıma sonucu](ekran/ellesec2.png)


## Sonuçlar ve Sınırlamalar

Hazırlanan düz, dalgalı ve ters döndürülmüş bayrak görselleriyle yapılan denemelerde düz bayraklar ilk sırada doğru eşleşmiş; dalgalı sahnelerde ise doğru ülke genel olarak ilk sırada veya yakın adaylar arasında listelenmiştir. Çoklu sahnelerde küçük arka plan parçaları göreli alan filtresiyle elenir.

- Windows terminal font kısıtlaması: emoji() fonksiyonu gerçek Unicode bayrak karakterini (🇹🇷) üretir ve Kopyala düğmesi panoya bu karakteri temiz biçimde aktarır. Ancak Windows'un varsayılan terminal fontları bayrak emojilerini renkli çizmek yerine TR harfleri olarak gösterebilir; WhatsApp Web, Discord veya mobil cihazlara yapıştırıldığında gerçek bayrak emojisi olarak görünür.
- Platform notu: Panoya kopyalama işlevi Windows'ta encoding sorunlarını önlemek için PowerShell Set-Clipboard kullanır.
- Karmaşık arka planlar, yoğun gölge, filigranlar, bayrak direkleri veya arka plana yakın renkler (ör. beyaz bayrak ve bulutlu gökyüzü) `GrabCut` maskesini etkileyebilir. Çoklu sahnede küçük bulut veya leke artıkları göreli alan filtresiyle (`%15`) elenir; yine de doğru bölütlenemeyen sahnelerde 4 köşeli **Elle seç** / **Ekle** / **Tanı** aracı kullanılabilir.
- Renk dağılımı ve şerit dizilimi çok benzer bayraklarda (ör. Çad / Romanya, Monako / Polonya / Endonezya, Rusya / Slovenya / Slovakya, Hollanda / Lüksemburg / Paraguay) `ADAY_FARK_ESIK = 0.05` kuralı gereği yakın adayların birlikte listelenmesi beklenen davranıştır.
- Dalgalı veya arka yüzünden çekilmiş bayraklarda eşleşmenin `aynalı` görünmesi normaldir. `180°` dönme simetrisine sahip bayraklarda (ör. İngiltere, Kuzey Makedonya, Tayland) küçük piksel ve bölme farkları nedeniyle `(180° döndürülmüş)` etiketi çıkabilir.
- Küçük armalı veya ince detaylı bayraklar önce `500 px` genişliğe, ardından `100×60` boyutuna indirilip yumuşatıldığında ayırt edici ayrıntılar zayıflayabilir (ör. El Salvador / Nikaragua / Honduras, Macaristan / İran, Haiti).

## İyileştirme Fikirleri

- **Yüksek çözünürlüklü ikinci aşama karşılaştırma:** İlk elemede birbirine yakın kalan ilk 3–5 aday için `100×60` yerine daha yüksek çözünürlükte, bulanıklaştırma olmadan ve özellikle merkez/arma bölgesine odaklanan bir ikinci skorlama eklemek.
- **Açık ve koyu mavi ayrımı:** HSV renk imzasında `85–135` aralığındaki tüm maviler tek sınıfta toplanıyor; açık mavi ve koyu maviyi ayırmak benzer şeritli bayraklardaki (ör. Hollanda / Lüksemburg) karışmayı azaltabilir.
- **Yapısal özellikler ve bulut/gökyüzü koruması:** Renkleri aynı bayraklarda arma, haç ve yıldız kenar yoğunluğu (`Canny` / `Sobel`) kullanmak; çoklu sahnede `TM_CCORR_NORMED` yanına ortalama çıkaran bir benzerlik ölçüsü (`TM_CCOEFF_NORMED`) ekleyerek büyük bulutlu parçaların yüksek skor almasını engellemek.
- **`180°` yönü için küçük eşitlik bozucu:** Simetrik bayraklarda gereksiz `(180° döndürülmüş)` etiketini azaltmak için `aynalı` yönlere verilen eşitlik bozucu payın çok küçük bir benzerini `180°` yönüne de uygulamak.
- **İleri aşama:** Filigranlı, direkli ve kalabalık sokak sahnelerinde `GrabCut` yerine nesne algılama/segmentasyon tabanlı bir model kullanmak ve gerçek zamanlı kamera desteği eklemek.
- **Çoklu platform pano desteği:** Set-Clipboard yanında macOS (pbcopy) ve Linux (xclip/xsel) için otomatik platform seçimi eklemek.