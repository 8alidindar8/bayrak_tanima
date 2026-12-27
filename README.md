# Bayrak Tanıma

Bir bayrak fotoğrafına bakıp hangi ülkeye ait olduğunu bulan ve eşleşen ülke kodundan bayrak emojisini üreten görüntü işleme projesi. Yapay zekâ modeli veya eğitim süreci kullanmaz; yalnızca OpenCV, NumPy ve Matplotlib ile klasik görüntü işleme yöntemleriyle çalışır.

## Özellikler

- **Klasik görüntü işleme:** GrabCut bölütleme, arka plan uzaklık modeli, perspektif/dalga düzleştirme, HSV renk imzası ve Lab renk ızgarası ile çalışır.
- **8 yönlü tanıma:** Normal, `90°`, `180°`, `270°` döndürülmüş ve bunların aynalı hâlleri otomatik olarak test edilir.
- **Eğik ve dalgalı bayrak desteği:** Belirgin şekilde çapraz duran (`15°` üzeri) bayraklar `minAreaRect` ve perspektif dönüşümü ile düzleştirilir; ardından sütun bazlı dalga düzeltmesi uygulanır.
- **Çoklu bayrak tespiti:** Aynı görselde birden fazla bayrak bulunduğunda parçalar ayrıştırılır, yakın parçalar birleştirilir, beyaz şeridi arka plana karışan kutular uzatılır ve dairesel motifler (ör. Japonya) için çevresel aday kutular üretilir.
- **Akıllı aday gösterimi:** Güven skoru yüksek (`>= 0.90`) ve birinci aday açık ara öndeyse yalnızca tek bayrak gösterilir; skorlar birbirine yakınsa (ör. Rusya, Slovenya, Slovakya) veya güven düşükse en fazla 3 aday listelenir. Sağdaki aday başlıklarında numara yer almaz; sol görseldeki renkli bayrak numaraları korunur.
- **Uygulama içi görsel seçme:** `tkinter` dosya penceresi ve **Resim seç** düğmesi ile programı kapatıp açmadan yeni görseller denenebilir. Referans veritabanı yalnızca açılışta bir kez yüklenir.
- **Elle bölge seçimi:** Otomatik tespitin yetersiz kaldığı sahnelerde **Elle seç**, **Ekle** ve **Tanı** düğmeleriyle fare üzerinden bayrak kutulanıp tanınabilir.
- **Otomatik bayrak emojisi:** Eşleşen 2 harfli ülke kodundan Unicode bayrak emojisi dinamik olarak üretilir (`bayraklar/` klasöründen emoji görseli okunmaz).

## Proje Mimarisi ve Klasör Yapısı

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

1. **Veritabanı hazırlama (`src/veritabani.py`):** `bayraklar/` klasöründeki 2 harfli PNG dosyaları okunur, şeffaf alanlar beyaz zeminle birleştirilip `100×60` boyutuna getirilir ve ön hesaplanmış renk/Lab özellikleri belleğe alınır.
2. **Bölütleme (`src/bolutleme.py`):**
   - Tekli modda (`bolge_bul`) GrabCut ve `convexHull` kullanılarak en büyük bayrak bölgesi çıkarılır.
   - Çoklu modda (`bolgeler_bul`) kenarlardan tahmin edilen arka plan uzaklığı (polinom yüzey + `k-means`) ve GrabCut ile aday parçalar bulunur.
   - Eğik bayrakların sivri köşelerini korumak için morfolojik açma çekirdeği `(9, 9)` olarak kullanılır.
3. **Düzleştirme (`src/ozellikler.py`):** Belirgin eğik bayraklar `egik_duzelt` ile dikleştirilir, ardından `duzelt` sütun bazlı dalga düzleştirmesi yapar.
4. **Tanıma ve sıralama (`src/tanima.py`):**
   - Bayrağın tamamı ile 3 yatay ve 3 dikey şeritten (7 bölge × 8 HSV renk sınıfı) **56 boyutlu renk imzası** çıkarılır.
   - 8 yön taranarak en iyi `12` aday seçilir.
   - Bu ilk `12` aday, gölgeye dayanıklı `12×8` Lab ızgara uzaklığı ile yeniden sıralanır.
5. **Çıktı (`src/arayuz.py`):** Eşleşen ülke kodu `src/ulkeler.py` üzerinden Türkçe ada dönüştürülür, `emoji()` ile Unicode bayrak emojisi üretilir ve sonuçlar hem terminalde hem Matplotlib penceresinde gösterilir.

## Kurulum

Depoyu klonlayın ve proje klasörüne geçin:

```bash
git clone [https://github.com/8alidindar8/bayrak_tanima.git](https://github.com/8alidindar8/bayrak_tanima.git)
cd bayrak_tanima
```

Gerekli paketleri yükleyin:

```bash
pip install opencv-python numpy matplotlib
```

## Kullanım

Ana klasörde (`bayrak_tanima`) terminali açıp programı başlatın:

```bash
python main.py
```

- **Görsel seçme:** Açılışta dosya seçme penceresi gelir. Sonuç ekranındaki **Resim seç** düğmesiyle uygulamayı kapatmadan başka görselleri test edebilirsiniz.
- **Elle seçim:** Otomatik tespitin yetersiz kaldığı sahnelerde **Elle seç** düğmesine basın, fareyle bayrağın etrafına kutu çizin (birden fazla bayrak varsa her kutudan sonra **Ekle**'ye basın) ve **Tanı**'ya tıklayın.
- **Sabit görselle açma:** İsterseniz `main.py` içinde başlangıç görselini doğrudan verebilirsiniz:
  ```python
  baslat(db, baslangic="test_duz/turkiye.png", debug=True)
  ```
- Terminali sade tutmak için `main.py` içinde `debug=False` kullanabilirsiniz.

## Önemli Ayarlar (`src/config.py`)

| Parametre | Varsayılan | Açıklama |
| :--- | :---: | :--- |
| `HEDEF_BOYUT` | `(100, 60)` | Karşılaştırma öncesi standart bayrak boyutu |
| `LAB_OLCEK` | `100.0` | Bu uzaklık değerinde Lab skoru `0` olur |
| `LAB_AGIRLIK` | `0.10` | Lab ızgarasının birleşik skora katkı oranı |
| `ADAY_SAYISI_K` | `12` | Lab ile yeniden sıralanan en iyi renk imzası adayı sayısı |
| `COKLU_ESIK` | `0.86` | Çoklu sahnede bir kutunun bayrak sayılması için alt skor eşiği |
| `TEKLI_GUVEN_ESIK` | `0.90` | Güvenilir eşleşme kabul edilen minimum skor |
| `ADAY_FARK_ESIK` | `0.03` | Liderle fark bu değerin altındaysa adaylar birlikte gösterilir |

## Örnek Sonuçlar

**Başarılı**
![Başarılı örnek](ekran/basarili.png)

**Başarısız**
![Başarısız örnek](ekran/basarisiz.png)

## Sonuçlar ve Sınırlamalar

- Karmaşık arka planlar, yoğun gölge, filigranlar, bayrak direkleri veya arka plana çok yakın bayrak renkleri (ör. beyaz bayrak ve bulutlu gökyüzü, mavi gökyüzü önünde asılı bayraklar) `GrabCut` maskesini etkileyebilir; bu sahnelerde **Elle seç** aracı kullanılabilir.
- Renk dağılımı ve şerit dizilimi çok benzer bayraklarda (ör. Rusya, Slovenya, Slovakya) birden fazla yakın adayın birlikte listelenmesi beklenen davranıştır.
- Dalgalı veya ters taraftan çekilmiş bayraklarda eşleşmenin `aynalı` olarak görünmesi, bayrağın arka yüzünün görülmesinden kaynaklanır.
- Küçük armalı veya ince detaylı bayraklar `100×60` boyutuna indirildiğinde ayırt edici ayrıntılar zayıflayabilir.

## İyileştirme Fikirleri

- Renkleri birbirine çok benzeyen bayraklar için şerit yönü, haç/arma geometrisi veya kenar yoğunluğu gibi yapısal özellikleri skora dahil etmek.
- Filigran, direk ve karmaşık arka planlarda segmentasyonu iyileştirmek.
- İlk elemede yakın kalan adaylar için `100×60` yerine daha yüksek çözünürlükte ikinci bir karşılaştırma yapmak.

