# Bayrak Tanıma

Bir bayrak fotoğrafına bakıp hangi ülkeye ait olduğunu bulan ve eşleşen ülke kodundan bayrak emojisini üreten görüntü işleme projesi. Yapay zekâ modeli kullanmaz; yalnızca OpenCV, NumPy ve Matplotlib ile klasik görüntü işleme yöntemleri kullanır.

## Ne Yapar?

Programa bir bayrak fotoğrafı verirsin. Program:

1. Fotoğraftaki bayrağı bulur (gökyüzü, direk gibi arka planı ayırmaya çalışır),
2. Bayrağın renk dağılımını çıkarır,
3. `bayraklar/` klasöründeki referans bayraklarla karşılaştırır,
4. En çok benzeyen ülkeyi, benzerlik yüzdesini ve koddan üretilen bayrak emojisini konsola yazar; görsel çıktıyı da ekranda gösterir.

Düz bayrak görsellerinde, dalgalı bayraklarda ve arka planlı fotoğraflarda çalışmayı hedefler. En yakın adayların skorları birbirine çok yakınsa tek cevap vermez, "emin değilim" uyarısıyla olası bayrakları listeler.

## Proje Yapısı

- `main.py`: Veritabanını hazırlayan, sahneyi işleyen, eşleştirme yapan ve sonucu çizen ana betik.
- `ulkeler.py`: İki harfli ülke kodlarını ülke adlarıyla eşleştiren yardımcı modül.
- `bayraklar/`: Referans olarak kullanılan 2 harfli PNG bayrak görselleri.
- `*.png`, `*.jpeg`: Deneme ve test amaçlı örnek bayrak fotoğrafları (ör. `turkiye.png`, `rusya1.jpeg`).

## Nasıl Çalışır?

1. **Bayrak koleksiyonunu yükler.** `bayraklar/` klasöründeki iki harfli PNG dosyaları (`TR.png`, `DE.png` vb.) okunur, şeffaf kenarlar kırpılır ve `100x60` boyutuna getirilir.
2. **Fotoğraftaki bayrağı bulur.** Kenarlar arka plan, orta bölge muhtemel ön plan olarak işaretlenir; `GrabCut` ile bayrak ayrılır. Morfolojik açma/kapama işlemlerinden sonra dış zarf (`convexHull`) çıkarılır.
3. **Dalgayı düzleştirir.** Bayrağın dikey sütunları üst ve alt sınırlar arasında hizalanarak `100x60` boyutuna ölçeklenir.
4. **Renk imzası çıkarır.** Görüntü BGR'den HSV uzayına çevrilir ve 8 renk sınıfına ayrılır. Tam görüntü, 3 yatay bant ve 3 dikey bant olmak üzere 7 bölge için hesaplanan özellikler birleştirilerek **56 elemanlı** bir imza oluşturulur.
5. **Karşılaştırır.** Test görselinin imzası referans koleksiyonla kıyaslanır. Tam görüntü ve farklı kenar oranlarıyla çalışan `GrabCut` adayları arasından en yüksek skora sahip sonuç seçilir.
6. **Emoji ve görsel üretir.** Eşleşen iki harfli ülke kodundan (ör. `TR` -> `🇹🇷`) Unicode bölgesel gösterge harfleri üretilir. Ekranda **Maske**, yeşil kutulu **Bulunan bölge** ve eşleşen referans bayrak yan yana gösterilir.

Kullanılan teknikler: renk uzayı dönüşümü (BGR→HSV), segmentasyon (`GrabCut`), morfolojik işlemler, kontur ve `convexHull`, bölgesel renk imzası ile karşılaştırma.

## Kurulum

```bash
git clone [https://github.com/8alidindar8/bayrak_tanima.git](https://github.com/8alidindar8/bayrak_tanima.git)
cd bayrak_tanima
pip install opencv-python numpy matplotlib
```

## Kullanım

`main.py` dosyasının en altındaki `goster(...)` satırına test etmek istediğin görselin yolunu yaz:

```python
goster("turkiye.png")
```

Ardından çalıştır:

```bash
python main.py
```

Açılan pencerede **maske**, **bulunan bölge** ve **eşleşen bayrak veya bayraklar** görünür. Konsola sonuç ve benzerlik yüzdesi yazılır.

## Örnek Sonuçlar

> Not: `ekran/basarili.png` ve `ekran/basarisiz.png` dosyalarını repoya eklediğinde aşağıdaki satırları aktif edebilirsin.

**Başarılı**
![Başarılı örnek](ekran/basarili.png)
**Başarısız**
![Başarısız örnek](ekran/basarisiz.png)


## Sonuçlar ve Sınırlar

Bu proje temel düzeyde bir çalışmadır; her fotoğrafta doğru sonuç vermez.

- Test görsellerinin çoğunda doğru ülkeyi bulur; ancak arka plan ayrımı hatalı olduğunda yanlış sonuç üretebilir.
- **Bilinen sorun:** Mavi gökyüzü önünde direğe asılı bayraklarda (ör. Arnavutluk) `GrabCut` arka planı ayıramazsa tüm kare işlenir ve gökyüzünün mavisi eşleşmeyi bozabilir.
- **Yön ve döndürme:** Ters (180°) veya dik/yan dönmüş (90°/270°) bayraklar için otomatik yön düzeltme yoktur; bu durumlarda sonuç güvenilir değildir.
- **Çoklu bayrak:** Aynı karede birden fazla bayrak varsa ayrı ayrı tespit edilmez; tek bir bölge/imza üzerinden kararsız veya yanlış sonuç üretebilir.
- Yöntem şekilden çok renk dağılımına ve bölgesel yerleşime odaklanır; bu nedenle bayrak ile arka plan rengi çok yakınsa (ör. beyaz bayrak, bulutlu gökyüzü) segmentasyon zorlaşır.
- Parlaklığı ve netliği bozulmuş düz bayraklarla yapılan 251 bayraklık testte 244 bayrak ilk adayda doğru bulunmuştur. Kalan çiftlerde renk dağılımı çok yakın olduğu için aday listesi öne çıkar (`ID/MC`, `LU/NL`, `PY/NL`, `RO/TD`, `SV/NI`, `UN/SO`, `VN/KG`).

## İyileştirme Fikirleri

- Kontur ve en-boy oranı gibi şekil özelliklerini skora dahil etmek.
- Farklı açılarda (90°/180°/270°) döndürme kontrolü veya çoklu nesne/bölge tespiti eklemek.
- Otomatik segmentasyon başarısız olduğunda kullanıcıdan bölge seçimi almak.
- `ekran/` klasörüne örnek başarı/hata ekran görüntüleri eklemek.
