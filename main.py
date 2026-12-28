from src.veritabani import veritabani_yukle
from src.arayuz import goster, baslat

if __name__ == "__main__":
    db = veritabani_yukle()
    baslat(db)

    #baslat(db ,"test_duz/turkiye.png", debug=True) # bir görsel ile açılmasını istiyorsak
