from src.veritabani import veritabani_yukle
from src.arayuz import goster, baslat

if __name__ == "__main__":
    db = veritabani_yukle()
    baslat(db ,"test_duz/turkiye.png", debug=True)

    # Test etmek istediğin görselin adını buraya yaz
    # goster("test_dalgali/kolombiya1.jpeg", db)       # dalgalı bayraklar
    # goster("test_duz/urdun.png", db)                 # düz bayraklar
    # goster("test_ters/urdun.png", db)                # ters bayraklar
    # goster("test_dalgaliTers/romanya1.jpeg", db)     # ters dalgalı bayraklar
    # goster("test_coklu/coklu5.jpeg", db, debug=True)   # çoklu bayraklar
    # goster("test_coklu/coklu5.jpeg", db, elle=True)  # elle alan seçimi
