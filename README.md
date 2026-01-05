# Gemini-RAG-Projesi
Google Gemini kullanarak yüklenen PDF dosyalarındaki soruları cevaplayan kişisel asistan projesi.
# 🤖 Kişisel RAG Yapay Zeka Asistanı

Bu proje, yüklediğiniz PDF dosyalarını okuyarak içeriği hakkında sorduğunuz soruları Google Gemini Yapay Zeka modelini kullanarak cevaplar.

## 🚀 Kurulum

1. Bu projeyi indirin.
2. Gerekli kütüphaneleri yükleyin:
   `pip install -r requirements.txt`
3. `.env` dosyası oluşturup içine Google API anahtarınızı yazın:
   `GOOGLE_API_KEY="AIza..."`

## 💻 Kullanım

1. Klasöre PDF dosyalarınızı atın.
2. Hafızayı oluşturmak için çalıştırın:
   `python create_db.py`
3. Soru sormak için çalıştırın:
   `python ask.py`
