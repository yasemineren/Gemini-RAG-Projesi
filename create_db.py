
import os
# ✅ İzin ayarları (Bu hep kalmalı)
os.environ['HF_HOME'] = os.path.join(os.getcwd(), 'hf_cache')

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from dotenv import load_dotenv

load_dotenv()

def main():
    faiss_path = "faiss_db"
    
    # 1. ADIM: Klasördeki tüm PDF dosyalarını bul
    files = [f for f in os.listdir() if f.endswith('.pdf')]
    
    if not files:
        print("❌ HATA: Bu klasörde hiç PDF dosyası yok!")
        return

    print(f"📂 Bulunan PDF'ler: {files}")
    
    all_docs = [] # Tüm sayfaları buraya toplayacağız

    # 2. ADIM: Hepsini tek tek oku ve birleştir
    for pdf_file in files:
        print(f"🔄 Okunuyor: {pdf_file}...")
        loader = PyPDFLoader(pdf_file)
        docs = loader.load()
        all_docs.extend(docs) # Listeye ekle

    if not all_docs:
        print("❌ HATA: PDF'lerin içi boş veya okunamadı.")
        return

    print(f"📄 Toplam {len(all_docs)} sayfa veri toplandı.")

    # 3. ADIM: Parçala ve Kaydet
    print("✂️ Metin parçalanıyor...")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
    chunks = text_splitter.split_documents(all_docs)
    
    print("🧠 Yapay Zeka Veritabanı (FAISS) güncelleniyor...")
    embedding_function = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    db = FAISS.from_documents(chunks, embedding_function)
    db.save_local(faiss_path)
    
    print(f"🎉 BAŞARILI! Tüm PDF'ler hafızaya alındı.")

if __name__ == "__main__":
    main()
