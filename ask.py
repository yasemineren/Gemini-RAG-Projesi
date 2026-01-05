import os

# Ayarlar
os.environ['HF_HOME'] = os.path.join(os.getcwd(), 'hf_cache')

from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv

load_dotenv()
FAISS_PATH = "faiss_db"

def main():
    print("🚀 Sistem Hazırlanıyor...")
    
    embedding_function = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    try:
        db = FAISS.load_local(FAISS_PATH, embedding_function, allow_dangerous_deserialization=True)
    except:
        print("❌ HATA: Veritabanı bulunamadı.")
        return

    print("\n💬 Asistan Hazır (Çoklu PDF Modu)")
    
    while True:
        query = input("\nSoru: ")
        if query.lower() == 'q': break

        # 👇 DEĞİŞİKLİK BURADA: k=3 yerine k=10 yaptık.
        # Artık cevap vermeden önce veritabanından 10 farklı parçayı okuyacak.
        results = db.similarity_search_with_score(query, k=10)
        
        # Hangi dosyalardan okuduğunu görmek istersen bu satırı açabilirsin:
        # print(f"📚 Okunan Kaynaklar: {[doc.metadata.get('source', 'Bilinmiyor') for doc, _ in results]}")

        context = "\n\n".join([doc.page_content for doc, _ in results])
        
        prompt_template = ChatPromptTemplate.from_template("""
        Sen birden fazla dökümanı analiz eden bir asistansın.
        Aşağıdaki bağlamı (farklı dosyalardan gelmiş olabilir) kullanarak soruyu cevapla.
        Eğer farklı dosyalarda farklı bilgiler varsa, bunları karşılaştırarak anlat.
        
        Bağlam:
        {context}
        ---
        Soru: {question}
        """)
        
        prompt = prompt_template.format(context=context, question=query)
        
        model = ChatGoogleGenerativeAI(model="gemini-2.5-flash", google_api_key=os.getenv("GOOGLE_API_KEY"))
        
        print("🔎 Birden fazla döküman taranıyor ve düşünülüyor...")
        try:
            response = model.invoke(prompt)
            print(f"\n🤖 Cevap:\n{response.content}")
        except Exception as e:
            print(f"\n❌ Hata: {e}")

if __name__ == "__main__":
    main()
