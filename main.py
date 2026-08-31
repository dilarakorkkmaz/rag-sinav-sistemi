import os
import google.generativeai as genai
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

load_dotenv()
gemini_anahtari = os.getenv("GOOGLE_API_KEY")
genai.configure(api_key=gemini_anahtari)

print("PDF dosyası okunuyor, lütfen bekleyin...")
pdf_yolu = "notlar/ders_notu.pdf" 
loader = PyPDFLoader(pdf_yolu)
sayfalar = loader.load()
print(f"Harika! PDF başarıyla yüklendi. Toplam {len(sayfalar)} sayfa bulundu.")

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000, 
    chunk_overlap=200 
)
metin_parcalari = text_splitter.split_documents(sayfalar)
print(f"Metin başarıyla parçalandı! Toplam {len(metin_parcalari)} anlamlı parça elde edildi.")

print("Metinler yerel hafızaya (ChromaDB) kaydediliyor, lütfen bekleyin...")
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vektor_veritabani = Chroma.from_documents(
    documents=metin_parcalari, 
    embedding=embeddings, 
    persist_directory="./chroma_db"
)
print("Mükemmel! Tüm notlar başarıyla hafızaya kazındı. Soru sormaya hazırız!")

print("\nGemini'a bağlanılıyor ve sınav sorusu hazırlanıyor...")

kullanici_sorusu = "Bana bu notlardan Sayısal ve Analog sistemlerin farklarını soran çoktan seçmeli, zor bir vize sorusu hazırla ve doğru cevabı detaylıca açıkla."

arama_motoru = vektor_veritabani.as_retriever(search_kwargs={"k": 4})
bulunan_notlar = arama_motoru.invoke(kullanici_sorusu)
birlestirilmis_notlar = "\n\n---\n\n".join([parca.page_content for parca in bulunan_notlar])

final_talimat = (
    "Sen bir bilgisayar mühendisliği profesörüsün. "
    "Aşağıda sana verilen ders notlarını kullanarak öğrencilerini test etmek için zorlayıcı ve akademik bir sınav sorusu hazırla. "
    "Soruyu SADECE aşağıdaki notlara dayanarak hazırla, kendi dış bilgini kullanma.\n\n"
    f"İşte ders notları:\n{birlestirilmis_notlar}\n\n"
    f"İstenen Soru Tipi: {kullanici_sorusu}"
)

model = genai.GenerativeModel('gemini-3.6-flash')
cevap = model.generate_content(final_talimat)

print("\n--- İŞTE SINAV SORUNUZ ---\n")
print(cevap.text)