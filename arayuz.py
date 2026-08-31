import os
import tempfile
import streamlit as st
import google.generativeai as genai
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

st.set_page_config(page_title="RAG Sınav Sistemi", page_icon="🎓", layout="centered")
st.title("🎓 RAG Tabanlı Sınav Sorusu Üretici")
st.markdown("Ders notlarınızı PDF olarak yükleyin, yapay zeka sizin için notlara sadık kalarak sorular hazırlasın!")

load_dotenv()
gemini_anahtari = os.getenv("GOOGLE_API_KEY")
if gemini_anahtari:
    genai.configure(api_key=gemini_anahtari)
else:
    st.error("Lütfen .env dosyanızda GOOGLE_API_KEY ayarlandığından emin olun.")

yuklenen_dosya = st.file_uploader("Lütfen ders notunuzu (PDF) buraya yükleyin", type="pdf")

if yuklenen_dosya is not None:
    with st.spinner("PDF okunuyor... Lütfen bekleyin."):
         
        
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
            temp_file.write(yuklenen_dosya.read())
            temp_pdf_yolu = temp_file.name

        
        loader = PyPDFLoader(temp_pdf_yolu)
        sayfalar = loader.load()
        
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        metin_parcalari = text_splitter.split_documents(sayfalar)

        embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        vektor_veritabani = Chroma.from_documents(
            documents=metin_parcalari, 
            embedding=embeddings, 
            persist_directory="./chroma_db"
        )
        
        st.success(f"✅ Belge başarıyla okundu! (Toplam {len(metin_parcalari)} anlamlı parça)")

    
    st.markdown("### 📝 Soru Üretme Alanı")
    kullanici_sorusu = st.text_area(
        "Nasıl bir soru üretilmesini istersiniz?", 
        placeholder="Örnek: Bana bu notlardan çoktan seçmeli zor bir soru hazırla..."
    )

    if st.button("✨ Sınav Sorusunu Üret", type="primary"):
        if kullanici_sorusu:
            with st.spinner("Soru hazırlanıyor..."):
                
                
                arama_motoru = vektor_veritabani.as_retriever(search_kwargs={"k": 4})
                bulunan_notlar = arama_motoru.invoke(kullanici_sorusu)
                birlestirilmis_notlar = "\n\n---\n\n".join([parca.page_content for parca in bulunan_notlar])

            
                final_talimat = (
                    "Görevin, aşağıda verilen ders notu içeriklerindeki TEORİK BİLGİLERİ VE KAVRAMLARI kullanarak akademik sınav soruları hazırlamaktır.\n\n"
                    "ÇOK ÖNEMLİ KURALLAR (BUNLARA KESİNLİKLE UYACAKSIN):\n"
                    "1. ASLA 'Bu metnin neresinde yazıyor?', 'Sayfa 3'te ne var?', 'Yazar neyden bahsetmiş?' gibi dokümanın fiziksel yapısıyla ilgili saçma sorular sorma.\n"
                    "2. Öğrencinin konuyu kavrayıp kavramadığını ve analitik düşünme yeteneğini ölçecek, DOĞRUDAN BİLGİYE DAYALI gerçek sınav soruları üret.\n"
                    "3. Soruların dili tamamen akademik ve profesyonel olmalıdır.\n"
                    "4. Cevapları oluştururken SADECE aşağıdaki notlarda bulunan bilgileri kullan, kendi dış bilgini kesinlikle ekleme.\n\n"
                    f"İşte ders notlarının içeriği:\n{birlestirilmis_notlar}\n\n"
                    f"Öğrencinin Özel İsteği (Soru Sayısı ve Tipi): {kullanici_sorusu}"
                )
                
                aktif_model_adi = "gemini-3.6-flash" 
                

                model = genai.GenerativeModel(aktif_model_adi)
                cevap = model.generate_content(final_talimat)

                
                st.markdown("### 🎯 İşte Sınav Sorunuz:")
                st.info(cevap.text)
        else:
            st.warning("Lütfen önce ne tür bir soru istediğinizi yazın.")