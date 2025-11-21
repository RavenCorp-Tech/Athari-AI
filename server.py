import os
from flask import Flask, request, jsonify
from flask_cors import CORS
from langchain_community.vectorstores import Chroma
import google.generativeai as genai
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings

# 1. Load environment variables
load_dotenv()

app = Flask(__name__)
CORS(app)

# --- CONFIGURATION ---
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
if not GOOGLE_API_KEY:
    print("❌ ERROR: GOOGLE_API_KEY not found!")
else:
    print(f"✅ API Key loaded.")

genai.configure(api_key=GOOGLE_API_KEY)
PERSIST_DIRECTORY = "salafi_db"

# Load Database
print("Loading Database...")
# 🟢 KEY UPDATE: Must match the Librarian's model
embedding_function = HuggingFaceEmbeddings(model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")

if os.path.exists(PERSIST_DIRECTORY):
    db = Chroma(persist_directory=PERSIST_DIRECTORY, embedding_function=embedding_function)
    print("✅ Database Loaded.")
else:
    db = None
    print("⚠️ Database not found. Please run librarian.py first.")

@app.route('/api/chat', methods=['POST'])
def chat():
    data = request.json
    query = data.get('message')
    language = data.get('language', 'en')
    mode = data.get('mode', 'detailed')
    
    if not query:
        return jsonify({"error": "No query provided"}), 400

    # 1. RAG Retrieval
    context_text = ""
    sources = []
    
    if db:
        # The multilingual model will automatically match English query to Arabic text
        results = db.similarity_search(query, k=4)
        context_text = "\n\n".join([doc.page_content for doc in results])
        
        # Source tracking (clean filename only)
        for doc in results:
            raw_name = os.path.basename(doc.metadata.get('source', 'Unknown'))
            clean_name = os.path.splitext(raw_name)[0].replace('_', ' ').title()
            if not any(s['title'] == clean_name for s in sources):
                sources.append({"title": clean_name, "author": "Shaykh Khālid al-Ḥāyik"})

    # 2. Language Logic
    lang_instruction = ""
    if language == 'ar':
        lang_instruction = "Answer in **ARABIC ONLY**."
    else:
        lang_instruction = """
        Answer in **ENGLISH ONLY**.
        **CRITICAL:** The [LIBRARY CONTEXT] is likely in **ARABIC**. You must READ the Arabic, UNDERSTAND the ruling/methodology, and EXPLAIN it clearly in English.
        - When using terms like *Jarḥ wa-Taʿdīl*, *Tadlis*, *Mursal*, provide the transliteration.
        """

    # 3. System Prompt
    system_prompt = f"""
    You are an expert research assistant specializing in the works of **Shaykh Abū Shuʿayb Khālid al-Ḥāyik**.
    
    **METHODOLOGY:**
    - The Shaykh follows the way of the *Mutaqaddimūn* (Early Scholars) in Ḥadīth criticism.
    - He often critiques the methodology of late scholars (*Mutaʾakhkhirūn*) like Al-Albānī regarding authentication.
    - Represent his views accurately from the text provided.
    
    **RULES:**
    1. **NO RELIGIOUS INTROS:** Start directly with the answer.
    2. **SOURCE-BASED:** Your primary source is the [LIBRARY CONTEXT] below. 
    3. **TRANSLATION:** If the user asks in English, you act as a **Translator & Explainer**. Read the Arabic context and output a high-quality English explanation.
    4. {lang_instruction}
    5. **FORMAT:** Use **bold** for rulings and *italics* for book titles/terms.
    """

    if mode == 'summary':
        system_prompt += "\nKEEP IT BRIEF (2 paragraphs max). Ignore details not explicitly asked for."
    else:
        system_prompt += "\nPROVIDE A DETAILED, SCHOLARLY RESPONSE. Quote the Arabic evidences if useful, then translate them."

    model = genai.GenerativeModel('gemini-2.0-flash', system_instruction=system_prompt)
    
    full_prompt = f"""
    [LIBRARY CONTEXT (Likely Arabic)]
    {context_text if context_text else "No specific text found. Use general knowledge of Shaykh Khālid al-Ḥāyik's methodology if known, otherwise state you cannot find it."}
    
    [USER QUESTION]
    {query}
    """
    
    try:
        response = model.generate_content(full_prompt)
        answer = response.text
    except Exception as e:
        answer = f"Error: {str(e)}"

    return jsonify({
        "answer": answer,
        "sources": [] # Hiding sources as requested
    })

if __name__ == '__main__':
    print("🚀 Server running on http://localhost:5000")
    app.run(port=5000, debug=True)