import os
import glob
# FIX: Updated import paths for newer LangChain versions
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter # Changed from langchain.text_splitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

# --- CONFIGURATION ---
SOURCE_DIRECTORY = "library"
PERSIST_DIRECTORY = "salafi_db"

def load_documents():
    documents = []
    # Recursive search for all .txt files in subfolders
    files = glob.glob(os.path.join(SOURCE_DIRECTORY, "**/*.txt"), recursive=True)
    
    if not files:
        print(f"❌ No text files found in '{SOURCE_DIRECTORY}'!")
        return []

    print(f"📚 Found {len(files)} books/articles...")
    for file_path in files:
        try:
            loader = TextLoader(file_path, encoding="utf-8")
            documents.extend(loader.load())
            # Print just the filename, not the full path, for cleanliness
            print(f"   - Loaded: {os.path.basename(file_path)}")
        except Exception as e:
            print(f"   - Error loading {file_path}: {e}")
    return documents

def process_library():
    print("--- STEP 1: Loading Library ---")
    documents = load_documents()
    if not documents: return

    print("\n--- STEP 2: Splitting Text ---")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=80)
    texts = text_splitter.split_documents(documents)
    print(f"   - Split into {len(texts)} chunks of knowledge.")

    print("\n--- STEP 3: Indexing (Multilingual) ---")
    embedding_function = HuggingFaceEmbeddings(model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    
    # Create/Update the database
    db = Chroma.from_documents(documents=texts, embedding=embedding_function, persist_directory=PERSIST_DIRECTORY)
    print(f"\n✅ SUCCESS! Knowledge indexed in '{PERSIST_DIRECTORY}'.")

if __name__ == "__main__":
    process_library()