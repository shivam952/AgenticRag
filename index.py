# --- NLTK bootstrap (avoids global install paths/permissions) ---
import os
import nltk

NLTK_DIR = os.path.join(os.path.dirname(__file__), "nltk_data")
os.makedirs(NLTK_DIR, exist_ok=True)
nltk.data.path.append(NLTK_DIR)

def ensure_nltk(pkg, path):
    try:
        nltk.data.find(path)
    except LookupError:
        nltk.download(pkg, download_dir=NLTK_DIR)

# stopwords lives under corpora; punkt under tokenizers
ensure_nltk("stopwords", "corpora/stopwords")
ensure_nltk("punkt", "tokenizers/punkt")


from pathlib import Path
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, StorageContext
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama
from llama_index.core import Settings


DATA_DIR = "data"
PERSIST_DIR = "storage"

# Use Ollama locally for both LLM (not strictly needed to index) and embeddings
Settings.llm = Ollama(model="llama3.1:8b")
Settings.embed_model = OllamaEmbedding(model_name="nomic-embed-text")  # via Ollama

docs = SimpleDirectoryReader(DATA_DIR).load_data()
index = VectorStoreIndex.from_documents(docs)

# persist to disk so we don’t rebuild each run
storage_context = StorageContext.from_defaults()
index.storage_context.persist(persist_dir=PERSIST_DIR)

print(f"Indexed {len(docs)} files → {PERSIST_DIR}")
