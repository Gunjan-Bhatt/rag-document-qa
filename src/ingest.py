from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from src.config import DOCUMENTS_DIR, PERSIST_DIR, EMBEDDING_MODEL

def main():
    DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)
    files = list(DOCUMENTS_DIR.glob("*.txt")) + list(DOCUMENTS_DIR.glob("*.md"))
    if not files:
        raise SystemExit("Add at least one .txt or .md file to data/documents/ before indexing.")
    documents = []
    for path in files:
        documents.extend(TextLoader(str(path), encoding="utf-8").load())
    splitter = RecursiveCharacterTextSplitter(chunk_size=700, chunk_overlap=120)
    chunks = splitter.split_documents(documents)
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    Chroma.from_documents(chunks, embeddings, persist_directory=str(PERSIST_DIR))
    print(f"Indexed {len(chunks)} chunks from {len(files)} documents.")

if __name__ == "__main__":
    main()
