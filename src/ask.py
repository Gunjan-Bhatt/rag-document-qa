import argparse
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from src.config import PERSIST_DIR, EMBEDDING_MODEL, OPENAI_API_KEY, OPENAI_MODEL

def main():
    parser = argparse.ArgumentParser(description="Ask a question over your indexed documents.")
    parser.add_argument("question", help="Question to ask")
    args = parser.parse_args()
    if not PERSIST_DIR.exists():
        raise SystemExit("Vector index not found. Run: python -m src.ingest")
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    store = Chroma(persist_directory=str(PERSIST_DIR), embedding_function=embeddings)
    docs = store.similarity_search(args.question, k=4)
    if not docs:
        print("No relevant document chunks were found.")
        return
    context = "\n\n".join(
        f"[Source: {d.metadata.get('source', 'unknown')}]\n{d.page_content}" for d in docs
    )
    if OPENAI_API_KEY:
        from langchain_openai import ChatOpenAI
        from langchain_core.messages import SystemMessage, HumanMessage
        llm = ChatOpenAI(model=OPENAI_MODEL, temperature=0)
        response = llm.invoke([
            SystemMessage(content="Answer only from the supplied context. If the answer is absent, say you cannot find it. Cite source filenames."),
            HumanMessage(content=f"Context:\n{context}\n\nQuestion: {args.question}")
        ])
        print("\nAnswer:\n", response.content)
    else:
        print("OPENAI_API_KEY is not set. Showing retrieved evidence instead of an LLM-generated answer.")
        print("\nRetrieved context:\n", context)

if __name__ == "__main__":
    main()
