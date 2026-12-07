"""
rag_app.py - A simple RAG (Retrieval-Augmented Generation) assistant.

It answers questions about all PDFs in the data folder using a free local
model (Ollama). Add or remove PDFs, then delete the chroma_db folder to rebuild.
Later (Month 1) we will TEST this bot with DeepEval and Ragas.

The 5 steps of RAG:
  1. LOAD     - read the PDF
  2. SPLIT    - cut it into small chunks
  3. EMBED    - turn each chunk into numbers (a vector) that capture its meaning
  4. STORE    - save the vectors in ChromaDB (a vector database)
  5. RETRIEVE + GENERATE - find the chunks most similar to the question,
                           give them to the LLM, and let it write the answer

Run from inside the 01-rag-eval folder:
    python rag_app.py
"""

import os
from pathlib import Path

from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate

# ---------------------------------------------------------------------------
# SETTINGS - change these to experiment
# ---------------------------------------------------------------------------
DATA_DIR = "data"                  # every PDF in this folder is loaded
DB_DIR = "chroma_db"               # where ChromaDB saves the vectors on disk
CHAT_MODEL = "llama3.2"            # the LLM that writes answers
EMBED_MODEL = "nomic-embed-text"   # the model that turns text into vectors
CHUNK_SIZE = 800                   # characters per chunk
CHUNK_OVERLAP = 100                # characters shared between neighbouring chunks
TOP_K = 4                          # how many chunks to retrieve per question

embeddings = OllamaEmbeddings(model=EMBED_MODEL)


# ---------------------------------------------------------------------------
# STEPS 1-4: LOAD, SPLIT, EMBED, STORE
# ---------------------------------------------------------------------------
def build_vector_store():
    """Read all PDFs, split them into chunks, embed them, and save to ChromaDB."""
    # 1. LOAD: one Document per PDF page (text + metadata: file name, page number)
    pdf_files = sorted(Path(DATA_DIR).glob("*.pdf"))
    if not pdf_files:
        raise SystemExit(f"No PDF files found in the '{DATA_DIR}' folder.")
    pages = []
    for pdf in pdf_files:
        reader = PdfReader(str(pdf))
        file_pages = [
            Document(page_content=page.extract_text() or "",
                     metadata={"source": str(pdf), "page": i})
            for i, page in enumerate(reader.pages)
        ]
        print(f"  {pdf.name}: {len(file_pages)} pages")
        pages.extend(file_pages)

    # 2. SPLIT: small chunks give more precise search results.
    #    Overlap stops a sentence from being cut in half between two chunks.
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )
    chunks = splitter.split_documents(pages)
    print(f"Loaded {len(pages)} pages -> split into {len(chunks)} chunks")

    # 3 + 4. EMBED and STORE: Chroma calls the embedding model for every chunk
    #        and saves the vectors in the DB_DIR folder.
    return Chroma.from_documents(chunks, embeddings, persist_directory=DB_DIR)


def load_vector_store():
    """Reuse the saved database if it exists, so we don't re-embed every run."""
    if os.path.exists(DB_DIR):
        print("Using existing vector database (delete 'chroma_db' to rebuild)")
        return Chroma(persist_directory=DB_DIR, embedding_function=embeddings)
    return build_vector_store()


vector_store = load_vector_store()

# The retriever finds the TOP_K chunks whose meaning is closest to the question
retriever = vector_store.as_retriever(search_kwargs={"k": TOP_K})

# temperature=0 makes answers as consistent as possible - important for testing
llm = ChatOllama(model=CHAT_MODEL, temperature=0)

# The prompt tells the LLM to use ONLY the retrieved context.
# The "I don't know" rule is something we will TEST in Month 1 (hallucination).
prompt = ChatPromptTemplate.from_template(
    """You are a helpful assistant. Answer the question using ONLY the context below.

Rules:
- Give a COMPLETE answer: if more than one service, option or rule matches the question, list ALL of them.
- Be clear and short. Use bullet points when listing several items, and include numbers exactly as written.
- If the answer is not in the context, reply exactly: "I don't know based on the document."

Context:
{context}

Question: {question}
Answer:"""
)


# ---------------------------------------------------------------------------
# STEP 5: RETRIEVE + GENERATE
# ---------------------------------------------------------------------------
def ask(question: str) -> dict:
    """Answer a question and return everything a tester needs to check it.

    We return the retrieved chunks ('contexts') as well as the answer,
    because evaluation tools need both:
      - Was the right information retrieved?  (retrieval quality)
      - Is the answer faithful to it?         (hallucination check)
    """
    docs = retriever.invoke(question)
    context = "\n\n".join(doc.page_content for doc in docs)

    messages = prompt.format_messages(context=context, question=question)
    answer = llm.invoke(messages).content

    return {
        "question": question,
        "answer": answer,
        "contexts": [doc.page_content for doc in docs],
        # Where each RETRIEVED chunk came from, e.g. "manual.pdf p.3".
        # Note: these are all chunks given to the LLM, not only the ones it used.
        # (Pages are counted from 0 in code, so add 1 for human page numbers)
        "sources": sorted({
            f"{Path(doc.metadata.get('source', '?')).name} p.{doc.metadata.get('page', -1) + 1}"
            for doc in docs
        }),
    }


# ---------------------------------------------------------------------------
# Simple chat loop for trying the bot by hand
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("\nAsk a question about the PDF (type 'exit' to quit)")
    while True:
        question = input("\nYou: ").strip()
        if question.lower() in ("exit", "quit"):
            break
        if not question:
            continue
        result = ask(question)
        print(f"\nBot: {result['answer']}")
        print(f"Retrieved from: {', '.join(result['sources'])}")