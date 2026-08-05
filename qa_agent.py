from pathlib import Path
from pypdf import PdfReader

from langchain_core.documents import Document
from langchain_ollama import ChatOllama, OllamaEmbeddings

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS

# ======================================================
# Configuration
# ======================================================

DOCS_DIR = "./docs"
DB_DIR = "./db"

CHAT_MODEL = "qwen3.5:4b"
EMBED_MODEL = "nomic-embed-text"

RETRIEVAL_K = 5
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200


# ======================================================
# Load Documents
# ======================================================

def load_documents():
    docs = []

    print("=" * 60)
    print("Loading Documents...")
    print("=" * 60)

    for path in Path(DOCS_DIR).rglob("*"):

        # Skip directories
        if not path.is_file():
            continue

        text = None

        # TXT / MD Files
        if path.suffix.lower() in {".txt", ".md"}:

            print(f"Reading Text File : {path}")

            text = path.read_text(
                encoding="utf-8",
                errors="ignore"
            )

        # PDF Files
        elif path.suffix.lower() == ".pdf":

            print(f"Reading PDF File  : {path}")

            pdf = PdfReader(str(path))

            text = "\n".join(
                page.extract_text() or ""
                for page in pdf.pages
            )

        # Unsupported File
        else:

            print(f"Skipping Unsupported File : {path.name}")
            continue

        document = Document(
            page_content=text,
            metadata={
                "source": str(path)
            }
        )

        docs.append(document)

        print(f"[OK] Added Document ({len(text)} characters)")
        print()

    print("=" * 60)
    print(f"Total Documents Loaded : {len(docs)}")
    print("=" * 60)

    return docs


# ======================================================
# Create Embedding Model
# ======================================================

def get_vectorstore():

    print("=" * 60)
    print("Creating Embedding Model")
    print("=" * 60)

    embeddings = OllamaEmbeddings(
        model=EMBED_MODEL
    )

    # FAISS saves index.faiss + index.pkl inside DB_DIR
    if (Path(DB_DIR) / "index.faiss").exists():

        print("Loading Existing Database...")

        return FAISS.load_local(
            DB_DIR,
            embeddings,
            allow_dangerous_deserialization=True
        )

    print("Creating New Database...\n")

    docs = load_documents()

    print(f"Documents Loaded : {len(docs)}")

    print()
    print("=" * 60)
    print("Creating Text Splitter")
    print("=" * 60)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )

    chunks = splitter.split_documents(docs)

    print(f"Total Chunks : {len(chunks)}")

    print()
    print("Creating FAISS Database...")

    vector_store = FAISS.from_documents(
        documents=chunks,
        embedding=embeddings
    )

    vector_store.save_local(DB_DIR)

    print("Database Created Successfully!")

    return vector_store


# ======================================================
# Main
# ======================================================

if __name__ == "__main__":

    vector_store = get_vectorstore()
    print("[OK] get_vectorstore() finished")

    query = "in whihc university abeel studied ?"

    print("Before similarity search")

    results = vector_store.similarity_search(
        query=query,
        k=RETRIEVAL_K
    )

    print("[OK] After similarity search")

    print("=" * 60)
    print("Search Results")
    print("=" * 60)

    if not results:
        print("No results found.")
    else:
        for index, document in enumerate(results, start=1):
            print(f"\nResult {index}")
            print("-" * 40)
            print("Source:", document.metadata["source"])
            print()
            print(document.page_content[:300])

        # Build context from retrieved chunks
        context = "\n\n".join(
            doc.page_content for doc in results
        )

        prompt = f"""Use ONLY the context below to answer the question.
If the answer is not in the context, say you don't know.

Context:
{context}

Question: {query}

Answer:"""

        print()
        print("=" * 60)
        print("Generating Answer...")
        print("=" * 60)

        llm = ChatOllama(model=CHAT_MODEL, temperature=0)
        response = llm.invoke(prompt)

        print()
        print("=" * 60)
        print("Final Answer")
        print("=" * 60)
        print(response.content)
