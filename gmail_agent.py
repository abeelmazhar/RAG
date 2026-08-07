import os
import base64
from pathlib import Path

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build

from langchain_core.documents import Document
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS


# ======================================================
# Configuration
# ======================================================

DB_DIR = "./db_gmail"

CHAT_MODEL = "qwen3.5:4b"
EMBED_MODEL = "nomic-embed-text"

# How many latest emails to load on first build
MAX_EMAILS = 20

RETRIEVAL_K = 5
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

# Gmail read-only permission
SCOPES = ["https://www.googleapis.com/auth/gmail.readonly"]


# ======================================================
# Gmail Login
# ======================================================

def get_gmail_service():
    creds = None

    if os.path.exists("token.json"):
        creds = Credentials.from_authorized_user_file(
            "token.json",
            SCOPES
        )

    if not creds or not creds.valid:

        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())

        else:
            flow = InstalledAppFlow.from_client_secrets_file(
                "credentials.json",
                SCOPES
            )
            creds = flow.run_local_server(port=0)

        with open("token.json", "w") as token:
            token.write(creds.to_json())

    service = build(
        "gmail",
        "v1",
        credentials=creds
    )

    print("[OK] Connected to Gmail Successfully!")
    return service


# ======================================================
# Helper: get plain text body from one email
# ======================================================

def get_email_body(payload):
    body = ""

    if "parts" in payload:

        for part in payload["parts"]:

            if part["mimeType"] == "text/plain":
                data = part["body"].get("data")

                if data:
                    body = base64.urlsafe_b64decode(data).decode(
                        "utf-8",
                        errors="ignore"
                    )
                    break

            # nested parts (multipart emails)
            elif "parts" in part:
                nested = get_email_body(part)
                if nested:
                    body = nested
                    break

    else:
        data = payload.get("body", {}).get("data")

        if data:
            body = base64.urlsafe_b64decode(data).decode(
                "utf-8",
                errors="ignore"
            )

    return body


# ======================================================
# Load Emails as LangChain Documents
# ======================================================

def load_emails():
    docs = []

    print("=" * 60)
    print("Loading Emails from Gmail...")
    print("=" * 60)

    service = get_gmail_service()

    results = service.users().messages().list(
        userId="me",
        maxResults=MAX_EMAILS
    ).execute()

    messages = results.get("messages", [])

    if not messages:
        print("No emails found.")
        return docs

    for index, message in enumerate(messages, start=1):

        msg = service.users().messages().get(
            userId="me",
            id=message["id"],
            format="full"
        ).execute()

        headers = msg["payload"]["headers"]

        subject = ""
        sender = ""
        date = ""

        for header in headers:
            name = header["name"].lower()

            if name == "subject":
                subject = header["value"]
            elif name == "from":
                sender = header["value"]
            elif name == "date":
                date = header["value"]

        body = get_email_body(msg["payload"])

        # Skip empty emails
        if not body.strip() and not subject.strip():
            print(f"Skipping empty email {index}")
            continue

        page_content = (
            f"From: {sender}\n"
            f"Subject: {subject}\n"
            f"Date: {date}\n\n"
            f"{body}"
        )

        document = Document(
            page_content=page_content,
            metadata={
                "source": f"gmail:{message['id']}",
                "email_id": message["id"],
                "from": sender,
                "subject": subject,
                "date": date,
            }
        )

        docs.append(document)

        print(f"[OK] Email {index}: {subject[:60]}")
        print(f"     From: {sender}")
        print()

    print("=" * 60)
    print(f"Total Emails Loaded : {len(docs)}")
    print("=" * 60)

    return docs


# ======================================================
# Create / Load FAISS Vector Store
# ======================================================

def get_vectorstore():

    print("=" * 60)
    print("Creating Embedding Model")
    print("=" * 60)

    embeddings = OllamaEmbeddings(
        model=EMBED_MODEL
    )

    # Load existing FAISS DB if already built
    if (Path(DB_DIR) / "index.faiss").exists():

        print("Loading Existing Gmail Database...")

        return FAISS.load_local(
            DB_DIR,
            embeddings,
            allow_dangerous_deserialization=True
        )

    print("Creating New Gmail Database...\n")

    docs = load_emails()

    if not docs:
        raise RuntimeError("No emails loaded. Cannot build database.")

    print(f"Emails Loaded : {len(docs)}")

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

    # Change this question anytime
    query = "Why abeel take leave this month ?"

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
            print("From   :", document.metadata.get("from", ""))
            print("Subject:", document.metadata.get("subject", ""))
            print("Date   :", document.metadata.get("date", ""))
            print("Source :", document.metadata.get("source", ""))
            print()
            print(document.page_content[:300])

        # Build context + show email source in prompt
        context_parts = []
        for doc in results:
            context_parts.append(
                f"From: {doc.metadata.get('from', '')}\n"
                f"Subject: {doc.metadata.get('subject', '')}\n"
                f"Date: {doc.metadata.get('date', '')}\n"
                f"Content:\n{doc.page_content}"
            )

        context = "\n\n".join(context_parts)

        prompt = f"""Use ONLY the email context below to answer the question.
If the answer is not in the context, say you don't know.
Also mention which email (subject / from) your answer came from.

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

        print()
        print("=" * 60)
        print("Emails Used as Sources")
        print("=" * 60)
        for index, document in enumerate(results, start=1):
            print(
                f"{index}. {document.metadata.get('subject', '(no subject)')} "
                f"| From: {document.metadata.get('from', '')}"
            )
