import os
import base64

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build

# --------------------------------------------
# Gmail Read Only Permission
# --------------------------------------------

SCOPES = ["https://www.googleapis.com/auth/gmail.readonly"]

# --------------------------------------------
# Login
# --------------------------------------------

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

# --------------------------------------------
# Connect Gmail
# --------------------------------------------

service = build(
    "gmail",
    "v1",
    credentials=creds
)

print("✅ Connected Successfully!")

# --------------------------------------------
# Read Latest 5 Emails
# --------------------------------------------

results = service.users().messages().list(
    userId="me",
    maxResults=5
).execute()

messages = results.get("messages", [])

if not messages:
    print("No emails found.")
    exit()

print("\nLatest Emails\n")

for index, message in enumerate(messages, start=1):

    msg = service.users().messages().get(
        userId="me",
        id=message["id"],
        format="full"
    ).execute()

    headers = msg["payload"]["headers"]

    subject = ""

    sender = ""

    for header in headers:

        if header["name"] == "Subject":
            subject = header["value"]

        elif header["name"] == "From":
            sender = header["value"]

    body = ""

    if "parts" in msg["payload"]:

        for part in msg["payload"]["parts"]:

            if part["mimeType"] == "text/plain":

                data = part["body"].get("data")

                if data:
                    body = base64.urlsafe_b64decode(
                        data
                    ).decode(
                        "utf-8",
                        errors="ignore"
                    )

    else:

        data = msg["payload"]["body"].get("data")

        if data:

            body = base64.urlsafe_b64decode(
                data
            ).decode(
                "utf-8",
                errors="ignore"
            )

    print("=" * 60)
    print(f"Email {index}")
    print("=" * 60)
    print("From   :", sender)
    print("Subject:", subject)
    print()
    print(body[:300])
    print()