from flask import Flask, request, jsonify, render_template
from groq import Groq
import os
from PyPDF2 import PdfReader
import glob

app = Flask(__name__)

# --- Paths / constants -------------------------------------------------------
app.config["PDF_DIR"] = "knowledge_pdfs"  # Directory where reference PDFs are stored
MODEL_NAME = "llama-3.3-70b-versatile"    # Name of the Groq LLM model to be used
# -----------------------------------------------------------------------------

# Create a Groq client, using either an environment variable or fallback key
groq_client = Groq(api_key=os.getenv(
    "GROQ_API_KEY",
    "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"
))

# Container for preloaded documents (filename + extracted text)
DOCS = []


def read_pdf_text(path: str) -> str:
    """Extract text content from a PDF file; 
    returns an empty string if no text is found."""
    content_parts = []
    with open(path, "rb") as f:
        reader = PdfReader(f)
        for page in reader.pages:
            txt = page.extract_text() or ""
            if txt:
                content_parts.append(txt)
    return ("\n".join(content_parts)).strip()


def discover_pdfs(pdf_dir: str):
    """Locate all PDFs in the specified directory 
    and yield (filename, full_path) for each."""
    for p in glob.glob(os.path.join(pdf_dir, "*.pdf")):
        yield os.path.basename(p), p


def preload_documents():
    """Load all PDF texts from the configured directory into DOCS."""
    target = app.config["PDF_DIR"]
    os.makedirs(target, exist_ok=True)  # Ensure directory exists

    DOCS.clear()  # Reset the list before reloading
    for name, path in discover_pdfs(target):
        try:
            text = read_pdf_text(path)
        except Exception as e:
            print(f"[WARN] Skipping {name}: {e}")
            text = ""
        DOCS.append({"filename": name, "text": text})


def system_prompt_with_docs() -> str:
    """Build the system prompt for the LLM, 
    embedding all document text as reference material."""
    if not DOCS:
        doc_block = "(No documents available.)"
    else:
        doc_block = "\n\n".join(
            f"### Document: {d['filename']}\n{d['text']}" for d in DOCS
        )

    return (
        "You are tasked with diagnosing the illness of the person you'll be speaking to "
        "based on the symptoms they mention during the conversation.\n"
        "You may also refer to the following documents, if available:\n\n"
        f"{doc_block}"
    )


@app.route("/")
def home():
    """Render the home page (index.html)."""
    return render_template("index.html")


@app.route("/chat", methods=["POST"])
def chat():
    """Endpoint for handling chat requests from the user."""
    payload = request.get_json(silent=True) or {}
    user_message = (payload.get("message") or "").strip()

    if not user_message:
        return jsonify({"error": "Message cannot be empty"}), 400

    try:
        # Build the system message with documents included
        sys_msg = system_prompt_with_docs()

        # Send chat request to the Groq LLM
        resp = groq_client.chat.completions.create(
            messages=[
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": user_message},
            ],
            model=MODEL_NAME,         
            temperature=0.1,           # Low randomness for more factual answers
            max_tokens=1024            # Limit response length
        )

        # Extract the assistant's reply
        answer = resp.choices[0].message.content
        return jsonify({"response": answer})

    except Exception as e:
        # Catch-all error handler to avoid crashing the app
        return jsonify({"error": f"Error: {e}"}), 500


if __name__ == "__main__":
    # Preload documents on startup so they’re available immediately
    preload_documents()
    app.run(debug=True)  # Run Flask in debug mode
