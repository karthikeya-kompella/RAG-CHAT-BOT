# RAG-CHAT-BOT

A local Research RAG chat application that lets you upload PDFs, TXT, and MD files and ask questions using an OpenRouter/OpenAI backend.

## Features

- Upload and index documents
- Search the indexed content using Retrieval-Augmented Generation (RAG)
- Query the system in multiple modes: Q&A, Code, Explain
- Uses OpenRouter/OpenAI via API key

## Setup

1. Clone the repository (already done if working locally):
   ```bash
   git clone https://github.com/karthikeya5258044/RAG-CHAT-BOT.git
   cd RAG-CHAT-BOT
   ```

2. Create and activate a Python virtual environment:
   ```bash
   python -m venv venv
   .\venv\Scripts\Activate.ps1  # PowerShell
   # or
   .\venv\Scripts\activate.bat  # Command Prompt
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Add your OpenRouter API key to `.env`:
   ```ini
   OPENROUTER_API_KEY=sk-or-<your-key>
   ```

   The project already includes a `.env` file and a `.gitignore` to keep this key local.

## Running the app

Start the backend API server:

```bash
uvicorn main:app --reload --port 8000
```

Then open the frontend in the browser by loading `index.html` from the project folder.

> If you want, you can also serve the frontend over a local HTTP server instead of opening the file directly:
>
> ```bash
> python -m http.server 5500
> ```
>
> Then open `http://127.0.0.1:5500`.

## Notes

- This app requires the backend API to run, so GitHub Pages is not suitable for hosting the full application.
- If you want to deploy it publicly, use a server or cloud host that supports Python/FastAPI.

## Repository

`https://github.com/karthikeya5258044/RAG-CHAT-BOT`
