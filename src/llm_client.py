"""
llm_client.py
Step 3 — Ollama LLM integration.

Wraps the Ollama REST API (/api/chat) for chat-style completions.
Supports streaming and non-streaming modes.

Recommended models (pull one before running):
  ollama pull llama3.2       # ~2GB, fast, good quality
  ollama pull mistral        # ~4GB, excellent reasoning
  ollama pull phi3           # ~2GB, very fast, lightweight
  ollama pull llama3.1:8b    # ~5GB, best quality locally
"""

import json
import time
from typing import Iterator, Optional

import requests

# ── Config ────────────────────────────────────────────────────────────────────
OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_MODEL = "llama3.2"          # change to "mistral" or "phi3" if preferred
TIMEOUT = 120                        # seconds per request
MAX_RETRIES = 3


# ── Client ────────────────────────────────────────────────────────────────────

class OllamaClient:
    """
    Client for the Ollama REST API.
    Supports both streaming and non-streaming chat completions.
    """

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        base_url: str = OLLAMA_BASE_URL,
        temperature: float = 0.1,    # low temp for factual RAG responses
        num_ctx: int = 4096,         # context window size
    ):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.temperature = temperature
        self.num_ctx = num_ctx
        self._verify_connection()

    def _verify_connection(self):
        """Check that Ollama is running and the model is available."""
        try:
            resp = requests.get(f"{self.base_url}/api/tags", timeout=5)
            resp.raise_for_status()
            available = [m["name"] for m in resp.json().get("models", [])]

            # Check if model (or a variant) is available
            model_base = self.model.split(":")[0]
            matches = [m for m in available if m.startswith(model_base)]

            if not matches:
                print(f"\n[WARNING] Model '{self.model}' not found in Ollama.")
                print(f"Available models: {available}")
                print(f"Run: ollama pull {self.model}\n")
            else:
                print(f"Ollama OK — using model: {matches[0]}")
                self.model = matches[0]  # use exact name

        except requests.ConnectionError:
            raise RuntimeError(
                "Cannot connect to Ollama at http://localhost:11434\n"
                "Make sure Ollama is running: `ollama serve`"
            )

    def chat(
        self,
        messages: list[dict],
        stream: bool = False,
    ) -> str:
        """
        Send a chat request to Ollama.

        Args:
            messages: List of {role, content} dicts (OpenAI-compatible format).
            stream:   If True, print tokens as they arrive and return full text.

        Returns:
            Complete assistant response as a string.
        """
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": stream,
            "options": {
                "temperature": self.temperature,
                "num_ctx": self.num_ctx,
            },
        }

        for attempt in range(1, MAX_RETRIES + 1):
            try:
                if stream:
                    return self._stream_chat(payload)
                else:
                    return self._blocking_chat(payload)
            except requests.Timeout:
                print(f"  [Timeout] Attempt {attempt}/{MAX_RETRIES}")
                if attempt == MAX_RETRIES:
                    return "[ERROR: Ollama request timed out]"
                time.sleep(2 ** attempt)
            except requests.RequestException as e:
                return f"[ERROR: Ollama request failed — {e}]"

    def _blocking_chat(self, payload: dict) -> str:
        """Non-streaming chat call."""
        payload["stream"] = False
        resp = requests.post(
            f"{self.base_url}/api/chat",
            json=payload,
            timeout=TIMEOUT,
        )
        resp.raise_for_status()
        return resp.json()["message"]["content"]

    def _stream_chat(self, payload: dict) -> str:
        """Streaming chat — prints tokens as they arrive, returns full text."""
        payload["stream"] = True
        full_response = []

        with requests.post(
            f"{self.base_url}/api/chat",
            json=payload,
            stream=True,
            timeout=TIMEOUT,
        ) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines():
                if line:
                    data = json.loads(line)
                    token = data.get("message", {}).get("content", "")
                    print(token, end="", flush=True)
                    full_response.append(token)
                    if data.get("done"):
                        break

        print()  # newline after streaming
        return "".join(full_response)

    def generate(self, prompt: str, stream: bool = False) -> str:
        """Single-turn generation (wraps prompt in user message)."""
        return self.chat(
            messages=[{"role": "user", "content": prompt}],
            stream=stream,
        )

    def list_models(self) -> list[str]:
        """Return list of locally available Ollama models."""
        resp = requests.get(f"{self.base_url}/api/tags", timeout=10)
        return [m["name"] for m in resp.json().get("models", [])]


# ── Prompt Templates ──────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are a knowledgeable AI research assistant specializing in 
Natural Language Processing and machine learning. You answer questions based strictly 
on the provided context from academic papers.

Guidelines:
- Answer only from the provided context. Do not use prior knowledge beyond what is given.
- If the answer is not in the context, say "I cannot find this information in the provided documents."
- Be concise, precise, and cite the source paper when possible (e.g., "According to the BERT paper...").
- Use technical language appropriate for a machine learning practitioner.
"""

RAG_PROMPT_TEMPLATE = """\
Context from retrieved documents:
{context}

---

Conversation history:
{history}

---

User question: {question}

Please answer the question using only the information in the context above. 
If you reference specific details, mention the source paper."""


def build_rag_prompt(
    question: str,
    context: str,
    history: str = "",
) -> list[dict]:
    """Construct the messages list for a RAG query."""
    user_content = RAG_PROMPT_TEMPLATE.format(
        context=context,
        history=history if history else "(No previous conversation)",
        question=question,
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


if __name__ == "__main__":
    client = OllamaClient()
    print("\nAvailable models:", client.list_models())

    # Quick test
    response = client.generate("What is a transformer in NLP? (one sentence)", stream=True)
    print(f"\nResponse: {response}")
