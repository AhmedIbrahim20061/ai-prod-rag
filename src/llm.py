"""LLM client implementation backed by the official `google-genai` SDK."""

from google import genai
from google.genai import types

from src.interfaces import RetrievedChunk

SYSTEM_PROMPT = (
    "You are a concise, accurate technical assistant. Answer the user's question "
    "using ONLY the provided context passages. Cite source filenames when making "
    "claims. If the context does not contain enough information to answer, clearly "
    "state that you cannot answer from the provided documents."
)


def format_context(chunks: list[RetrievedChunk]) -> str:
    """Render retrieved chunks into a labeled context block for the LLM prompt."""
    sections: list[str] = []
    for chunk in chunks:
        source = chunk.metadata.get("source", "unknown")
        chunk_index = chunk.metadata.get("chunk_index", "?")
        sections.append(f"[Source: {source} | chunk {chunk_index}]\n{chunk.text}")
    return "\n\n---\n\n".join(sections)


class GeminiLLMClient:
    """Generates grounded answers with Gemini via `google-genai`."""

    def __init__(self, api_key: str, model: str = "gemini-3.5-flash-lite") -> None:
        self._client = genai.Client(api_key=api_key)
        self._model = model

    def generate(self, question: str, context_chunks: list[RetrievedChunk]) -> str:
        """Generate an answer grounded strictly in `context_chunks`."""
        context_block = format_context(context_chunks)
        prompt = f"Context:\n{context_block}\n\nQuestion:\n{question}"
        response = self._client.models.generate_content(
            model=self._model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                temperature=0.2,
            ),
        )
        return (response.text or "").strip()
