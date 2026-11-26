import ollama
from app.config import settings

async def get_embedding(text: str) -> list[float]:
    response = ollama.embed(
        model=settings.embedding_model,
        input=text
    )
    return response['embeddings'][0]