import openai
from pydantic import BaseModel
from app.config import settings

class AnswerResponse(BaseModel):
    answer: str
    sources: list[str] = [] 
    confidence: float = 0.0 
    needs_human: bool

client = openai.AsyncOpenAI(
    base_url=f"{settings.ollama_host}/v1",
    api_key="ollama"
)

async def generate_answer(question: str, context: str) -> AnswerResponse:
    prompt = f"""Ты — ассистент техподдержки. Отвечай ТОЛЬКО на основе контекста.
Если в контексте нет ответа — верни needs_human: true и пустой answer.
Не выдумывай информацию.

Контекст: {context}
Вопрос: {question}"""
    
    for attempt in range(3):
        try:
            response = await client.chat.completions.create(
                model=settings.llm_model,
                messages=[{"role": "user", "content": prompt}],
                response_format={"type": "json_object"},
                extra_body={"reasoning_effort": "none"} # Отключаем долгие размышления Qwen
            )
            content = response.choices[0].message.content
            return AnswerResponse.model_validate_json(content)
        except Exception as e:
            print(f"Ошибка LLM (попытка {attempt+1}): {e}")
            if attempt == 2:
                return AnswerResponse(answer="", sources=[], confidence=0.0, needs_human=True)