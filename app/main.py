from contextlib import asynccontextmanager
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, UploadFile, File
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
import tempfile
import base64
import os

from app.db import init_db
from app.stt import transcribe_audio
from app.embeddings import get_embedding
from app.rag import hybrid_search
from app.llm import generate_answer
from app.privacy import anonymize
from app.tts import synthesize

@asynccontextmanager
async def lifespan(app: FastAPI):
    await init_db()
    yield

app = FastAPI(lifespan=lifespan)

if not os.path.exists("static"):
    os.makedirs("static")

app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/")
async def root():
    """Отдает главную страницу с интерфейсом чата."""
    return FileResponse("static/index.html")

@app.get("/health")
async def health():
    return {"status": "ok"}

@app.post("/voice-ask")
async def voice_ask(file: UploadFile = File(...)):
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_in:
        tmp_in.write(await file.read())
        input_path = tmp_in.name

    try:
        segments = transcribe_audio(input_path)
        question = " ".join(s["text"] for s in segments)
        if not question.strip():
            return {"error": "Не удалось распознать речь"}

        safe_question = anonymize(question)
        query_emb = await get_embedding(safe_question)
        chunks = await hybrid_search(query_emb, safe_question, source=None, limit=5)
        context = "\n---\n".join(c["content"] for c in chunks)

        result = await generate_answer(safe_question, context)

        output_path = input_path.replace(".wav", "_answer.mp3")
        await synthesize(result.answer or "Извините, я не могу ответить на этот вопрос.", output_path)

        return FileResponse(output_path, media_type="audio/mpeg", filename="answer.mp3")
    finally:
        if os.path.exists(input_path):
            os.remove(input_path)

@app.websocket("/ws/voice")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            audio_data = await websocket.receive_bytes()
            
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_in:
                tmp_in.write(audio_data)
                input_path = tmp_in.name

            try:
                segments = transcribe_audio(input_path)
                question = " ".join(s["text"] for s in segments)
                
                if not question.strip():
                    await websocket.send_json({"type": "error", "message": "Не удалось распознать речь"})
                    continue

                await websocket.send_json({"type": "transcription", "text": question})

                safe_question = anonymize(question)
                query_emb = await get_embedding(safe_question)
                chunks = await hybrid_search(query_emb, safe_question, source=None, limit=5)
                context = "\n---\n".join(c["content"] for c in chunks)
                result = await generate_answer(safe_question, context)

                output_path = input_path.replace(".wav", "_answer.mp3")
                answer_text = result.answer or "Извините, я не могу ответить на этот вопрос."
                await synthesize(answer_text, output_path)

                with open(output_path, "rb") as audio_file:
                    audio_base64 = base64.b64encode(audio_file.read()).decode('utf-8')

                await websocket.send_json({
                    "type": "answer",
                    "text": answer_text,
                    "audio": audio_base64
                })

                os.remove(input_path)
                os.remove(output_path)

            except Exception as e:
                print(f"Ошибка обработки: {e}")
                await websocket.send_json({"type": "error", "message": f"Внутренняя ошибка: {str(e)}"})
                if os.path.exists(input_path):
                    os.remove(input_path)

    except WebSocketDisconnect:
        print("Клиент отключился")