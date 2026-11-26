import asyncio
from app.db import init_db, get_pool
from app.embeddings import get_embedding

async def seed_data():
    print("--- Старт наполнения базы данных ---")
    
    await init_db()
    pool = await get_pool()
    
    docs = [
        ("1", "Пароль от Wi-Fi в офисе: SuperSecret123", "it_docs"),
        ("2", "Чтобы получить доступ к интернету, обратитесь в IT-отдел.", "it_docs")
    ]

    print("Генерация реальных векторов через Ollama (nomic-embed-text)...")
    
    async with pool.acquire() as conn:
        await conn.execute("TRUNCATE TABLE chunks")
        print("Старые данные удалены.")
        
        for doc_id, content, source in docs:
            print(f"Векторизация документа {doc_id}...")
            
            embedding = await get_embedding(content)
            
            await conn.execute(
                """
                INSERT INTO chunks (doc_id, content, embedding, source) 
                VALUES ($1, $2, $3, $4)
                """,
                doc_id, content, embedding, source
            )
            print(f"Документ {doc_id} успешно добавлен.")
            
    print("--- Готово! База данных наполнена реальными векторами. ---")

if __name__ == "__main__":
    asyncio.run(seed_data())