import asyncpg
from app.db import get_pool

async def vector_search(query_embedding: list[float], source: str | None, limit: int = 10):
    pool = await get_pool()
    async with pool.acquire() as conn:
        if source:
            rows = await conn.fetch(
                """SELECT id, content, source, 1 - (embedding <=> $1) AS score
                   FROM chunks WHERE source = $2
                   ORDER BY embedding <=> $1 LIMIT $3""",
                query_embedding, source, limit
            )
        else:
            rows = await conn.fetch(
                """SELECT id, content, source, 1 - (embedding <=> $1) AS score
                   FROM chunks ORDER BY embedding <=> $1 LIMIT $2""",
                query_embedding, limit
            )
        return [dict(r) for r in rows]

async def bm25_search(query: str, source: str | None, limit: int = 10):
    pool = await get_pool()
    async with pool.acquire() as conn:
        if source:
            rows = await conn.fetch(
                """SELECT id, content, source, ts_rank(to_tsvector('russian', content), plainto_tsquery('russian', $1)) AS score
                   FROM chunks WHERE to_tsvector('russian', content) @@ plainto_tsquery('russian', $1) AND source = $2
                   ORDER BY score DESC LIMIT $3""",
                query, source, limit
            )
        else:
            rows = await conn.fetch(
                """SELECT id, content, source, ts_rank(to_tsvector('russian', content), plainto_tsquery('russian', $1)) AS score
                   FROM chunks WHERE to_tsvector('russian', content) @@ plainto_tsquery('russian', $1)
                   ORDER BY score DESC LIMIT $2""",
                query, limit
            )
        return [dict(r) for r in rows]

def rrf_fusion(vector_results, bm25_results, k=60):
    scores = {}
    for rank, item in enumerate(vector_results):
        scores[item["id"]] = scores.get(item["id"], 0) + 1 / (rank + k)
    for rank, item in enumerate(bm25_results):
        scores[item["id"]] = scores.get(item["id"], 0) + 1 / (rank + k)
    sorted_ids = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    all_items = {r["id"]: r for r in vector_results + bm25_results}
    return [all_items[i] for i, _ in sorted_ids]

async def hybrid_search(query_embedding, query_text, source, limit=5):
    vec_results = await vector_search(query_embedding, source, limit * 2)
    bm25_results = await bm25_search(query_text, source, limit * 2)
    return rrf_fusion(vec_results, bm25_results)[:limit]