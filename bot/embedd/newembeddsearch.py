import asyncio
from langchain_openai import OpenAIEmbeddings
from langchain_postgres.v2.vectorstores import AsyncPGVectorStore
from langchain_postgres.v2.engine import PGEngine

from ..config import LIMIT_SEARCH_EMBEDDINGS, EMBEDDING_MODEL, DB_URI, OPENAI_API_KEY, TABLE_EMBEDDNAME

async def embeddsearch(req: str):
    print(f"ВЫПОЛНЯЮ ПОИСК В БАЗЕ: '{req}'")
    db_uri_for_asyncpg = DB_URI.replace('postgresql://', 'postgresql+asyncpg://')
    engine = PGEngine.from_connection_string(url=db_uri_for_asyncpg)
    
    embedding = OpenAIEmbeddings(
        model=EMBEDDING_MODEL,  
        openai_api_key="" 
    )
    
    store = await AsyncPGVectorStore.create(
        embedding_service=embedding,
        engine=engine,
        table_name=TABLE_EMBEDDNAME
    )

    docs = await store.asimilarity_search(
        query=req,
        k=LIMIT_SEARCH_EMBEDDINGS
    )
    
    allSearch = " "
    if docs:
        print(f"НАЙДЕНО ДАННЫХ В БАЗЕ: {len(docs)} чанков")
        doc_texts = [
            doc.page_content if hasattr(doc, "page_content") else doc.content
            for doc in docs
        ]
        for i, text in enumerate(doc_texts, 1):
            allSearch += f"{i}: {text}\n{'='*50}"
        return allSearch
    else:
        print("НЕ НАЙДЕНО ДАННЫХ В БАЗЕ")
        return []