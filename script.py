import asyncio
import os
import pdfplumber
from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_postgres.v2.vectorstores import AsyncPGVectorStore
from langchain_core.documents.base import Document as LCDocument
from langchain_openai import OpenAIEmbeddings  
from langchain_postgres.v2.engine import PGEngine

from bot.config import DB_URI, EMBEDDING_MODEL, OPENAI_API_KEY,TABLE_EMBEDDNAME,TOKEN_CHANKS


class ChunkProcessor:
    def __init__(self, chunk_size: int = TOKEN_CHANKS, chunk_overlap: int = 200):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
        )
    
    def read_pdf_file(self, file_path: str) -> str:

        try:
            if not os.path.exists(file_path):
                raise FileNotFoundError(f"Файл {file_path} не найден")
            
            full_text = []
            
            with pdfplumber.open(file_path) as pdf:
                for page_num, page in enumerate(pdf.pages):
                    text = page.extract_text()
                    if text and text.strip():
                        full_text.append(f"--- Страница {page_num + 1} ---")
                        full_text.append(text.strip())
                    
                    tables = page.extract_tables()
                    for table_num, table in enumerate(tables):
                        if table: 
                            full_text.append(f"\n--- Таблица {table_num + 1} на странице {page_num + 1} ---")
                            for row in table:
                                cleaned_row = [str(cell) if cell is not None else "" for cell in row]
                                full_text.append(" | ".join(cleaned_row))
                            full_text.append("") 
            
            result_text = "\n".join(full_text)
            print(f"Прочитан PDF-документ: {len(result_text)} символов")
            return result_text
            
        except Exception as e:
            print(f"Ошибка при чтении PDF-файла {file_path}: {e}")
            raise
    
    def split_text(self, text: str, document_name: str, metadata: dict = None) -> list[dict]:
        chunks = self.text_splitter.split_text(text)
        
        chunk_data = []
        for i, chunk_text in enumerate(chunks):
            chunk_data.append({
                "content": chunk_text,
                "chunk_index": i,
                "document_name": document_name,
                "metadata": metadata or {}
            })
        
        print(f"✂️ Текст разбит на {len(chunk_data)} чанков")
        return chunk_data

async def delete_existing_document_chunks(store, document_name: str):
    try:
        all_docs = await store.asimilarity_search(" ", k=10000)
        
        docs_to_delete = [
            doc for doc in all_docs 
            if doc.metadata.get("document_name") == document_name
        ]
        
        if not docs_to_delete:
            print(f"Документ '{document_name}' не найден в БД для удаления")
            return True
            
        ids_to_delete = []
        for doc in docs_to_delete:
            if hasattr(doc, 'id') and doc.id:
                ids_to_delete.append(doc.id)
        
        if not ids_to_delete:
            print(f"Не удалось найти ID для документа '{document_name}'")
            return False
        
        await store.adelete(ids=ids_to_delete)
        print(f"Удалено {len(ids_to_delete)} чанков документа: {document_name}")
        return True
        
    except Exception as e:
        print(f"Ошибка при удалении документа {document_name}: {e}")
        return False

async def document_exists(store, document_name: str):
    try:
        all_docs = await store.asimilarity_search(" ", k=10000)
        existing_docs = [
            doc for doc in all_docs 
            if doc.metadata.get("document_name") == document_name
        ]
        return len(existing_docs) > 0
    except Exception as e:
        print(f"⚠️ Ошибка при проверке существования документа: {e}")
        return False

async def process_single_document(file_path: str):
    engine = PGEngine.from_connection_string(
        url=DB_URI.replace('postgresql://', 'postgresql+asyncpg://')
    )
    
    embedding = OpenAIEmbeddings(
        model=EMBEDDING_MODEL,  
        openai_api_key="" 
    )
    
    store = await AsyncPGVectorStore.create(
        embedding_service=embedding,
        engine=engine,
        table_name=TABLE_EMBEDDNAME
    )
    
    chunk_processor = ChunkProcessor()
    
    try:
        print(f"\nОбработка документа: {file_path}")
        
        exists = await document_exists(store, file_path)
        if exists:
            print("Документ существует, удаляем старую версию...")
            await delete_existing_document_chunks(store, file_path)
        else:
            print("Документ новый, загружаем в БД...")
        
        text = chunk_processor.read_pdf_file(file_path)
        
        if not text.strip():
            print("Не удалось извлечь текст из PDF-файла")
            return False
        
        chunks = chunk_processor.split_text(
            text=text,
            document_name=file_path,
            metadata={"source": "pdf", "processed_by": "chunk_processor"}
        )
        
        documents = []
        for chunk in chunks:
            lc_document = LCDocument(
                page_content=chunk["content"],
                metadata={
                    "chunk_index": chunk["chunk_index"],
                    "document_name": chunk["document_name"],
                    **chunk["metadata"]
                }
            )
            documents.append(lc_document)
        
        if documents:
            ids = await store.aadd_documents(documents=documents)
            print(f"Успешно загружено {len(ids)} чанков документа: {file_path}")
            return True
        else:
            print("Нет чанков для загрузки")
            return False
            
    except Exception as e:
        print(f"Ошибка при обработке документа {file_path}: {e}")
        return False

async def main():
    print("Система обработки PDF-документов с заменой (OpenAI)")
    print("=" * 50)
    
    print("\nВведите путь к PDF-документу:")
    file_path = input().strip()
    
    if not file_path:
        print("Не указан путь к документу")
        return
    
    if not Path(file_path).exists():
        print(f"Файл {file_path} не существует")
        return
 
    if not file_path.lower().endswith('.pdf'):
        print("Предупреждение: файл должен иметь расширение .pdf")
        response = input("Продолжить обработку? (y/n): ").strip().lower()
        if response != 'y':
            print("Обработка отменена")
            return
    
    print(f"\nНачинаем обработку документа: {file_path}")
    success = await process_single_document(file_path)
    
    if success:
        print(f"\nДокумент '{file_path}' успешно обработан и загружен в БД!")
    else:
        print(f"\nОшибка при обработке документа '{file_path}'")

if __name__ == "__main__":
    asyncio.run(main())
