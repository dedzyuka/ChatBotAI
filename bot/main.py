import asyncio
from aiogram import Bot, Dispatcher
from aiogram.filters import CommandStart
from aiogram.types import Message
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.store.postgres.aio import AsyncPostgresStore
from langchain_postgres import PGEngine
from typing import List

from .graph import create_graph, create_clean_state, validate_state
from .config import DB_URI, BOT_TOKEN, TABLE_EMBEDDNAME, VECTOR_SIZE, ALLOWED_USER_IDS

bot = Bot(token=BOT_TOKEN)
dp = Dispatcher()

async def get_or_create_state(app, thread_id, user_id, initial_message):
    saved_state = await app.aget_state(
        config={"configurable": {"thread_id": thread_id}}
    )

    if saved_state is None:
        print(f"СОЗДАНО НОВОЕ СОСТОЯНИЕ для пользователя {user_id}")
        return create_clean_state(user_id, initial_message)
    else:
        state = saved_state.values
        current_memory = state.get("memory", [])
        
        print(f"ВОССТАНОВЛЕНО СОСТОЯНИЕ:")
        print(f"   - Память: {len(current_memory)} сообщений")
        print(f"   - Предыдущий запрос: '{state.get('message', 'нет')}'")
        
        clean_state = create_clean_state(user_id, initial_message, current_memory)
        
        print(f"НОВЫЙ ЗАПРОС: '{initial_message}'")
        print(f" СОСТОЯНИЕ АНАЛИЗАТОРА СБРОШЕНО")
        
        return clean_state

def check_user_access(user_id: int) -> bool:
    return user_id in ALLOWED_USER_IDS

@dp.message(CommandStart())
async def handle_start(message: Message):
    if not check_user_access(message.from_user.id):
        await message.answer("Доступ запрещён. Обратитесь к администратору.")
        return
    
    user_id = str(message.from_user.id)
    thread_id = f"thread_{user_id}"

    print("\n" + "=" * 80)
    print(f"НОВЫЙ ПОЛЬЗОВАТЕЛЬ: {user_id}")
    print("=" * 80)

    async with AsyncPostgresSaver.from_conn_string(DB_URI) as saver:
        graph = create_graph()
        app = graph.compile(checkpointer=saver)

        state = await get_or_create_state(
            app, thread_id, user_id, "Привет! Я готов помочь."
        )

        result = await app.ainvoke(
            state,
            config={"configurable": {"thread_id": thread_id}}
        )

    await message.answer(result["message"])

@dp.message()
async def handle_message(message: Message):
    if not check_user_access(message.from_user.id):
        await message.answer(" Доступ запрещён. Обратитесь к администратору.")
        return
    
    user_id = str(message.from_user.id)
    thread_id = f"thread_{user_id}"
    user_msg = message.text or ""

    print("\n" + "=" * 80)
    print(f"НОВЫЙ ЗАПРОС ОТ {user_id}: '{user_msg}'")
    print("=" * 80)

    async with AsyncPostgresSaver.from_conn_string(DB_URI) as saver:
        graph = create_graph()
        app = graph.compile(checkpointer=saver)
        
        state = await get_or_create_state(app, thread_id, user_id, user_msg)
        
        if not await validate_state(state, user_msg):
            print("ПЕРЕСОЗДАЮ СОСТОЯНИЕ ИЗ-ЗА ОШИБКИ ВАЛИДАЦИИ...")
            state = create_clean_state(user_id, user_msg, state.get("memory", []))
        
        print(f"ЗАПУСКАЮ ГРАФ С СООБЩЕНИЕМ: '{state['message']}'")
        
        result = await app.ainvoke(
            state,
            config={"configurable": {"thread_id": thread_id}}
        )

    print("\n" + "=" * 80)
    print(f" ЗАПРОС ОБРАБОТАН: {len(result['message'])} символов")
    print("=" * 80)

    await message.answer(result["message"])

async def main():
    if not BOT_TOKEN:
        raise RuntimeError("BOT_TOKEN is not set. Please set it in your .env file.")
   
    print(f"БОТ НАСТРОЕН ДЛЯ {len(ALLOWED_USER_IDS)} ПОЛЬЗОВАТЕЛЕЙ: {ALLOWED_USER_IDS}")
   
    print("ИНИЦИАЛИЗАЦИЯ БАЗЫ ДАННЫХ...")
    async with AsyncPostgresSaver.from_conn_string(DB_URI) as saver:
        await saver.setup()
    async with AsyncPostgresStore.from_conn_string(DB_URI) as store:
        await store.setup()
   
    db_uri_for_asyncpg = DB_URI.replace('postgresql://', 'postgresql+asyncpg://')
    engine = PGEngine.from_connection_string(url=db_uri_for_asyncpg)
   
    try:
        await engine.ainit_vectorstore_table(
            table_name=TABLE_EMBEDDNAME,
            vector_size=VECTOR_SIZE
        )
        print(f"ТАБЛИЦА ВЕКТОРНОГО ХРАНИЛИЩА СОЗДАНА: {TABLE_EMBEDDNAME}")
    except Exception as e:
        if "already exists" in str(e).lower() or "duplicate" in str(e).lower():
            print(f" ТАБЛИЦА {TABLE_EMBEDDNAME} УЖЕ СУЩЕСТВУЕТ, ПРОДОЛЖАЕМ РАБОТУ")
        else:
            raise e
   
    print("AGENTIC RAG БОТ ЗАПУЩЕН")
    
    await dp.start_polling(bot, skip_updates=True)