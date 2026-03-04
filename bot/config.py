import os
import tiktoken
from pathlib import Path
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

ENV_PATH = Path(__file__).parent.parent / ".env"
load_dotenv(ENV_PATH, override=True)


if not os.getenv("OPENAI_API_KEY"):
    load_dotenv(Path.cwd() / ".env", override=False)

# Токен Telegram бота
BOT_TOKEN = os.getenv("BOT_TOKEN", "")
# API ключ OpenAI
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
# Строка подключения к PostgreSQL
DB_URI = os.getenv("DB_URI", "postgresql://bot_user:bot_password_123@localhost:5432/telegram_bot")

# Модель для создания эмбеддингов
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
# Название таблицы с векторными эмбеддингами
TABLE_EMBEDDNAME = os.getenv("TABLE_EMBEDDNAME", "try")
# Максимальное количество чанков для поиска
LIMIT_SEARCH_EMBEDDINGS = int(os.getenv("LIMIT_SEARCH_EMBEDDINGS", "3"))
# Размерность векторных эмбеддингов
VECTOR_SIZE = int(os.getenv("VECTOR_SIZE", "1536"))
# Максимальное количество токенов в одном чанке
TOKEN_CHANKS = int(os.getenv("TOKEN_CHANKS", "3000"))

# Максимальное количество сообщений в истории диалога
MAX_MESSAGES = int(os.getenv("MAX_MESSAGES", "4"))
# Максимальное количество токенов в контексте
MAX_TOKENS = int(os.getenv("MAX_TOKENS", "1000"))
# Лимит записей при поиске в долговременной памяти
MEMORY_QUERY_LIMIT = int(os.getenv("MEMORY_QUERY_LIMIT", "3"))
# Сколько сообщений сохранять при суммаризации памяти
MEMORY_SUMMARIZE_KEEP = int(os.getenv("MEMORY_SUMMARIZE_KEEP", "2"))
# Максимальное количество попыток суммаризации памяти
MEMORY_SUMMARIZE_ATTEMPTS = int(os.getenv("MEMORY_SUMMARIZE_ATTEMPTS", "2"))
# Температура для LLM анализатора 

ANALYSIS_LLM_TEMPERATURE = float(os.getenv("ANALYSIS_LLM_TEMPERATURE", "0"))
# Максимальное количество токенов для анализатора
ANALYSIS_LLM_MAX_TOKENS = int(os.getenv("ANALYSIS_LLM_MAX_TOKENS", "200"))
# Сколько сообщений истории использовать для анализа
ANALYSIS_HISTORY_LIMIT = int(os.getenv("ANALYSIS_HISTORY_LIMIT", "2"))
# Максимальное количество дополнительных терминов для глубокого поиска
DEEP_SEARCH_TERMS_LIMIT = int(os.getenv("DEEP_SEARCH_TERMS_LIMIT", "2"))
# Ключевые слова для поиска при запросах программ тренировок
DEEP_SEARCH_PROGRAM_KEYWORDS = os.getenv("DEEP_SEARCH_PROGRAM_KEYWORDS", "программа тренировок,планирование тренировок,принципы тренировок").split(",")
# Ключевые слова для автоматического сохранения в долговременную память
MEMORY_TRIGGER_KEYWORDS = os.getenv("MEMORY_TRIGGER_KEYWORDS", "запомни,запиши,не забывай,remember").split(",")

# ID пользователей с доступом к боту
ALLOWED_USER_IDS = set(map(int, os.getenv("ALLOWED_USER_IDS", "").split(",")))
# Смещение часового пояса (Москва = +3)
TIMEZONE_OFFSET = int(os.getenv("TIMEZONE_OFFSET", "3"))

# Уровень детализации логов
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
# Включить логирование поисковых операций
ENABLE_SEARCH_LOGGING = os.getenv("ENABLE_SEARCH_LOGGING", "true").lower() == "true"
# Включить логирование анализа запросов
ENABLE_ANALYSIS_LOGGING = os.getenv("ENABLE_ANALYSIS_LOGGING", "true").lower() == "true"

# Инициализация токенизатора для подсчета токенов
enc = tiktoken.encoding_for_model("gpt-4o-mini")

llm = ChatOpenAI(
    model="gpt-4o-mini", 
    max_tokens=MAX_TOKENS, 
    api_key=OPENAI_API_KEY
)


analysis_llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=ANALYSIS_LLM_TEMPERATURE,  
    max_tokens=ANALYSIS_LLM_MAX_TOKENS,   
    api_key=OPENAI_API_KEY
)