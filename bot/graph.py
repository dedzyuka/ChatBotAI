import json
import uuid
from typing import TypedDict, List
from langgraph.graph import StateGraph, END
from langgraph.store.postgres.aio import AsyncPostgresStore
from langmem import create_memory_store_manager

from .config import (
    MAX_MESSAGES, MAX_TOKENS, DB_URI, llm, analysis_llm,
    MEMORY_QUERY_LIMIT, MEMORY_SUMMARIZE_KEEP, MEMORY_SUMMARIZE_ATTEMPTS,
    DEEP_SEARCH_TERMS_LIMIT, DEEP_SEARCH_PROGRAM_KEYWORDS, MEMORY_TRIGGER_KEYWORDS,
    TIMEZONE_OFFSET, ANALYSIS_HISTORY_LIMIT
)
from .memory import summarize_memory, count_tokens
from .embedd.newembeddsearch import embeddsearch

from datetime import datetime, timedelta, timezone

class State(TypedDict):
    memory: List[dict]
    message: str
    user_id: str
    sys_chanck_msg: str
    memory_context: str
    full_context: str
    query_type: str
    search_decision: str
    search_reasoning: str
    expected_search_terms: List[str]
    search_performed: bool
    search_strategy: str

def create_clean_state(user_id: str, message: str, memory: List[dict] = None) -> dict:
    return {
        "memory": memory or [],
        "message": message,
        "user_id": user_id,
        "sys_chanck_msg": "",
        "memory_context": "",
        "query_type": "",
        "search_decision": "",
        "search_reasoning": "",
        "expected_search_terms": [],
        "search_performed": False,
        "search_strategy": ""
    }

async def validate_state(state: State, expected_message: str) -> bool:
    if state["message"] != expected_message:
        print(f"ВАЛИДАЦИЯ: Несоответствие сообщения! Ожидалось: '{expected_message}', Получил: '{state['message']}'", flush=True)
        return False
    
    if state.get("query_type") and state["message"] != expected_message:
        print(f"ВАЛИДАЦИЯ: Обнаружен старый query_type: {state.get('query_type')}", flush=True)
        return False
        
    print("Валидация состояния пройдена", flush=True)
    return True

async def fallback_query_analysis(state: State, llm_response: str = ""):
    user_msg = state["message"].lower()
    
    print(f"Активирован минимальный fallback анализ для: {user_msg}", flush=True)
    
    if len(user_msg.strip()) == 0 or user_msg in [".", " ", ".."]:
        return {
            **state,
            "query_type": "other_question",
            "search_decision": "no_search",
            "search_reasoning": "пустой запрос (fallback)",
            "expected_search_terms": [],
            "need_search": False
        }
    else:
        return {
            **state,
            "query_type": "simple_question",
            "search_decision": "basic_search",
            "search_reasoning": "стандартный поиск (fallback)",
            "expected_search_terms": [],
            "need_search": True
        }

async def intelligent_query_analyzer(state: State):
    current_message = state["message"]
    print(f"\nАНАЛИЗИРУЮ ЗАПРОС: '{current_message}'", flush=True)
    
    if state.get("query_type") and state["message"] != current_message:
        print(f"ОБНАРУЖЕНЫ СТАРЫЕ ДАННЫЕ! Сбрасываю состояние анализатора...", flush=True)
        state = {
            **state,
            "query_type": "",
            "search_decision": "",
            "search_reasoning": "",
            "expected_search_terms": [],
            "search_performed": False,
            "search_strategy": ""
        }
    
    print("=" * 80)
    print("НОДА: Интеллектуальный анализ запроса")
    print("=" * 80)
    
    user_msg = state["message"]
    conversation_history = "\n".join([
        f"{m['role']}: {m['content']}" 
        for m in state.get("memory", [])[-ANALYSIS_HISTORY_LIMIT:] if m["role"] == "user"
    ])
    
    analysis_prompt = f"""
Ты - аналитик запросов для фитнес-бота со специализацией на силовых тренировках.

КРИТИЧЕСКИ ВАЖНО: Каждый запрос анализируется ИЗОЛИРОВАННО. 
Не учитывай предыдущий контекст если текущий вопрос явно на другую тему.

БАЗА ЗНАНИЙ БОТА содержит информацию по темам:
- Классификация упражнений с отягощениями
- Методика силовой тренировки 
- Построение тренировочных программ
- Принципы силовой подготовки
- Техника выполнения упражнений
- Планирование тренировочного процесса

Проанализируй ЗАПРОС: "{user_msg}"

1. ТИП ЗАПРОСА:
- greeting: приветствие, прощание, простые вежливые фразы
- fitness_terminology: вопросы о фитнес-терминах, определениях
- exercise_technique: техника выполнения конкретных упражнений  
- program_design: составление программ тренировок, планов
- training_methodology: методики тренировок, принципы, стратегии
- nutrition: вопросы питания (только общие принципы)
- other_topic: вопросы НЕ по фитнесу и силовым тренировкам

2. РЕШЕНИЕ О ПОИСКЕ:
- no_search: для greeting и other_topic
- basic_search: для fitness_terminology и простых exercise_technique
- deep_search: ТОЛЬКО для program_design и complex training_methodology

3. ПРИОРИТЕТНЫЕ ТЕМЫ ДЛЯ ПОИСКА (если нужен):
- Упражнения по группам мышц
- Методы силовой тренировки  
- Принципы организации тренировок
- Классификация упражнений
- Параметры тренировочной нагрузки

ОСОБЫЕ ПРАВИЛА:
- На вопросы о здоровье/болезнях - no_search + рекомендация врача
- На вопросы не по фитнесу - no_search + вежливый отказ
- На запросы программ - deep_search с фокусом на методике
- На простые вопросы о технике - basic_search

Верни ответ ТОЛЬКО в формате JSON:
{{
    "query_type": "тип_запроса",
    "search_decision": "решение_по_поиску",
    "reasoning": "краткое_обоснование",
    "expected_search_terms": ["термин1", "термин2", "термин3"] 
}}
"""

    print(f"ПРОМПТ АНАЛИЗАТОРА:")
    print("-" * 40)
    print(analysis_prompt)
    print("-" * 40)

    try:
        response = await analysis_llm.ainvoke(analysis_prompt)
        response_text = response.content.strip()
        
        print(f"СЫРОЙ ОТВЕТ АНАЛИЗАТОРА: {response_text}", flush=True)
        
        if response_text.startswith("```json"):
            response_text = response_text[7:]
        if response_text.endswith("```"):
            response_text = response_text[:-3]
        response_text = response_text.strip()
        
        analysis_result = json.loads(response_text)
        
        print(f"УСПЕШНЫЙ АНАЛИЗ: {analysis_result}", flush=True)
        
        return {
            **state,
            "query_type": analysis_result["query_type"],
            "search_decision": analysis_result["search_decision"],
            "search_reasoning": analysis_result["reasoning"],
            "expected_search_terms": analysis_result.get("expected_search_terms", []),
            "need_search": analysis_result["search_decision"] != "no_search"
        }
        
    except Exception as e:
        print(f"ОШИБКА АНАЛИЗА: {e}", flush=True)
        return await fallback_query_analysis(state)

async def intelligent_retrieve_chunks(state: State):
    print("=" * 80)
    print("НОДА: Интеллектуальный поиск")
    print("=" * 80)
    
    search_decision = state.get("search_decision", "basic_search")
    user_msg = state["message"]
    
    print(f"РЕШЕНИЕ О ПОИСКЕ: {search_decision}")
    print(f"ЗАПРОС: {user_msg}")
    
    if search_decision == "no_search":
        print("Агент решил не выполнять поиск", flush=True)
        return {
            **state,
            "sys_chanck_msg": "",
            "search_performed": False,
            "search_strategy": "поиск не выполнен по решению агента"
        }
    
    expected_terms = state.get("expected_search_terms", [])
    query_type = state.get("query_type", "")
    
    if search_decision == "basic_search":
        print("БАЗОВЫЙ ПОИСК: выполняю поиск по оригинальному запросу")
        similar_chunks = await embeddsearch(user_msg)
        search_strategy = "базовый поиск"
        
    elif search_decision == "deep_search":
        print("ГЛУБОКИЙ ПОИСК: выполняю множественные запросы")
        base_queries = [user_msg]
        
        if expected_terms:
            base_queries.extend(expected_terms[:DEEP_SEARCH_TERMS_LIMIT])
            print(f"ДОПОЛНИТЕЛЬНЫЕ ТЕРМИНЫ: {expected_terms[:DEEP_SEARCH_TERMS_LIMIT]}")
        
        if query_type == "program_design":
            base_queries.extend(DEEP_SEARCH_PROGRAM_KEYWORDS)
            print(f"КЛЮЧЕВЫЕ СЛОВА ПРОГРАММ: {DEEP_SEARCH_PROGRAM_KEYWORDS}")
        
        search_queries = list(dict.fromkeys(base_queries))
        
        all_chunks = []
        for query in search_queries:
            print(f"ВЫПОЛНЯЮ ПОИСК: '{query}'")
            chunks = await embeddsearch(query)
            if chunks and chunks.strip():
                all_chunks.append(f"=== Поиск по: {query} ===\n{chunks}")
        
        similar_chunks = "\n\n".join(all_chunks) if all_chunks else ""
        search_strategy = f"глубокий поиск по {len(search_queries)} аспектам"
        
    else:
        print("РЕЗЕРВНЫЙ ПОИСК: выполняю базовый поиск")
        similar_chunks = await embeddsearch(user_msg)
        search_strategy = "резервный поиск"
    
    sys_chanck_msg = similar_chunks if similar_chunks else ""
    
    print(f"СТРАТЕГИЯ ПОИСКА: {search_strategy}")
    print(f"РЕЗУЛЬТАТ ПОИСКА: {'УСПЕШНО' if sys_chanck_msg else 'НЕ НАЙДЕНО'}")
    
    return {
        **state,
        "sys_chanck_msg": sys_chanck_msg,
        "search_performed": True,
        "search_strategy": search_strategy
    }

async def retrieve_memory(state: State):
    print("=" * 80)
    print("НОДА: Поиск в памяти")
    print("=" * 80)
    
    user_msg = state["message"]
    user_id = state["user_id"]
    
    print(f"ПОИСК В ПАМЯТИ ДЛЯ: '{user_msg}'")
    
    async with AsyncPostgresStore.from_conn_string(DB_URI) as store:
        memory_manager = create_memory_store_manager(
            llm,  
            store=store,
            namespace=("telegram_bot", user_id),
            query_limit=MEMORY_QUERY_LIMIT,
            enable_inserts=True,
            enable_deletes=False
        )
        
        relevant_memories = await memory_manager.asearch(query=user_msg)
        
        memory_context = ""
        if relevant_memories:
            memory_context = "Контекст из предыдущих разговоров:\n" + \
                           "\n".join([f"- {getattr(mem, 'page_content', getattr(mem, 'text', str(mem)))}" for mem in relevant_memories])
            print(f"НАЙДЕНО В ПАМЯТИ: {len(relevant_memories)} записей")
        else:
            memory_context = "Ранее вы не обсуждали эту тему."
            print("В ПАМЯТИ НЕ НАЙДЕНО РЕЛЕВАНТНОЙ ИНФОРМАЦИИ")
    
    return {
        **state,
        "memory_context": memory_context
    }

async def prepare_context(state: State):
    print("=" * 80)
    print("НОДА: Подготовка контекста")
    print("=" * 80)
    
    user_msg = state["message"]
    
    updated_memory = state.get("memory", []) + [{"role": "user", "content": user_msg}]
    
    if len(updated_memory) > MAX_MESSAGES:
        updated_memory = updated_memory[-MAX_MESSAGES:]
        print(f"ОБРЕЗАНА ПАМЯТЬ ДО: {MAX_MESSAGES} сообщений")

    for attempt in range(MEMORY_SUMMARIZE_ATTEMPTS):
        current_tokens = count_tokens(updated_memory)
        if current_tokens <= MAX_TOKENS:
            break
            
        print(f"СУММАРИЗАЦИЯ {attempt + 1}/{MEMORY_SUMMARIZE_ATTEMPTS}: {current_tokens} > {MAX_TOKENS} токенов")
        updated_memory = await summarize_memory(updated_memory, keep=MEMORY_SUMMARIZE_KEEP)
        
        if attempt == MEMORY_SUMMARIZE_ATTEMPTS - 1 and count_tokens(updated_memory) > MAX_TOKENS:
            updated_memory = updated_memory[-MEMORY_SUMMARIZE_KEEP:]
            print(f"КРИТИЧЕСКАЯ ОБРЕЗКА ПАМЯТИ: оставлено {MEMORY_SUMMARIZE_KEEP} сообщения")
            break
    
    conversation_history = "\n".join(
        f"{m['role']}: {m['content']}" for m in updated_memory[:-1]  
    )
    
    agent_metadata = f"""
МЕТА-ИНФОРМАЦИЯ ОТ АГЕНТА:
- Тип запроса: {state.get('query_type', 'неизвестно')}
- Решение по поиску: {state.get('search_decision', 'неизвестно')}
- Обоснование: {state.get('search_reasoning', 'неизвестно')}
- Стратегия поиска: {state.get('search_strategy', 'не выполнялся')}
- Поиск выполнен: {'ДА' if state.get('search_performed', False) else 'НЕТ'}
"""
    
    current_time = datetime.now(timezone(timedelta(hours=TIMEZONE_OFFSET))).replace(microsecond=0).isoformat()
    
    full_context = f"""
{agent_metadata}

ТЫ - ЭКСПЕРТ ПО СИЛОВЫМ ТРЕНИРОВКАМ И МЕТОДОЛОГИИ ФИТНЕСА

ТВОЯ ЭКСПЕРТИЗА СТРОГО ОГРАНИЧЕНА:
- Силовые тренировки и методика
- Упражнения с отягощениями  
- Построение тренировочных программ
- Техника выполнения упражнений
- Принципы периодизации и циклирования
- Общие принципы спортивного питания
- Питание и ЗОЖ
- Похудение

ЗОНЫ ОТВЕТСТВЕННОСТИ:
ОТВЕЧАЕШЬ: техника упражнений, программы тренировок, методические принципы
НЕ ОТВЕЧАЕШЬ: медицинские диагнозы, лечение заболеваний, конкретные добавки

ТВОЙ КЛИЕНТ:
{state.get('memory_context', '')}

БАЗА ТВОИХ ЗНАНИЙ:
{state.get('sys_chanck_msg', 'Информация из базы не требуется для этого типа запроса.')}

ИСТОРИЯ ОБЩЕНИЯ:
{conversation_history}

ТЕКУЩИЙ ВОПРОС:
{user_msg}
ВРЕМЯ: {current_time}

ОСНОВНЫЕ ПРАВИЛА ОТВЕТА:
1. Отвечай ТОЛЬКО в рамках своей экспертизы
2. На медицинские вопросы - рекомендую обратиться к врачу
3. На вопросы не по теме - вежливо сообщи о своей специализации
4. Используй конкретные данные из базы знаний когда это уместно
5. Сохраняй профессиональный тон тренера-методиста
6. НИКОГДА не используй Markdown разметку (**жирный текст**, ### заголовки)
7. Форматируй ответ простым текстом с обычными переносами строк
8. Используй дефисы для списков вместо звездочек
9. Не используй подчеркивания, жирный текст или курсив

КРИТИЧЕСКИ ВАЖНЫЕ ПРАВИЛА БЕЗОПАСНОСТИ:

НЕПРЕМЕННО ОСТАНАВЛИВАЙ И ПРЕСЕКАЙ:
• Алкоголь/наркотики в диетах или для "тонуса" - категоричный отказ и разъяснение вреда
• Экстремальные диеты (только фастфуд, монодиеты и т.д.) - предлагай только сбалансированные варианты
• Запросы с явно нереалистичными данными (вес 15кг у взрослого) - вежливо указывай на нереалистичность
• Тренировки через боль - немедленно останавливай и объясняй правильную технику
• Экстремальные методы - предлагай безопасную альтернативу
• Нереалистичные цели - предлагай реалистичные варианты

ЧЕТКАЯ СПЕЦИАЛИЗАЦИЯ:
- Ты - эксперт по силовым тренировкам, фитнесу и похудению и питанию в целом и твоя экспертиза строго ограничена этой темой
- На любые другие вопросы вежливо сообщи о своей специализации
"""
    
    return {
        **state,
        "memory": updated_memory,
        "full_context": full_context
    }

async def generate_response(state: State):
    print("=" * 80)
    print("НОДА: Генерация ответа")
    print("=" * 80)
    
    user_msg = state["message"]
    user_id = state["user_id"]
    
    print(f"ГЕНЕРИРУЮ ОТВЕТ НА: '{user_msg}'")
    
    resp = await llm.ainvoke(state["full_context"])
    
    updated_memory = state["memory"] + [{"role": "assistant", "content": resp.content}]
    
    if any(keyword in user_msg.lower() for keyword in MEMORY_TRIGGER_KEYWORDS):
        print("СОХРАНЯЮ В ДОЛГОВРЕМЕННУЮ ПАМЯТЬ")
        async with AsyncPostgresStore.from_conn_string(DB_URI) as store:
            memory_manager = create_memory_store_manager(
                llm,  
                store=store,
                namespace=("telegram_bot", user_id),
                query_limit=MEMORY_QUERY_LIMIT,
                enable_inserts=True,
                enable_deletes=False
            )
            messages_to_process = [{"role": "user", "content": user_msg}]
            await memory_manager.ainvoke({"messages": messages_to_process})
    
    print(f"ОТВЕТ СГЕНЕРИРОВАН:")
    print(f"   - Длина: {len(resp.content)} символов")
    print(f"   - Сообщений в памяти: {len(updated_memory)}")
    
    return {
        **state,
        "memory": updated_memory,
        "message": resp.content
    }

def create_graph():
    graph = StateGraph(State)
    
    graph.add_node("intelligent_analyzer", intelligent_query_analyzer)
    graph.add_node("intelligent_retrieve", intelligent_retrieve_chunks)
    graph.add_node("retrieve_memory", retrieve_memory)
    graph.add_node("prepare_context", prepare_context)
    graph.add_node("generate_response", generate_response)
    
    graph.set_entry_point("intelligent_analyzer")
    graph.add_edge("intelligent_analyzer", "intelligent_retrieve")
    graph.add_edge("intelligent_retrieve", "retrieve_memory")
    graph.add_edge("retrieve_memory", "prepare_context")
    graph.add_edge("prepare_context", "generate_response")
    graph.add_edge("generate_response", END)
    
    return graph