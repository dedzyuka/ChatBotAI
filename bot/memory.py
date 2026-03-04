from typing import List, Dict
from .config import llm, MAX_MESSAGES, MAX_TOKENS, enc, MEMORY_SUMMARIZE_KEEP

async def summarize_memory(memory: List[dict], keep: int = MEMORY_SUMMARIZE_KEEP) -> List[dict]:
    if len(memory) <= keep:
        return memory
    
    print(f"ВЫПОЛНЯЮ СУММАРИЗАЦИЮ ПАМЯТИ: {len(memory)} -> {keep} сообщений")
    
    old_messages = memory[:-keep]
    summary_prompt = "Сделай краткое резюме этих сообщений:\n" + \
                     "\n".join(m["content"] for m in old_messages)
    
    resp = await llm.ainvoke(summary_prompt)
    summarized = [{"role": "assistant", "content": resp.content}]
    
    return summarized + memory[-keep:]

def count_tokens(memory: List[dict]) -> int:
    total_tokens = sum(len(enc.encode(m["content"])) for m in memory)
    return total_tokens