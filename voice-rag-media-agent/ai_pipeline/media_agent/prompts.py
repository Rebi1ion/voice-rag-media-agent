import json
import os
from openai import AsyncOpenAI

client = AsyncOpenAI(
    api_key=os.getenv("LLM_API_KEY", ""),
    base_url=os.getenv("LLM_BASE_URL", "https://api.openai.com/v1"),
)
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")

SYSTEM_PROMPT = '''Ты — ИИ-агент визуализации университетских лекций.
По вопросу студента и фрагменту конспекта составь:
1. Режим ("image" или "video").
2. Детальный промпт на АНГЛИЙСКОМ языке для генератора изображений (educational diagram, clean scientific illustration, high detail).
3. Краткий заголовок на русском (до 6 слов).

Отвечай СТРОГО в JSON:
{"media_type": "video", "image_prompt": "...", "title_ru": "..."}'''


async def build_visual_plan(user_query: str, lecture_context: str) -> dict:
    user_message = f"Вопрос: {user_query}\n\nКонтекст из лекции:\n{lecture_context[:1500]}"
    try:
        response = await client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
            temperature=0.3,
            response_format={"type": "json_object"},
        )
        return json.loads(response.choices[0].message.content)
    except Exception:
        return {
            "media_type": "video",
            "image_prompt": f"Clean scientific educational illustration explaining: {user_query}, infographic style, high clarity",
            "title_ru": user_query[:40],
        }
