import asyncio
import os
import sys
import shutil
import chromadb

sys.path.append(os.getcwd())


def print_status(step: str, ok: bool, detail: str = ""):
    icon = "✅" if ok else "❌"
    print(f"{icon} {step:<30} | {detail}")


async def run_diagnostics():
    print("\n🔍 Запуск проверки готовности системы к демо...\n")
    all_ok = True

    ffmpeg_path = shutil.which("ffmpeg")
    print_status("FFmpeg в системе", bool(ffmpeg_path), ffmpeg_path or "НЕ НАЙДЕН!")
    if not ffmpeg_path:
        all_ok = False

    llm_key = os.getenv("LLM_API_KEY", "")
    hf_token = os.getenv("HF_API_TOKEN", "")
    print_status("Ключ LLM_API_KEY", len(llm_key) > 5, "Задан" if len(llm_key) > 5 else "ПУСТОЙ!")
    print_status("Ключ HF_API_TOKEN", len(hf_token) > 5, "Задан" if len(hf_token) > 5 else "ПУСТОЙ (будет фолбэк)")
    if len(llm_key) <= 5:
        all_ok = False

    try:
        client = chromadb.PersistentClient(path="data/processed/chroma_db")
        col = client.get_collection(name="university_discipline")
        count = col.count()
        ok_db = count > 0
        print_status("ChromaDB (лекции ВУЗа)", ok_db, f"Фрагментов в базе: {count}")
        if not ok_db:
            all_ok = False
    except Exception as e:
        print_status("ChromaDB (лекции ВУЗа)", False, f"Ошибка: {e}")
        all_ok = False

    try:
        from faster_whisper import WhisperModel
        _ = WhisperModel("small", device="cpu", compute_type="int8")
        print_status("Faster-Whisper (ASR)", True, "Модель загружена успешно")
    except Exception as e:
        print_status("Faster-Whisper (ASR)", False, f"Ошибка загрузки: {e}")
        all_ok = False

    print("\n" + "=" * 65)
    print("🚀 ПРОВЕРКА ЗАВЕРШЕНА!" if all_ok else "⚠️ ИСПРАВЬТЕ ОШИБКИ ДО НАЧАЛА ДЕМО.")
    print("=" * 65 + "\n")


if __name__ == "__main__":
    asyncio.run(run_diagnostics())
