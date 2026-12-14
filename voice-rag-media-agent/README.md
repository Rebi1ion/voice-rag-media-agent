# 🎙️ Voice-to-Media RAG Agent (LecturaViz)

Веб-сервис для мгновенной визуализации учебных материалов ВУЗа по голосовому запросу. Система захватывает аудиопоток с микрофона в браузере в реальном времени, распознаёт речь, находит релевантный контекст в RAG-хранилище конкретной учебной дисциплины и с помощью ИИ-агента генерирует иллюстрацию или видеофрагмент с привязкой к источнику.

## 🚀 Быстрый старт (Docker + HTTPS)

1. Настройте переменные окружения:
```bash
cp .env.example .env
```
2. Сгенерируйте локальный SSL-сертификат:
```bash
mkdir -p nginx/certs
openssl req -x509 -nodes -days 30 -newkey rsa:2048 \
  -keyout nginx/certs/selfsigned.key \
  -out nginx/certs/selfsigned.crt \
  -subj "/CN=hackathon.local"
```
3. Положите PDF-лекции в `data/raw_lectures/` и проиндексируйте их:
```bash
docker-compose run --rm backend python -m ai_pipeline.rag.ingest
```
4. Запустите все сервисы:
```bash
docker-compose up --build -d
```
Откройте в браузере `https://localhost`.
