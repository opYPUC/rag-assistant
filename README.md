# RAG Assistant 

Локальное приложение для общения с документами. Загружаешь PDF или TXT — задаёшь вопросы — получаешь ответы. Всё работает локально через Ollama, никаких облаков и API-ключей.

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![Ollama](https://img.shields.io/badge/Ollama-local-green)
![LangChain](https://img.shields.io/badge/LangChain-LCEL-orange)

## Как это работает

Текст документа разбивается на чанки → превращается в векторные эмбеддинги → сохраняется в ChromaDB. При вопросе находятся самые релевантные куски и передаются в языковую модель.

## Установка

**1. Установи Ollama**

Скачай с [ollama.com](https://ollama.com/download) и запусти.

**2. Скачай модели**

```bash
ollama pull llama3.2
ollama pull nomic-embed-text
```

**3. Установи зависимости**

```bash
pip install langchain langchain-ollama langchain-chroma langchain-community langchain-text-splitters langchain-core chromadb pypdf
```

**4. Запусти**

```bash
python rag_app.py
```

## Использование

1. Нажми **"Загрузить PDF / TXT"** и выбери документ
2. Подожди пока проиндексируется (прогресс-бар внизу)
3. Задавай вопросы в поле внизу

## Стек

- **UI** — Tkinter
- **LLM** — Ollama (llama3.2)
- **Эмбеддинги** — nomic-embed-text
- **Векторная БД** — ChromaDB
- **Оркестрация** — LangChain LCEL
