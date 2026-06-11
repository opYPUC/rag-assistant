
import tkinter as tk
from tkinter import filedialog, scrolledtext, messagebox, ttk
import threading
import os
import shutil
import time

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, OllamaLLM
from langchain_chroma import Chroma
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

EMBED_MODEL = "nomic-embed-text"
CHAT_MODEL  = "llama3.2"
CHROMA_DIR  = "./chroma_db"


PROMPT_TEMPLATE = """Ты — помощник, который отвечает на вопросы ТОЛЬКО по предоставленному тексту.
Если ответа в тексте нет — честно скажи об этом.
Отвечай на том же языке, на котором задан вопрос.

Контекст из документа:
{context}

Вопрос: {question}

Ответ:"""


def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


class RAGApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("RAG · Вопросы по документу")
        self.geometry("860x680")
        self.configure(bg="#1a1a2e")
        self.resizable(True, True)

        self.rag_chain = None
        self.loaded_file = tk.StringVar(value="Файл не загружен")
        self._build_ui()

    def _build_ui(self):
        BG     = "#1a1a2e"
        PANEL  = "#16213e"
        ACCENT = "#e94560"
        TEXT   = "#eaeaea"
        MUTED  = "#8892a4"
        INPUT  = "#0f3460"

        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure("TProgressbar",
                        troughcolor=PANEL, background=ACCENT,
                        thickness=4, borderwidth=0)

        hdr = tk.Frame(self, bg=BG, pady=18)
        hdr.pack(fill="x", padx=24)
        tk.Label(hdr, text="RAG Assistant", font=("Segoe UI", 22, "bold"),
                 bg=BG, fg=TEXT).pack(side="left")
        tk.Label(hdr, text="powered by Furis=)",
                 font=("Segoe UI", 11), bg=BG, fg=MUTED).pack(side="left", padx=12)

        fb = tk.Frame(self, bg=PANEL, pady=12, padx=16)
        fb.pack(fill="x", padx=24, pady=(0, 14))
        tk.Label(fb, text="Документ:", font=("Segoe UI", 10),
                 bg=PANEL, fg=MUTED).pack(side="left")
        tk.Label(fb, textvariable=self.loaded_file,
                 font=("Segoe UI", 10, "bold"),
                 bg=PANEL, fg=TEXT, width=48, anchor="w").pack(side="left", padx=8)
        tk.Button(fb, text="Загрузить PDF / TXT",
                  command=self._load_file,
                  bg=ACCENT, fg="white", relief="flat",
                  font=("Segoe UI", 10, "bold"),
                  padx=14, pady=5, cursor="hand2",
                  activebackground="#c73652", activeforeground="white"
                  ).pack(side="right")

        self.progress = ttk.Progressbar(self, mode="indeterminate", style="TProgressbar")
        self.progress.pack(fill="x", padx=24, pady=(0, 4))

        self.status_var = tk.StringVar(value="Загрузите документ для начала работы")
        tk.Label(self, textvariable=self.status_var,
                 font=("Segoe UI", 9), bg=BG, fg=MUTED).pack(anchor="w", padx=26)

        chat_frame = tk.Frame(self, bg=BG)
        chat_frame.pack(fill="both", expand=True, padx=24, pady=10)

        self.chat_box = scrolledtext.ScrolledText(
            chat_frame, wrap="word",
            bg=PANEL, fg=TEXT, insertbackground=TEXT,
            font=("Consolas", 11), relief="flat",
            padx=14, pady=12, state="disabled",
            selectbackground=ACCENT
        )
        self.chat_box.pack(fill="both", expand=True)

        self.chat_box.tag_config("you",   foreground=ACCENT,    font=("Consolas", 11, "bold"))
        self.chat_box.tag_config("bot",   foreground="#4cc9f0", font=("Consolas", 11, "bold"))
        self.chat_box.tag_config("msg",   foreground=TEXT,      font=("Consolas", 11))
        self.chat_box.tag_config("error", foreground="#ff6b6b", font=("Consolas", 11))
        self.chat_box.tag_config("sep",   foreground="#2d3561")

        inp = tk.Frame(self, bg=BG, pady=12)
        inp.pack(fill="x", padx=24)

        self.question_entry = tk.Entry(
            inp, bg=INPUT, fg=TEXT, insertbackground=TEXT,
            font=("Segoe UI", 12), relief="flat",
            highlightthickness=1, highlightbackground="#2d3561",
            highlightcolor=ACCENT
        )
        self.question_entry.pack(side="left", fill="x", expand=True, ipady=8, padx=(0, 10))
        self.question_entry.bind("<Return>", lambda e: self._ask())

        self.ask_btn = tk.Button(
            inp, text="Спросить →",
            command=self._ask,
            bg=ACCENT, fg="white", relief="flat",
            font=("Segoe UI", 11, "bold"),
            padx=18, pady=8, cursor="hand2",
            state="disabled",
            activebackground="#c73652", activeforeground="white"
        )
        self.ask_btn.pack(side="right")

        tk.Button(
            inp, text="✕ Очистить",
            command=self._clear_chat,
            bg="#2d3561", fg=MUTED, relief="flat",
            font=("Segoe UI", 10),
            padx=10, pady=8, cursor="hand2",
            activebackground="#3a4480", activeforeground=TEXT
        ).pack(side="right", padx=(0, 8))

    def _load_file(self):
        path = filedialog.askopenfilename(
            filetypes=[("Документы", "*.pdf *.txt"), ("PDF", "*.pdf"), ("Text", "*.txt")]
        )
        if not path:
            return
        self.loaded_file.set(os.path.basename(path))
        self._set_status("Индексирую документ…", busy=True)
        self.ask_btn.config(state="disabled")
        threading.Thread(target=self._index_file, args=(path,), daemon=True).start()

    def _index_file(self, path: str):
        try:
            if os.path.exists(CHROMA_DIR):
                shutil.rmtree(CHROMA_DIR)

            self._set_status("Читаю файл…", busy=True)
            loader = PyPDFLoader(path) if path.lower().endswith(".pdf") else TextLoader(path, encoding="utf-8")
            docs = loader.load()

            self._set_status("Нарезаю на чанки…", busy=True)
            splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
            chunks = splitter.split_documents(docs)

            self._set_status(f"Создаю эмбеддинги ({len(chunks)} чанков)…", busy=True)
            embeddings = OllamaEmbeddings(model=EMBED_MODEL)
            vectorstore = Chroma.from_documents(chunks, embeddings, persist_directory=CHROMA_DIR)
            retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

            llm = OllamaLLM(model=CHAT_MODEL, temperature=0.1)
            prompt = PromptTemplate(
                input_variables=["context", "question"],
                template=PROMPT_TEMPLATE
            )

            self.rag_chain = (
                {"context": retriever | format_docs, "question": RunnablePassthrough()}
                | prompt
                | llm
                | StrOutputParser()
            )

            n_pages = len(docs)
            self._set_status(f"Готово! {n_pages} стр. / {len(chunks)} чанков", busy=False)
            self.ask_btn.config(state="normal")
            self._append("msg", f"📄 Готово: {n_pages} стр., {len(chunks)} чанков. Задавай вопросы!\n")
        except Exception as e:
            self._set_status(f"Ошибка: {e}", busy=False)
            self._append("error", f"Ошибка при загрузке: {e}\n")

    def _ask(self):
        q = self.question_entry.get().strip()
        if not q:
            return
        if not self.rag_chain:
            messagebox.showwarning("Нет документа", "Сначала загрузи документ.")
            return
        self._append("you", f"Вы: {q}\n")
        self.question_entry.delete(0, "end")
        self.ask_btn.config(state="disabled")
        self._set_status("Думаю…", busy=True)
        threading.Thread(target=self._run_qa, args=(q,), daemon=True).start()

    def _run_qa(self, question: str):
        try:
            t0 = time.time()
            answer = self.rag_chain.invoke(question)
            elapsed = time.time() - t0
            self._append("bot", f"Ассистент ({elapsed:.1f}с): {answer}\n\n")
            self._set_status("Готов к следующему вопросу", busy=False)
        except Exception as e:
            self._append("error", f"Ошибка: {e}\n")
            self._set_status(f"Ошибка: {e}", busy=False)
        finally:
            self.ask_btn.config(state="normal")

    def _append(self, role: str, text: str):
        self.chat_box.config(state="normal")
        tag = {"you": "you", "bot": "bot", "error": "error"}.get(role, "msg")
        self.chat_box.insert("end", text, tag)
        self.chat_box.insert("end", "─" * 72 + "\n", "sep")
        self.chat_box.config(state="disabled")
        self.chat_box.see("end")

    def _clear_chat(self):
        self.chat_box.config(state="normal")
        self.chat_box.delete("1.0", "end")
        self.chat_box.config(state="disabled")

    def _set_status(self, msg: str, busy: bool = False):
        self.status_var.set(msg)
        if busy:
            self.progress.start(12)
        else:
            self.progress.stop()
        self.update_idletasks()


if __name__ == "__main__":
    app = RAGApp()
    app.mainloop()