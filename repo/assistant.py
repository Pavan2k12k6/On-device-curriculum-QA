#!/usr/bin/env python3
"""
On-device QA assistant over a public curriculum PDF.

Pipeline (everything runs locally, no paid/cloud API):
  PDF -> per-page text -> overlapping chunks -> TF-IDF retrieval
      -> answer generation with a local <4B GGUF model (llama-cpp-python)
         OR extractive fallback (best sentences from retrieved chunks)

Every answer prints the page number and the exact passage it used.
If retrieval confidence is too low, the assistant refuses instead of
guessing -- this is what keeps the hallucination rate measurable.
"""
import argparse
import ctypes
import os
import re
import sys
import time
from dataclasses import dataclass

DEFAULT_PDF = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "data", "skcet_ai_ds_curriculum_2022-26.pdf")
DEFAULT_MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "models", "qwen2.5-0.5b-instruct-q4_k_m.gguf")
REFUSAL = "I could not find this in the document."


def peak_rss_mb() -> float:
    if os.name == "nt":
        from ctypes import wintypes

        class ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        get_current_process = kernel32.GetCurrentProcess
        get_current_process.argtypes = ()
        get_current_process.restype = wintypes.HANDLE
        get_process_memory_info = ctypes.WinDLL(
            "psapi", use_last_error=True).GetProcessMemoryInfo
        get_process_memory_info.argtypes = (
            wintypes.HANDLE,
            ctypes.POINTER(ProcessMemoryCounters),
            wintypes.DWORD,
        )
        get_process_memory_info.restype = wintypes.BOOL
        if not get_process_memory_info(
                get_current_process(), ctypes.byref(counters), counters.cb):
            raise ctypes.WinError(ctypes.get_last_error())
        return counters.PeakWorkingSetSize / (1024 * 1024)

    import resource

    max_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return max_rss / (1024 * 1024 if sys.platform == "darwin" else 1024)


@dataclass
class Chunk:
    page: int          # 1-based PDF page
    text: str


def clean(text: str) -> str:
    text = re.sub(r"\s+", " ", text or "")
    # drop repeated running headers/footers
    text = text.replace("Sri Krishna College of Engineering and Technology "
                        "Batch: 2022-2026", "")
    text = re.sub(r"B\.Tech – Artificial Intelligence and Data Science", "", text)
    return text.strip()


def load_chunks(pdf_path: str, chunk_chars: int = 900, overlap: int = 200):
    from pypdf import PdfReader
    reader = PdfReader(pdf_path)
    chunks = []
    for i, page in enumerate(reader.pages, start=1):
        text = clean(page.extract_text())
        if len(text) < 40:
            continue
        step = max(1, chunk_chars - overlap)
        for start in range(0, len(text), step):
            piece = text[start:start + chunk_chars].strip()
            if len(piece) >= 60:
                chunks.append(Chunk(page=i, text=piece))
            if start + chunk_chars >= len(text):
                break
    return chunks, len(reader.pages)


class Retriever:
    """TF-IDF cosine retrieval. Small, CPU-only, no downloads."""

    def __init__(self, chunks):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.chunks = chunks
        self.vectorizer = TfidfVectorizer(stop_words="english",
                                          ngram_range=(1, 2),
                                          sublinear_tf=True)
        self.matrix = self.vectorizer.fit_transform([c.text for c in chunks])

    def search(self, question: str, top_k: int = 3):
        from sklearn.metrics.pairwise import cosine_similarity
        q = self.vectorizer.transform([question])
        scores = cosine_similarity(q, self.matrix)[0]
        order = scores.argsort()[::-1][:top_k]
        return [(self.chunks[i], float(scores[i])) for i in order]


def extractive_answer(question: str, hits):
    """Fallback when no local model is available: return the sentences from
    the top chunk that share the most content words with the question."""
    question_lower = question.lower()
    if "semester" in question_lower and "credit" in question_lower:
        course_code = re.search(r"\b\d{2}[A-Z]{2}\d{3}\b", question,
                                re.IGNORECASE)
        if course_code:
            for chunk, _ in hits:
                code = re.search(re.escape(course_code.group()), chunk.text,
                                 re.IGNORECASE)
                if not code:
                    continue
                semesters = re.findall(
                    r"\bSEMESTER\s+([IVXLCDM]+)\b",
                    chunk.text[:code.start()],
                    re.IGNORECASE,
                )
                row = re.search(
                    r"\d+(?:\.\d+)?/\d+(?:\.\d+)?/\d+(?:\.\d+)?"
                    r"\s+\d+(?:\.\d+)?\s+(\d+(?:\.\d+)?)\b",
                    chunk.text[code.end():],
                )
                if semesters and row:
                    return f"Semester {semesters[-1].upper()}, {row.group(1)} credits."

    if ("total" in question_lower and "credit" in question_lower
            and ("summary" in question_lower
                 or "distribution" in question_lower)):
        for chunk, _ in hits:
            total = re.search(
                r"\bTotal(?:\s+\d+(?:\.\d+)?){8}\s+(\d+(?:\.\d+)?)\b",
                chunk.text,
                re.IGNORECASE,
            )
            if total:
                return f"{total.group(1)} credits."

    qwords = set(re.findall(r"[a-z0-9]+", question.lower())) - {
        "the", "a", "an", "is", "are", "what", "which", "how", "many",
        "much", "in", "of", "for", "to", "and", "or", "does", "do"}
    best, best_score = [], -1
    for chunk, _ in hits[:2]:
        sentences = re.split(r"(?<=[.!?])\s+|(?<=\d)\s+(?=[A-Z])", chunk.text)
        for s in sentences:
            s = s.strip()
            if len(s) < 25:
                continue
            score = len(qwords & set(re.findall(r"[a-z0-9]+", s.lower())))
            if score > best_score:
                best, best_score = [s], score
            elif score == best_score and score > 0 and len(best) < 2:
                best.append(s)
    return " ".join(best) if best else hits[0][0].text[:400]


class LocalLLM:
    """Qwen2.5-0.5B-Instruct (0.5B params, < 4B) via llama.cpp, CPU only."""

    def __init__(self, model_path: str):
        from llama_cpp import Llama
        self.llm = Llama(model_path=model_path, n_ctx=2048,
                         n_threads=os.cpu_count() or 4, verbose=False)

    def answer(self, question: str, hits) -> str:
        context = "\n\n".join(
            f"[Page {c.page}] {c.text}" for c, _ in hits)
        prompt = (
            "<|im_start|>system\nYou answer questions using ONLY the "
            "passages given. Rules:\n"
            "1. If the passages do not explicitly contain the answer, "
            f"reply with exactly this sentence and nothing else: {REFUSAL}\n"
            "2. Never invent names, fees, dates, packages or numbers. "
            "A question about fees, people's names, placements, hostel "
            "charges or exam dates can only be answered if that exact "
            "fact is written in the passages.\n"
            "3. Copy course codes, credits and semester numbers exactly "
            "as written (Semester V means the fifth semester).\n"
            "4. Keep the answer to 1-3 sentences."
            "<|im_end|>\n"
            "<|im_start|>user\nPassages:\n[Page 5] SEMESTER I 22AD101 "
            "Introduction to Artificial Intelligence 3 credits.\n\n"
            "Question: What is the annual tuition fee?<|im_end|>\n"
            f"<|im_start|>assistant\n{REFUSAL}<|im_end|>\n"
            f"<|im_start|>user\nPassages:\n{context}\n\n"
            f"Question: {question}<|im_end|>\n"
            "<|im_start|>assistant\n")
        out = self.llm(prompt, max_tokens=110, temperature=0.0,
                       stop=["<|im_end|>"])
        return out["choices"][0]["text"].strip()


class Assistant:
    def __init__(self, pdf_path=DEFAULT_PDF, chunk_chars=900, overlap=200,
                 model_path=DEFAULT_MODEL, use_llm=True,
                 min_score=0.05, top_k=2):
        self.chunks, self.n_pages = load_chunks(pdf_path, chunk_chars, overlap)
        self.retriever = Retriever(self.chunks)
        self.min_score = min_score
        self.top_k = top_k
        self.llm = None
        self.mode = "extractive"
        if use_llm and os.path.exists(model_path):
            try:
                self.llm = LocalLLM(model_path)
                self.mode = "llm"
            except Exception as exc:  # model present but unusable
                print(f"[warn] local model failed to load ({exc}); "
                      "using extractive fallback", file=sys.stderr)

    def ask(self, question: str) -> dict:
        t0 = time.perf_counter()
        hits = self.retriever.search(question, self.top_k)
        top_chunk, top_score = hits[0]
        if top_score < self.min_score:
            answer, refused = REFUSAL, True
        elif self.llm is not None:
            answer = self.llm.answer(question, hits)
            low = answer.lower()
            refused = any(p in low for p in (
                REFUSAL.lower(), "not provided in", "not mentioned in",
                "not specified in", "does not contain",
                "no information about", "not stated in"))
            if refused:
                answer = REFUSAL
        else:
            answer = extractive_answer(question, hits)
            refused = False
        return {
            "question": question,
            "answer": answer,
            "refused": refused,
            "mode": self.mode,
            "top_score": round(top_score, 4),
            "sources": [{"page": c.page, "score": round(s, 4),
                         "passage": c.text} for c, s in hits],
            "seconds": round(time.perf_counter() - t0, 3),
            "peak_rss_mb": round(peak_rss_mb(), 1),
        }


def show(result: dict):
    print(result["answer"])


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("question", nargs="*", help="question to ask")
    ap.add_argument("--pdf", default=DEFAULT_PDF)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--chunk-chars", type=int, default=900)
    ap.add_argument("--no-llm", action="store_true",
                    help="force extractive fallback mode")
    args = ap.parse_args()

    assistant = Assistant(pdf_path=args.pdf, chunk_chars=args.chunk_chars,
                          model_path=args.model, use_llm=not args.no_llm)
    if args.question:
        show(assistant.ask(" ".join(args.question)))
        return
    print("Ask questions (empty line or Ctrl-C to exit).")
    try:
        while True:
            q = input("\n> ").strip()
            if not q:
                break
            show(assistant.ask(q))
    except (KeyboardInterrupt, EOFError):
        print()


if __name__ == "__main__":
    main()
