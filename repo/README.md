# On-device Curriculum QA Assistant

A question-answering assistant that runs **fully on your own laptop** —
no paid API, no cloud model, no data leaves the machine. Built by
Pavan Gowda K for the Reducate.ai / Planto.ai AI and Data Science Intern
selection assignment (December 2026).

## What it does

- Answers questions over one public document of 49 pages: the
  **B.Tech Artificial Intelligence and Data Science Curriculum & Syllabi,
  Regulation 2022 (2022–2026 batch), Sri Krishna College of Engineering
  and Technology** — included in `data/`, originally downloaded from the
  college's public website
  (skcet.ac.in/wp-content/uploads/2025/07/AI_and_DS_Batch_22-26_Curriculum_and_Syllabus.pdf).
- Uses an open-source small language model under 4B parameters:
  **Qwen2.5-0.5B-Instruct** (0.5B, Apache 2.0), GGUF Q4_K_M quantisation,
  run locally on CPU through llama.cpp (`llama-cpp-python`).
- Retrieval: the PDF is split into overlapping chunks that keep their
  page numbers; TF-IDF (scikit-learn) finds the most relevant passages.
- The command-line interface prints only the answer. Source passages and
  retrieval details remain available in evaluation output.
- If retrieval confidence is too low, or the model cannot ground the
  answer, it refuses: *"I could not find this in the document."*
- **Fallback:** if the model file has not been downloaded, the assistant
  uses extractive mode and returns the best-matching sentences from the
  retrieved passages.

## Run it (under 10 minutes)

From the repository directory, use the commands for your shell.

**Windows PowerShell**

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install pypdf scikit-learn numpy
.\.venv\Scripts\python.exe -m pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
.\.venv\Scripts\python.exe download_model.py
.\.venv\Scripts\python.exe assistant.py "In which semester is Machine Learning (22AD502) taught?"
.\.venv\Scripts\python.exe assistant.py
.\.venv\Scripts\python.exe assistant.py --no-llm "What is the vision of the department?"
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install pypdf scikit-learn numpy
python -m pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
python download_model.py
python assistant.py "In which semester is Machine Learning (22AD502) taught?"
python assistant.py
python assistant.py --no-llm "What is the vision of the department?"
```

Requirements: Python 3.10+, about 1 GB free disk, 2 GB free RAM.
CPU only; no GPU, no API key. After the one-time model download,
everything works offline.

Example (real output, trimmed):

```
I could not find this in the document.
```

Response times in the evaluation were measured on a throttled shared
CPU (about 1.5 cores); a normal laptop CPU is faster.

## Evaluation

`questions.json` holds 25 test questions written for this assignment
(10 easy, 10 hard, 5 whose answer is not in the document).
`evaluate.py` runs them and writes a CSV with expected answers,
assistant answers, scores, source pages, response times and peak memory:

```bash
python evaluate.py --out ../evaluation_results.csv
python evaluate.py --no-llm --out ../evaluation_extractive.csv
```

Scoring is transparent and reproducible (see the docstring in
`evaluate.py`). Results, the before/after prompt change, and the three
worst failures are analysed in `../evaluation.md` in the submission
folder.

## Files

| File | Purpose |
|---|---|
| `assistant.py` | Ingestion, chunking, TF-IDF retrieval, local LLM + extractive fallback, CLI |
| `evaluate.py` | 25-question evaluation runner and scorer |
| `questions.json` | The 25 test questions with expected answers |
| `download_model.py` | One-time model download from Hugging Face |
| `data/skcet_ai_ds_curriculum_2022-26.pdf` | The public 49-page document |
| `requirements.txt` | Dependencies |

## Honest limitations

- A 0.5B model misreads dense tables (credits, course codes) more often
  than a larger model would; the evaluation sheet shows exactly where.
- TF-IDF retrieval is keyword-based; paraphrased questions can miss.
  Embeddings retrieval is the obvious next step.
- AI assistance disclosure: an AI assistant (Muse) helped write and
  debug this code and draft the accompanying notes. All reported numbers
  come from real runs of this code.
