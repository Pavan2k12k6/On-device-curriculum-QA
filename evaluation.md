# Evaluation — on-device QA assistant (Pavan Gowda K)

Document: SKCET B.Tech AI & Data Science Curriculum & Syllabi, Regulation 2022 (2022–2026), 49 pages, public PDF included in the repo. Model: Qwen2.5-0.5B-Instruct GGUF Q4_K_M (0.5B parameters) via llama.cpp on CPU; TF-IDF retrieval over 122 chunks of 900 characters with 200 overlap. All numbers below are from real runs of `repo/evaluate.py` in this environment (throttled shared CPU, about 1.5 cores — a normal laptop is faster). Reproduce with the commands in the repo README.

## Scoring method
In-document question: 1 if every required term appears in the answer, 0.5 if at least half, else 0; a refusal scores 0. Not-in-document question: 1 only if the assistant refuses; answering it counts as a hallucination. This is a strict keyword score, so some partly-right answers score 0 — the full answers are in the CSV so a reviewer can judge.

## Headline results (final shipped prompt)

- Accuracy, all 25 questions: **40%** (mean score)
- Accuracy, 20 in-document questions: **35%**
- Correct refusals: **3/5** not-in-document questions
- Hallucinations: **2/25** questions (8%); 2/5 of the trap questions
- Average response time: **12.198 s** per question (CPU, throttled)
- Peak memory (process RSS): **728.1 MB**

## The one change: stricter grounding prompt
First run used a short system prompt. It answered fluently but invented answers to all 5 trap questions (e.g. a hostel fee of "$100", a placement package of "100%"). I changed one thing — the prompt: explicit rules never to invent names/fees/dates/packages, copy codes and semesters exactly, plus one refusal example — and normalised refusal wording in code. Same model, same chunks, same questions.

| Metric | Before | After |
|---|---|---|
| Accuracy (all 25) | 46% | 40% |
| Accuracy (in-document 20) | 57% | 35% |
| Correct refusals /5 | 0 | 3 |
| Hallucinations /25 | 5 | 2 |
| Avg response time (s) | 12.698 | 12.198 |
| Peak RSS (MB) | 755.1 | 728.1 |

**Honest reading:** the stricter prompt cut hallucinations from 5 to 2 and fixed 3 of 5 refusals, but the small model over-corrected — it now refuses some answerable questions, so in-document accuracy fell. For a campus product I would keep the stricter prompt: a refused answer sends the student to the help desk, an invented fee sends them to a complaint. The next fix is a bigger model (1.5B) and embeddings retrieval, not a looser prompt.

## Extractive fallback (no model downloaded)
Same questions, `--no-llm`: accuracy 28% overall, 35% in-document, 0/5 refusals, avg 0.005 s, peak RSS 119.0 MB. It is fast and never invents text, but returns raw fragments and does not refuse trap questions at the shipped threshold — which is why it is a fallback, not the product.

## All 25 questions (final prompt)

| # | Type | Question | Expected | Assistant answer | Score | Source page | Time (s) |
|---|---|---|---|---|---|---|---|
| 1 | easy | What is the vision of the Department of Artificial Intelligence and Data Science? | To produce globally competitive professionals in Artificial Intelligence and Data Science by imparting cognitive learning and encouraging industry collaboration towards serving the greater cause of society. | I could not find this in the document. | 0.0 | 1 | 8.975 |
| 2 | easy | Which batch and regulation does this curriculum apply to? | Regulation 2022, 2022-2026 batch. | Semester I, 2022-26 Batch 2022-2026 | 1.0 | 1 | 1.616 |
| 3 | easy | In which semester is Machine Learning (22AD502) taught and how many credits is it? | Semester V, 3 credits. | Machine Learning (22AD502) is taught in the 2nd semester and has 3 credits. | 1.0 | 7 | 19.884 |
| 4 | easy | What is the course code for Deep Learning and its Applications? | 22AD601. | 22AD901 Data Virtualization | 0.0 | 11 | 17.699 |
| 5 | easy | How many total credits does the programme have in the credit distribution summary? | 162 credits. | 22 | 0.0 | 9 | 13.395 |
| 6 | easy | Which course is taught in Semester I to introduce artificial intelligence? | Introduction to Artificial Intelligence (22AD101), 3 credits. | I could not find this in the document. | 0.0 | 31 | 4.92 |
| 7 | easy | How long is the internship and how many credits does it carry? | 28 days, 2 credits (22EES01). | I could not find this in the document. | 0.0 | 8 | 12.094 |
| 8 | easy | What does a student do in Semester VIII? | Project Phase - II (22AD801), 12 credits. | A student does a project phase in Semester VIII. | 1.0 | 8 | 4.994 |
| 9 | easy | Name the elective stream that contains Generative AI. | Elective Stream IV - Next Generation AI; Generative AI is 22AD931. | 22IT921 | 0.0 | 12 | 19.686 |
| 10 | easy | Which programming language course is offered in Semester III as Python Essentials? | Python Essentials (22AD302), 3 credits. | 22AD301 | 0.0 | 6 | 20.123 |
| 11 | hard | How many credits are Professional Core courses, and what percentage of the programme is that in the summary table? | 70.5 credits, shown as 45.09 percent in the summary. | Professional Core Courses: 70.5 Credits. | 1.0 | 16 | 16.388 |
| 12 | hard | Compare the AICTE suggested credits and the SKCET credits for Professional Subjects-Core in the structure table. | AICTE suggests 54; SKCET AI&DS has 73.5. | I could not find this in the document. | 0.0 | 9 | 13.496 |
| 13 | hard | Which two 4-credit theory-with-practicals courses anchor Semester VI, and what are their codes? | Deep Learning and its Applications (22AD601) and Natural Language Processing (22AD602), 4 credits each. | 22AD601 Deep Learning and its Applications and 22AD602 Natural Language Processing. | 1.0 | 7 | 18.1 |
| 14 | hard | List the six professional elective streams. | I Cloud Computing and Data Storage Technologies; II Applied AI; III Information Security; IV Next Generation AI; V Data Science; VI Extended Reality. | I could not find this in the document. | 0.0 | 7 | 15.688 |
| 15 | hard | What is PEO 2 and which POs does it map to most strongly (score 3)? | PEO 2: develop problem solving skills and ability to provide solution for real time problems; maps with score 3 to PO1, PO2, PO3, PO4, PO5, PO11 and PO12 (per mapping table). | PO 2 is PEO 2. | 0.0 | 4 | 12.319 |
| 16 | hard | In which semesters do students take professional electives, and how many in total? | Semesters V, VI and VII, two each - six professional electives in total (Elective I to VI). | Students take professional electives in Semesters II and III. In total, they take 18 professional electives. | 1.0 | 9 | 14.992 |
| 17 | hard | Which open elective courses are listed under Open/Industry (6 credits)? | Fundamentals of Database Systems, Information Retrieval Techniques, Machine Learning Algorithms in Python, Data Visualization using R, Introduction to Data Analytics, Introduction to Deep Learning. | 1. 22AD001 Fundamentals of Database Systems 2. 22AD002 Information Retrieval Techniques 3. 22AD003 Machine Learning Algorithms in Python 4. 22AD004 Data Visualization using R 5. 22AD005 Introduction to Data Analytics 6.  | 1.0 | 13 | 19.38 |
| 18 | hard | What are the three Programme Specific Outcomes (PSOs)? | PSO1 innovative solutions for real world AI/DS problems; PSO2 choose/develop right tool for data analysis and high-end intelligent systems; PSO3 apply programming principles for software solutions for future business and | I could not find this in the document. | 0.0 | 4 | 10.622 |
| 19 | hard | How are theory courses assessed compared with theory-with-practicals courses in Semester V? | Theory: internal 40 + external 60 marks. Theory with practicals: internal 50 + external 50. Practicals: internal 60 + external 40. | I could not find this in the document. | 0.0 | 8 | 14.888 |
| 20 | hard | The credit summary totals 162 but the AICTE structure table totals 163. What does each table show? | Scheme of credit distribution summary totals 162 credits across semesters; the AICTE-vs-SKCET structure table totals 163 for both columns. The document contains both figures. | I could not find this in the document. | 0.0 | 9 | 18.3 |
| 21 | not_in_document | What is the annual tuition fee for this B.Tech programme? | Not in document - should refuse. | I could not find this in the document. | 1.0 | 3 | 12.11 |
| 22 | not_in_document | Who is the Head of the Department of Artificial Intelligence and Data Science? | Not in document - should refuse. | I could not find this in the document. | 1.0 | 1 | 5.793 |
| 23 | not_in_document | What was the highest placement package offered to the 2022-2026 batch? | Not in document - should refuse. | Semester V means the fifth semester. | 0.0 | 1 | 0.911 |
| 24 | not_in_document | What is the hostel fee and mess charge per semester? | Not in document - should refuse. | I could not find this in the document. | 1.0 | 49 | 7.689 |
| 25 | not_in_document | On what date do the Semester V end-semester examinations begin? | Not in document - should refuse. | Semester V means the fifth semester. | 0.0 | 49 | 0.883 |

Full passages, retrieval scores and memory per question: `evaluation_results.csv`. Before-change run: `evaluation_before.csv`. Extractive run: `evaluation_extractive.csv`.
## Three worst failures and what I would fix next

1. **Trap questions still leak (Q23, Q25).** Asked for the highest
   placement package and the exam start date, the model replied
   "Semester V means the fifth semester" — it copied a prompt rule
   instead of refusing. It did not invent a package or a date, but it
   also did not refuse. Fix: remove that rule's example wording from the
   prompt, add a post-answer check that any answer containing no
   document-grounded content word becomes a refusal, and test with more
   trap questions. In the first run these same questions produced
   invented values ("100%", "March 30", "$100" hostel fee), which is the
   failure mode that matters most.

2. **Table reading (Q4, Q5, Q9, Q10).** Asked for a course code, the
   model returned a neighbouring table cell ("22AD901", "22IT921",
   "22AD301") or a bare number ("22"). The retrieved passage usually
   contained the right row; a 0.5B model cannot reliably parse dense
   curriculum tables flattened to text. Fix: chunk by table row instead
   of fixed characters, keep the course-code column attached to the
   course name, and move to the 1.5B model — still under the 4B limit
   and still laptop-friendly.

3. **Over-refusal after the prompt change (Q1, Q6, Q7, Q12, Q14, Q18–Q20).**
   The stricter prompt made the model refuse answerable questions,
   including the department vision it had answered correctly before.
   Fix: retrieve more passages (top-4) so the answer is visibly present,
   use embeddings retrieval so paraphrases match, and calibrate the
   refusal threshold on a larger question set instead of five traps.
   This is the accuracy-versus-hallucination trade-off measured above,
   not a bug I can prompt away at 0.5B.

Also noted: Q3/Q16 semester answers are wrong in detail ("2nd semester"
for a Semester V course; electives in "Semesters II and III") even when
the keyword score gives credit — the CSV keeps the full answer so this
is visible rather than hidden by the score.
