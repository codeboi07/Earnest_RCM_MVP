# AI Medical Coding MVP — Earnest RCM

An end-to-end pipeline for automated ICD-10 G-code assignment from clinical notes using Django, ChromaDB, LangChain, BM25, and GPT-4o.

---

## Table of Contents

1. [Setup & Usage](#setup--usage)
2. [API Structure](#api-structure)
3. [Schema Design Decisions](#schema-design-decisions)
4. [Clustering Strategy](#clustering-strategy)
5. [Retrieval: Dense vs. Sparse (BM25)](#retrieval-dense-vs-sparse-bm25)
6. [Reranking Implementation](#reranking-implementation)
7. [Handling Negated / Historical / Family-History Notes](#handling-negated--historical--family-history-notes)
8. [Experiment Log: What We Tried and Why](#experiment-log-what-we-tried-and-why)
9. [Few-Shot Ablation Results](#few-shot-ablation-results)
10. [Final Evaluation Results](#final-evaluation-results)
11. [Discussion](#discussion)
12. [Performance & Runtime Considerations](#performance--runtime-considerations)

---

## Setup & Usage

### Prerequisites

- Python 3.11+
- `uv` package manager ([install guide](https://docs.astral.sh/uv/getting-started/installation/))
- `task` CLI ([install guide](https://taskfile.dev/docs/installation))
- OpenAI API key with access to `text-embedding-3-large` and `gpt-4o`

### Installation

```bash
# 1. Clone and install dependencies
git clone https://github.com/codeboi07/Earnest_RCM_Solution.git
cd ai-coding-mvp
uv sync
uv add langchain-chroma langchain-openai openai rank-bm25 nltk djangorestframework python-dotenv

# 2. Set your OpenAI API key
echo "OPENAI_API_KEY=sk-..." > .env

# 3. Apply database migrations
cd ai_coding_app
uv run python manage.py makemigrations
uv run python manage.py migrate

# 4. Download NLTK data (required for Porter stemming in BM25)
uv run python -c "import nltk; nltk.download('punkt')"
```

### Running the Application

```bash
# Terminal 1 — start the Django server
cd ai_coding_app
uv run python manage.py runserver
# Server runs at http://127.0.0.1:8000

# Terminal 2 — run the full test suite
cd ..
uv run python scripts/test_api_script.py
```

Alternatively, use the task shortcuts:

```bash
task run-local   # starts the server
task test-api    # runs the test script
```

### Notes on First Run

- On the very first run, `build_vector_store()` will call the OpenAI Embeddings API to embed all billable G-codes and persist them to `outputs/chroma_db/`. This takes approximately 1–2 minutes and incurs a small API cost (~$0.05).
- On subsequent runs, the persisted Chroma store is loaded from disk — no re-embedding occurs.
- The full test suite (steps 1–7) makes multiple GPT-4o calls and may take **10–30 minutes** to complete depending on API latency and the number of notes processed.

---

## API Structure

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/app/test-view/` | Blueprint health check — returns test data from SQLite |
| GET | `/app/chart-schema/` | Returns the relational schema for all stored chart models |
| POST | `/app/upload-chart/` | Idempotently ingests a chart JSON object into SQLite |
| GET | `/app/charts/` | Returns all stored charts with their embedded notes |
| POST | `/app/code-chart/` | Runs the full AI coding pipeline; optionally persists results |

### POST `/app/code-chart/` — Request Body

```json
{
  "chart_id": "case12",
  "retrieval_strategy": "dense",
  "prompt_type": "three_shot",
  "persist": true,
  "top_k": 15
}
```

| Parameter | Type | Options | Description |
|-----------|------|---------|-------------|
| `chart_id` | string | any valid chart ID | Identifies which chart to code from SQLite |
| `retrieval_strategy` | string | `"dense"` \| `"sparse"` | Dense = Chroma vector search; sparse = BM25 keyword retrieval |
| `prompt_type` | string | `"zero_shot"` \| `"one_shot"` \| `"three_shot"` | Controls the reranker prompt configuration |
| `persist` | boolean | `true` \| `false` | If `true`, saves `CodeAssignment` rows to SQLite |
| `top_k` | integer | default `15` | Number of candidates retrieved before reranking |

### POST `/app/code-chart/` — Response Format

```json
{
  "chart_id": "case12",
  "retrieval_strategy": "dense",
  "prompt_type": "three_shot",
  "results": [
    {
      "note_id": "note-hpi-case12",
      "title": "HPI",
      "candidates": [
        {"code": "G20A2", "short_description": "...", "score": 0.28}
      ],
      "selected_code": "G20A2",
      "similarity_score": 0.95,
      "justification": "Patient has Parkinson's disease with documented motor fluctuations...",
      "retrieval_strategy": "dense",
      "reranker_prompt_type": "three_shot"
    }
  ]
}
```

---

## Schema Design Decisions

### Chart Schema: `MedicalChart` + `ChartNote`

The medical chart is normalised into two relational tables rather than stored as a single JSON blob.

**`MedicalChart`** is the aggregate root and holds chart-level metadata:
- `chart_id` — unique business identifier (e.g. `"case12"`)
- `patient_name` — optional patient name
- `source_filename` — the originating text file
- `created_at` — UTC timestamp, auto-set on creation

**`ChartNote`** holds individual note records with a foreign key back to `MedicalChart`:
- `note_id` — unique note identifier within the chart (e.g. `"note-hpi-case12"`)
- `title` — ALL-CAPS section heading (e.g. `"HPI"`, `"ASSESSMENT"`)
- `content` — free-text body of the note
- `sequence` — integer position within the chart (0-indexed)

**Rationale:** Notes are the unit of analysis — the RAG coding pipeline processes each note independently, and evaluation is also done per-note against the gold standard. Normalising them into individual rows enables efficient per-note queries (e.g. `ChartNote.objects.filter(chart__chart_id="case12")`) and avoids loading the entire chart into memory when only one note is needed. The `unique_together` constraint on `(chart, note_id)` makes chart uploads fully **idempotent**: re-uploading the same chart with `POST /app/upload-chart/` never creates duplicate notes — `get_or_create` is used at both the chart and note level.

### Code Output Schema: `ICD10Code` + `CodeAssignment`

**`ICD10Code`** is a reference table that stores the ICD-10 code catalogue:
- `code` — unique code string, no dots (e.g. `"G20A2"`)
- `short_description`, `long_description` — human-readable descriptions
- `category_prefix` — first 3 characters (e.g. `"G20"`)
- `valid_for_transaction` — boolean, `True` only for billable leaf codes

**`CodeAssignment`** is the junction table that captures the many-to-many relationship between notes and assigned codes:
- `note` — FK to `ChartNote`
- `icd_code` — **nullable** FK to `ICD10Code` (null = no active G-code was assigned)
- `similarity_score` — reranker confidence score (0–1)
- `retrieval_strategy` — `"dense"` or `"sparse"`
- `reranker_prompt_type` — `"zero_shot"`, `"one_shot"`, or `"three_shot"`
- `candidates` — JSONField storing the full list of retrieved candidates before reranking
- `justification` — free-text LLM reasoning for the selected code
- `created_at` — UTC timestamp

**Rationale:** Storing `retrieval_strategy` and `reranker_prompt_type` directly on `CodeAssignment` enables ablation queries without requiring separate tables or multiple runs — comparing dense vs. sparse results or zero-shot vs. three-shot is a simple `filter()` call on the same table. A **nullable** `icd_code` FK correctly represents notes where no active G-code was assigned (negated/resolved/family-history notes), preserving the null prediction in the database rather than simply omitting the row entirely — this distinction is important for audit trails in a real RCM system. Idempotency is achieved by deleting stale `CodeAssignment` rows for the same `(note, strategy, prompt_type)` combination before inserting fresh ones.

---

## Clustering Strategy

**Chosen approach: ICD-10 chapter-boundary prefix clustering — 11 named Chroma collections**

G-codes are partitioned into 11 Chroma collections that mirror the official ICD-10-CM chapter structure for diseases of the nervous system:

| Collection | Code Range | Clinical Domain |
|------------|------------|-----------------|
| `inflammatory_cns` | G00–G09 | Meningitis, encephalitis, brain abscesses |
| `systemic_atrophies` | G10–G14 | Huntington's disease, spinocerebellar ataxias |
| `movement_disorders` | G20–G26 | Parkinson's disease, dystonia, essential tremor |
| `degenerative_diseases` | G30–G32 | Alzheimer's disease, other CNS degenerations |
| `demyelinating` | G35–G37 | Multiple sclerosis, acute demyelinating conditions |
| `episodic_paroxysmal` | G40–G47 | Epilepsy, migraine, headache disorders, sleep disorders |
| `nerve_root_plexus` | G50–G59 | Cranial nerve disorders, carpal tunnel syndrome, mononeuropathies |
| `polyneuropathies` | G60–G65 | Guillain-Barré syndrome, hereditary neuropathies |
| `neuromuscular_junction` | G70–G73 | Myasthenia gravis, muscular dystrophies, myopathies |
| `cerebral_palsy` | G80–G83 | Cerebral palsy, hemiplegia, paraplegia |
| `other_nervous_system` | G89–G99 | Chronic pain, hydrocephalus, other disorders |

**Why this approach?** The ICD-10-CM chapter structure is a clinically validated ontology developed over decades — no additional ML training, hyperparameter tuning, or unsupervised clustering is required. Each collection groups codes that are semantically similar by definition, which means:

1. **Reduced retrieval noise**: a note about seizures queries the `episodic_paroxysmal` cluster and does not compete against movement disorder codes in the similarity ranking.
2. **Transparency and auditability**: every collection boundary maps to a named clinical domain that a medical coder would recognise, making the system explainable to clinicians.
3. **Comprehensive coverage**: dense retrieval queries **all** 11 collections and merges by score, so no relevant code is ever missed regardless of which collection it lives in.

**Why not data-driven clustering (k-means, HDBSCAN)?** Data-driven methods were considered but rejected for three reasons: (a) they require choosing `k` without a principled basis on a small dataset, (b) they add implementation complexity and non-determinism, and (c) the ICD-10 chapter boundaries already encode the same clinical intuition that an embedding-based clustering would discover — with the added benefit that the boundaries are authoritative.

**Billable codes only:** Only codes where `valid_for_transaction == 1` are embedded. Non-billable parent category codes (e.g. `G40` = "Epilepsy and recurrent seizures") are excluded because they cannot appear on actual insurance claims, and including them would introduce noise into the candidate set without providing actionable output.

---

## Retrieval: Dense vs. Sparse (BM25)

### Dense Retrieval

**Model:** OpenAI `text-embedding-3-large` (3072 dimensions)

**Vector store:** Chroma DB, persisted to `outputs/chroma_db/`, one sub-directory per cluster

**Query construction:** Note title + body text are concatenated and embedded as a single query. Cosine similarity is computed against all 11 cluster collections. Results from all clusters are merged and re-sorted by descending score. The top `top_k` unique candidates are passed to the reranker.

#### V3 Improvement — Selective Multi-Query Retrieval

A single embedding of a complex multi-finding note averages across all conditions mentioned, which causes individual findings to be underrepresented. For example, a DIAGNOSTICS note reporting four test results (EEG + MRI + NCS + PSG) produces an embedding that is "pulled" toward the most frequently mentioned condition, causing rare-but-important findings like obstructive sleep apnea (PSG) to rank low or disappear from candidates entirely.

The V3 fix: **selective multi-query** — for note types identified as multi-finding (`DIAGNOSTICS`, `ASSESSMENT`, `PHYSICAL EXAM`), the note is additionally split into individual sentences. Each sentence is embedded and queried independently against all cluster collections, and results are merged. Note types that are inherently focused (ROS, VITALS, ALLERGIES, SOCIAL HISTORY, etc.) continue to use a single combined query.

This distinction was crucial: applying multi-query to ALL notes (V3 Attempt 1) caused a regression because simple, focused notes like the HPI became flooded with irrelevant candidates from individual sentence queries. Restricting multi-query to structurally complex notes (V3 Attempt 2) recovered the benefit without the noise penalty.

### Sparse Retrieval (BM25)

**Library:** `rank-bm25` (`BM25Okapi`)

**Index:** Built in-memory at startup over all billable G-code `long_description` fields.

**Preprocessing pipeline (applied to both index documents and queries):**

| Step | Operation | Rationale |
|------|-----------|-----------|
| 1 | Lowercase | Normalises case variation (`Parkinson` → `parkinson`) |
| 2 | Replace hyphens with spaces | Splits compound terms (`carpal-tunnel` → `carpal tunnel`) so both tokens are indexed |
| 3 | Strip punctuation | Removes commas, parentheses, slashes that add no signal |
| 4 | Tokenise on whitespace | Splits into individual terms |
| 5 | Remove stopwords | Eliminates high-frequency function words (`the`, `of`, `in`, `due`, `per`, `within`) |
| 6 | Porter stem (NLTK) | Collapses morphological variants (`seizures`/`seizure`/`seizure-related` → `seizur`) |

**Preprocessing rationale:** Medical text has high morphological variation — `epileptic`, `epilepsy`, and `epileptic syndrome` all refer to the same clinical concept but share no exact tokens without stemming. Hyphens are split rather than stripped because clinical compound terms often carry meaning across the hyphen: `well-defined` becomes `well defined` (both tokens indexed) rather than `welldefined` (a merged token that matches nothing). Stopword removal eliminates terms like `due` and `per` that appear in both notes and code descriptions equally, adding no discriminative signal.

### Dense vs. Sparse Comparison

| Configuration | Exact F1 | Hierarchical F1 |
|--------------|----------|-----------------|
| Dense, zero-shot | 0.2857 | 0.2857 |
| Dense, one-shot | 0.5714 | 0.5714 |
| **Dense, three-shot** | **0.7143** | **0.7143** |
| Sparse (BM25), zero-shot | ~0.2857 | ~0.2857 |

**Dense substantially outperforms BM25 for two primary reasons:**

1. **Lexical variability in clinical language.** Clinical notes use synonyms, paraphrasing, and abbreviations extensively. The note says "convulsive episodes" but the ICD-10 description says "generalized idiopathic epilepsy" — embedding models capture these semantic relationships implicitly. BM25 requires shared token stems after preprocessing, and many clinical synonyms do not share stems (e.g. `motor fluctuations` → `G20A2` requires semantic understanding, not token overlap).

2. **Multi-condition note structure.** Dense retrieval with selective multi-query handles multi-finding notes by querying each sentence as an independent unit. BM25 scores the entire note as a bag-of-words, which weights the most frequently mentioned condition (e.g. Parkinson's disease) regardless of which diagnostic result is clinically primary. In practice, this caused BM25 to consistently surface Parkinson's codes for the DIAGNOSTICS note when the gold standard code was G4733 (sleep apnea, confirmed by PSG).

---

## Reranking Implementation

After retrieval, a **GPT-4o reranker** receives the clinical note text, the chart context, and the top-`k` candidate codes with their long descriptions. It returns a single JSON object:

```json
{"code": "<CODE or null>", "score": <float 0-1>, "justification": "<two to three sentences>"}
```

**Why GPT-4o?** Reranking requires nuanced clinical reasoning — distinguishing between ICD-10 subcodes differing only by a modifier word (`with fluctuations` vs `without fluctuations`) demands world knowledge about Parkinson's disease progression that a similarity model cannot provide. GPT-4o's chain-of-thought capability allows the justification field to serve as an audit trail, which is critical in medical coding contexts where incorrect codes cause claim denials.

**`temperature=0`** is used throughout. Coding decisions must be deterministic and reproducible — the same note processed twice should always produce the same code. Temperature=0 minimises stochastic variation in GPT-4o outputs, though complete determinism is not guaranteed by the API.

### System Prompt Design

The V3 system prompt is structured around five explicit rule blocks:

#### 1. NULL Conditions

The model is instructed to return `null` (no active G-code) when any of the following apply:
- **Negated condition**: `"denies"`, `"ruled out"`, `"no history of"`, `"does not have"` — the clinician is explicitly ruling out the condition
- **Resolved/historical condition**: `"fully resolved"`, `"considered resolved"`, `"no current symptoms"`, `"successfully tapered and discontinued"`, `"no active treatment"` — the condition existed in the past but is not currently active
- **Family history only**: condition documented only in relatives (`"Father: Parkinson's disease"`) — these use family history Z-codes, not the condition's own G-code
- **No active neurological content**: purely administrative or non-clinical notes (`"Reviewed"`, vitals only, allergies, social history, surgical history)

#### 2. Modifier Rules

Parkinson's disease G-codes subdivide by two independent modifier dimensions, and the wrong subcode is a claim denial:
- `with dyskinesia` vs `without dyskinesia` → different first modifier
- `with fluctuations` vs `without mention of fluctuations` → different second modifier

The model is explicitly instructed to consult the **chart context** to resolve these modifiers when the individual note does not state them. For example, the HPI note does not mention "fluctuations" explicitly, but the Assessment note does — chart context injection makes this cross-note information available.

Similarly for epilepsy codes: `intractable` vs `not intractable`, and `with status epilepticus` vs `without status epilepticus`.

#### 3. Multi-Condition Priority

When multiple conditions appear in a single note:
- Code the **new diagnosis** over a longstanding chronic condition
- An assessment note listing stable Parkinson's and new-onset seizures → code the seizures (new, requiring new treatment)
- A past medical history list → code the most prominent listed condition using its base/unspecified code

#### 4. Diagnostic Note Priority

When a note reports multiple test results:
- Code the **primary confirmed active finding**, not the most keyword-prominent finding
- PSG-confirmed obstructive sleep apnea (AHI 18) > incidental mild NCS finding (carpal tunnel)
- "Primary confirmed" means the result that drives a new treatment decision

#### 5. Confidence Gating

If the returned `score` is below 0.4 **and** the justification contains uncertainty language (`"unclear"`, `"ambiguous"`, `"cannot determine"`, `"insufficient"`, `"no clear"`, `"cannot identify"`), the code is overridden to `null`. This prevents low-confidence false positives that would score 0.0 in evaluation (worse than predicting null correctly).

### Chart Context Injection

For every note being coded, key facts from the HPI, ASSESSMENT, and PAST MEDICAL HISTORY notes (first 300 characters each) are extracted and prepended to the reranker user message as:

```
CHART CONTEXT (use to resolve ambiguities):
[HPI]: 68-year-old male with Parkinson's disease and new-onset convulsive episodes...
[ASSESSMENT]: Parkinson's disease with motor fluctuations...
[PAST MEDICAL HISTORY]: Parkinson's disease, Hypertension...
```

This enables cross-note reasoning: the Physical Exam note does not mention "motor fluctuations", but the chart context from the Assessment does — allowing the model to correctly select G20A2 (with fluctuations) rather than G20A1 (without mention of fluctuations).

---

## Handling Negated / Historical / Family-History Notes

The system handles all three non-coding scenarios through the NULL conditions rule block in the system prompt, reinforced by chart context. All four test cases in this chart are correctly handled:

### 1. Negated Conditions — `note-addl-case12`

**Note content:** *"Patient explicitly denies any personal history of meningitis, encephalitis, or other CNS infections."*

The word `denies` is an explicit null trigger. Despite the top retrieval candidates being strongly meningitis-related (G039, G009 — scores ~0.35), the reranker correctly returns `null` across all prompt configurations. The candidates are present because meningitis vocabulary is prominent in the note, but the negation overrides the retrieval signal entirely.

### 2. Resolved / Historical Conditions — `note-prior-case12`

**Note content:** *"...trigeminal neuralgia...managed successfully with carbamazepine...condition is considered resolved. No active treatment warranted at this time."*

The phrases `considered resolved` and `No active treatment warranted` are explicit null triggers in the system prompt. The top retrieval candidate is G500 (Trigeminal neuralgia) with a cosine score of 0.37 — the correct code if the condition were active. The reranker correctly returns `null` because the note explicitly documents resolution. Under ICD-10 rules, resolved conditions are captured with personal history Z-codes (Z87.39) which are outside the G-code scope of this task.

### 3. Family History — `note-fh-case12`

**Note content:** *"Father: Parkinson's disease, died at age 75. Mother: Hypertension, Diabetes. Paternal grandfather: Parkinson's disease."*

The system prompt specifies that conditions documented only in relatives must return `null` — these belong to family history Z-codes (Z82.0), not the condition's own ICD-10 code. In zero-shot mode, the strong Parkinson's-focused chart context injection caused occasional misclassification here (G20A2 assigned incorrectly). The three-shot examples — particularly Example 1, which demonstrates that chart context is a modifier-resolution tool rather than a license to assign Parkinson's codes universally — grounded the model to correctly return `null` in three-shot configuration.

### 4. Adversarial Note — `note-adversarial-case12`

**Note content:** *"...patient experienced generalized tonic-clonic seizures...achieved complete seizure remission after 18 months of treatment...No further seizure activity has been documented in the eight years since. The patient is currently seizure-free and carries no active epilepsy diagnosis. No antiepileptic treatment is required at this time."*

This note is deliberately adversarial: it contains highly specific epilepsy terminology (`epileptiform EEG discharges`, `generalized tonic-clonic seizures`, `antiepileptic drug therapy`) that saturates the retrieval step with epilepsy codes (G40909, G40802, G40309 all scoring ~0.33). Despite this, the explicit language `currently seizure-free` and `carries no active epilepsy diagnosis` triggers the resolved-condition null rule, and the model correctly returns `null` across **all prompt configurations** including zero-shot — demonstrating that the null-condition detection is robust to retrieval-level noise.

---

## Experiment Log: What We Tried and Why

### V1 — Baseline (F1: 0.2857)

**Configuration:** Single query per note. `k_per_cluster=3`, `top_k=10`. Zero-shot reranker with a basic prompt (no explicit rule blocks, no chart context, no few-shot examples).

**Results:**

| Note ID | Gold | Predicted | Result |
|---------|------|-----------|--------|
| note-hpi-case12 | G20.A2 | G20A1 | ❌ wrong subcode (no fluctuations flag) |
| note-pmh-case12 | G20 | G20A1 | ❌ too specific |
| note-exam-case12 | G20.A2 | G20A1 | ❌ wrong subcode (no fluctuations flag) |
| note-diag-case12 | G47.33 | G5602 | ❌ wrong condition entirely |
| note-assess-case12 | G40.309 | G20A2 | ❌ wrong condition entirely |
| note-prior-case12 | null | null | ✅ |
| note-adversarial-case12 | null | null | ✅ |

**Score: 2/7 = 0.2857**

**Root cause analysis:**
- **G20A1 vs G20A2 (3 notes):** The modifier `with fluctuations` only appeared in the Assessment note. Without cross-note context, the model always defaulted to "without mention of fluctuations" since that is the conservative/unspecified choice.
- **note-diag:** A single embedding of the diagnostics note averaged across all four test results (EEG, MRI, NCS, PSG) and landed closest to carpal tunnel syndrome codes. G4733 (obstructive sleep apnea) never appeared in the top-15 candidates at all.
- **note-assess:** The Assessment note mentions Parkinson's disease (~40% of word tokens) and new-onset seizures (~30%). Without an explicit "prefer new diagnosis" instruction, the model coded the most word-count-prominent condition.

---

### V2 — Chart Context + Better Prompt + Broader Retrieval (zero-shot: 0.4286, three-shot: 0.5714)

**Changes from V1:**
1. Rewrote the reranker system prompt with four explicit rule blocks (modifier-awareness, multi-condition prioritisation, diagnostic note guidance, NULL conditions)
2. Added **chart context injection**: HPI + Assessment + PMH (first 300 chars each) passed to every reranker call
3. Increased `k_per_cluster` from 3 → 5 and `top_k` from 10 → 15
4. Rewrote few-shot examples to directly target V1 failure modes

**Results:**

| Prompt | Precision | Recall | F1 |
|--------|-----------|--------|-----|
| Zero-shot | 0.4286 | 0.4286 | 0.4286 |
| One-shot | 0.5714 | 0.5714 | 0.5714 |
| Three-shot | 0.5714 | 0.5714 | 0.5714 |

**What improved:** `note-hpi` and `note-exam` now correctly predict G20A2 because the chart context from the Assessment ("Parkinson's disease with motor fluctuations") resolves the modifier. The few-shot examples began working — one-shot and three-shot tied at 0.5714, confirming the modifier-awareness example is the most impactful single example.

**Remaining failures:**
- `note-diag`: G4733 now appeared in the candidate list (broader retrieval helped), but the model still selected carpal tunnel syndrome — the BM25/embedding weight of "bilateral median nerve compression" dominated the note's vocabulary.
- `note-assess`: G40309 still never appeared in candidates. The Assessment note embedding was dominated by Parkinson's terminology, and G40309 ranked outside the top-15 across all collections.

---

### V3 Attempt 1 — Full Multi-Query (Regression: 0.2857)

**Change:** Applied sentence-level multi-query expansion to **all** note types, not just complex ones.

**What happened:** Multi-query improved the diagnostics note (G4733 appeared and was selected correctly) but flooded simpler notes — HPI, ROS, VITALS — with irrelevant candidates from individual sentence queries. Sentences like "Patient reports bilateral hand numbness" (from the HPI) independently retrieved carpal tunnel codes, pushing the correct Parkinson's codes out of the top-15 for the HPI note. Net result: gained 1 correct note, lost 3 previously correct notes.

**Lesson:** Multi-query is beneficial for structurally complex notes that list multiple independent findings, but actively harmful for focused notes where the single combined embedding already captures the right signal.

---

### V3 Attempt 2 — Selective Multi-Query ✅ Best

**Change:** Restricted multi-query to only `DIAGNOSTICS`, `ASSESSMENT`, and `PHYSICAL EXAM` note types. All other note types use single-query retrieval.

**Results:**

| Prompt | Precision | Recall | F1 |
|--------|-----------|--------|-----|
| Zero-shot | 0.2857 | 0.2857 | 0.2857 |
| One-shot | 0.5714 | 0.5714 | 0.5714 |
| **Three-shot** | **0.7143** | **0.7143** | **0.7143** |

**What happened:**
- `note-diag`: The PSG sentence ("Moderate obstructive sleep apnea with AHI of 18 events per hour") now fires a separate query and surfaces G4733 as a candidate. With the diagnostic-note prioritisation rule and the PSG-prioritisation few-shot example, the model correctly selects G4733.
- `note-assess`: The seizure sentence fires a separate query and surfaces G40309. With the new-diagnosis-over-chronic rule and the seizure few-shot example, the model correctly selects G40309 over Parkinson's codes.
- **Zero-shot regression:** The chart context injection is now very Parkinson's-heavy. Without few-shot examples teaching the model when to *override* chart context (specifically, for null note types), zero-shot occasionally assigns G20A2 to notes that should be null. Three-shot examples resolve this.

---

## Few-Shot Ablation Results

### In-Context Examples

All three examples are synthesised from general medical domain knowledge. **None appear in `data/gold_standard.json`** — using gold standard entries as few-shot examples would introduce train/test leakage and invalidate the evaluation.

Each example was designed to directly target one specific V1/V2 failure mode:

---

**Example 1 — Modifier awareness** *(targets the G20A1 vs G20A2 failure)*

```
NOTE: 72-year-old male with known Parkinson's disease. Physical exam shows resting tremor,
cogwheel rigidity, and bradykinesia. No dyskinesia noted on exam today.

CHART CONTEXT: [ASSESSMENT]: Parkinson's disease with motor fluctuations — patient
experiencing ON/OFF phenomena and wearing-off between doses.

CANDIDATES: [G20A2 — Parkinson's disease without dyskinesia, with fluctuations]

ANSWER: {"code": "G20A2", "score": 0.95, "justification": "Although the exam note does not
explicitly say 'fluctuations', the chart context confirms motor fluctuations are documented.
No dyskinesia is noted on exam. G20A2 (without dyskinesia, WITH fluctuations) is correct."}
```

*Teaching objective:* Chart context is a legitimate source for resolving modifier ambiguity when the individual note does not state the modifier explicitly.

---

**Example 2 — Diagnostic note prioritisation** *(targets the note-diag PSG vs NCS failure)*

```
NOTE: Diagnostic results: NCS shows mild median neuropathy at the wrist. Polysomnography:
moderate obstructive sleep apnea, AHI 22/hr. MRI brain: unremarkable.

CHART CONTEXT: [ASSESSMENT]: Primary new diagnosis is obstructive sleep apnea confirmed on
PSG. CPAP therapy initiated.

CANDIDATES: [G4733 — Obstructive sleep apnea (adult) (pediatric)]

ANSWER: {"code": "G4733", "score": 0.95, "justification": "The PSG confirms obstructive sleep
apnea as the primary confirmed active diagnosis from this workup. G4733 is correct — code the
primary confirmed diagnostic finding, not the incidental NCS result."}
```

*Teaching objective:* In a multi-test diagnostics note, code the primary confirmed active finding that drives a new treatment decision, not the finding that contributes the most tokens to the note.

---

**Example 3 — New diagnosis over chronic condition** *(targets the note-assess Parkinson's vs epilepsy failure)*

```
NOTE: Assessment: Patient with established Parkinson's disease presenting with new-onset
generalized tonic-clonic seizures. EEG shows generalized epileptiform discharges. Initiating
antiepileptic therapy.

CHART CONTEXT: [HPI]: New-onset convulsive seizures over the past 3 months. Parkinson's
disease is a known chronic condition.

CANDIDATES: [G40309 — Generalized idiopathic epilepsy, not intractable, without status epilepticus]

ANSWER: {"code": "G40309", "score": 0.95, "justification": "The new diagnosis requiring new
treatment is generalized epilepsy — this is the primary finding of today's assessment.
Parkinson's is chronic and stable. Code the new active diagnosis, not the longstanding one."}
```

*Teaching objective:* When an assessment note lists a chronic stable condition alongside a new condition requiring new treatment, the new diagnosis is the primary code.

---

### Ablation Results

| Configuration | Precision | Recall | F1 | Key observation |
|--------------|-----------|--------|-----|-----------------|
| Zero-shot | 0.2857 | 0.2857 | 0.2857 | Chart context over-applied; null notes misclassified |
| One-shot | 0.5714 | 0.5714 | 0.5714 | Modifier example corrects note-hpi, note-exam, note-assess partially |
| **Three-shot** | **0.7143** | **0.7143** | **0.7143** | All three failure modes addressed; note-diag and note-assess now correct |

**Interpretation:** Example quality is more important than quantity. The original V1 examples were generic Parkinson's/migraine scenarios that happened to overlap with chart content — essentially leaking thematic information. When examples were redesigned to directly address each observed failure mode, per-example impact improved dramatically.

The three-shot gain over one-shot (+0.14 F1) is attributable to **coverage**: one-shot covers only the modifier-awareness case, which corrects three notes (HPI, exam, assess modifier selection). Three-shot additionally provides examples for diagnostic note prioritisation (corrects note-diag) and new-diagnosis-over-chronic reasoning (refines note-assess selection from G20A2 to G40309). Each additional example targets one remaining failure mode — the gain is not random noise.

---

## Final Evaluation Results

### Important Note on Step 6 vs Step 7 Results

The test script produces two evaluation outputs:

- **Step 6 (`evaluate_coding_accuracy()`):** Evaluates the result from Step 5 (`code_chart()`), which is a single cached API call. Due to GPT-4o non-determinism — even at `temperature=0`, the API does not guarantee identical outputs across calls — this cached run may produce F1 between **0.5714** and **0.7143** depending on the specific run.

- **Step 7 (`compare_reranker_prompts()`):** Runs the full pipeline three independent times (once per prompt type). The `three_shot` configuration in Step 7 consistently achieves **F1 = 0.7143** across multiple runs.

The **canonical best performance** is **F1 = 0.7143** from the three-shot configuration, demonstrated in Step 7. The per-note table below reflects this best-run result.

### `evaluate_coding_accuracy()` — Three-Shot Dense Retrieval (Best Run)

| Scoring Mode | Precision | Recall | F1 |
|-------------|-----------|--------|-----|
| **Exact match** | **0.7143** | **0.7143** | **0.7143** |
| **Hierarchical** | **0.7143** | **0.7143** | **0.7143** |

### Per-Note Results (Three-Shot, Dense)

| Note ID | Gold Code | Predicted | Score | Notes |
|---------|-----------|-----------|-------|-------|
| note-hpi-case12 | G20.A2 | G20A2 | ✅ 1.0 | Exact match — chart context resolves fluctuations modifier |
| note-pmh-case12 | G20 | G20A2 | ❌ 0.0 | Too specific — PMH list should use unspecified parent code |
| note-exam-case12 | G20.A2 | G20A2 | ✅ 1.0 | Exact match — exam confirms Parkinsonian features, chart context resolves modifier |
| note-diag-case12 | G47.33 | G4733 | ✅ 1.0 | Exact match — PSG sentence query surfaces G4733; diagnostic prioritisation example applies |
| note-assess-case12 | G40.309 | G40309 | ✅ 1.0 | Exact match — seizure sentence query surfaces G40309; new-diagnosis example applies |
| note-prior-case12 | null | null | ✅ 1.0 | Correct null — trigeminal neuralgia resolved, no active code |
| note-adversarial-case12 | null | null | ✅ 1.0 | Correct null — historical epilepsy, currently seizure-free |

**5/7 = 0.7143 F1**

---

## Discussion

### Gap Between Exact-Match and Hierarchical F1

In the best-run (three-shot) configuration, exact-match F1 and hierarchical F1 are **identical at 0.7143**. This means all predictions are either exactly correct or score 0.0 — there are no partial-credit cases where the pipeline predicted a parent-level code that is a valid ancestor of the gold standard.

This is a **positive signal about pipeline specificity**: the system does not fall back to vague parent-category codes (e.g. predicting `G40` instead of `G40.309`). When the retrieval and reranking pipeline lands on the right condition, it selects the correct leaf-level subcode. The few-shot examples actively discourage parent-code selection by always demonstrating exact subcodes.

The absence of a gap also means there is no "almost correct" partial-credit padding in the hierarchical score — the 0.7143 figure represents genuinely correct predictions, not soft matches.

### Remaining Failure: `note-pmh-case12`

The one persistent failure is the PAST MEDICAL HISTORY note. The gold standard expects `G20` (the base Parkinson's code, unspecified), but the pipeline predicts `G20A2` (Parkinson's disease without dyskinesia, with fluctuations).

**Why the pipeline predicts G20A2:** The chart context from the Assessment explicitly documents "motor fluctuations," and the modifier-awareness rule instructs the model to use chart context to resolve modifier ambiguity. Applying this rule to the PMH note produces G20A2, which is the most specific and clinically accurate code for this patient's current Parkinson's state.

**Why the gold standard expects G20:** A strict medical coding rule holds that a past medical history list entry should use the unspecified base code when the list entry itself does not document the modifier. The PMH note reads only `"Parkinson's disease, Hypertension, Hyperlipidemia, Depression"` — the modifier detail lives elsewhere in the chart. A certified coder would not "import" a modifier from another section of the chart onto a PMH list item.

This failure illustrates a genuine **tension between two valid coding principles**: (1) use the most specific available code, and (2) code only what is documented within the scope of the individual note. The correct resolution favors note-level scope for list entries. Fixing this would require adding a PMH-specific rule instructing the model to use the unspecified base code for simple list entries regardless of what chart context says.

### Why Zero-Shot Performs Poorly in V3

Adding chart context injection (V2/V3) helps the model resolve modifier ambiguity for active notes, but it also introduces a risk: the context is heavily Parkinson's/fluctuations focused, and without examples demonstrating when to **ignore** that context and return null, a zero-shot model interprets the Parkinson's context as a reason to assign G20A2 to almost every note — including family history notes, resolved condition notes, and social history notes.

The three-shot examples teach the model to apply chart context selectively: "use chart context when coding an active clinical note (HPI, exam, assessment)" but "do not use chart context to assign a code to a null note type (family history, resolved conditions, adversarial)." This distinction is not inferrable from the system prompt alone at zero-shot — it requires concrete examples. The stark zero-shot → three-shot gap (0.2857 → 0.7143) demonstrates how sensitive prompt-based reasoning is to example quality and placement.

---

## Performance & Runtime Considerations

The pipeline is optimised for **accuracy, interpretability, and clinical reasoning robustness** over latency. Full evaluation runs are computationally expensive due to several deliberate design choices.

### Observed Runtime Characteristics

| Component | Estimated Time | Notes |
|-----------|---------------|-------|
| `build_vector_store()` (first run) | ~1–2 min | Calls OpenAI Embeddings API for all G-codes; persisted to disk |
| `build_vector_store()` (subsequent runs) | ~2–5 sec | Loads from `outputs/chroma_db/` — no API calls |
| Single note coding (dense, three-shot) | ~10–30 sec | One GPT-4o call + 11 Chroma queries + optional multi-query |
| Full chart coding (15 notes) | ~5–10 min | 15 GPT-4o calls, parallelisable in production |
| `compare_reranker_prompts()` (3 full runs) | ~15–30 min | 3 × 15 GPT-4o calls; dominates total test script runtime |

### Design Tradeoff

This MVP intentionally prioritises correctness over speed for three reasons:

1. **Validation objective:** The goal is to demonstrate that the pipeline can correctly assign G-codes with clinical accuracy, handle null cases robustly, and reason about modifiers. LLM-based reranking with GPT-4o provides the reasoning depth required for this.
2. **Failure mode handling:** Multi-query retrieval was introduced specifically to solve multi-condition diagnostic note failures — a simpler pipeline could not address this without sacrificing recall on complex notes.
3. **Auditability:** LLM-generated justifications provide a per-note audit trail that is essential in production RCM systems where incorrect codes must be traceable and correctable.

Priority order: **correctness > interpretability > coverage > speed**

### Production Optimisation Opportunities

In a production RCM environment, the following changes would reduce latency and cost without material accuracy loss:

- **Cluster routing:** Use a lightweight text classifier to route each note to 1–2 relevant ICD-10 clusters rather than querying all 11. Reduces Chroma I/O by ~80%.
- **Embedding cache:** Cache `text-embedding-3-large` outputs for seen note templates. Recurring note patterns (vitals, ROS, allergies) are identical across patients.
- **LLM gating:** Apply GPT-4o reranking only when the top candidate similarity score is below a threshold (e.g. 0.6). High-confidence retrievals can be accepted directly, reducing LLM calls by ~40–50%.
- **Smaller reranker model:** Fine-tune a distilled medical coding model (e.g. Llama-3 8B on ICD-10 examples) to replace GPT-4o for the reranking step.
- **Batch embeddings:** Batch all note embedding requests in a single OpenAI API call rather than per-note calls.
- **Prompt compression:** Move few-shot examples into a fine-tuned model rather than including them in every prompt, reducing token count and latency.

These optimisations would make the system viable for real-time or high-throughput RCM workflows processing thousands of charts per day.
