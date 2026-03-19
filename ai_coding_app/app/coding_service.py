"""
AI Medical Coding Service
=========================
Implements the full RAG pipeline for ICD-10 G-code assignment:

    chart notes  →  retrieve candidates  →  LLM rerank  →  selected code

Two retrieval strategies:
1. **Dense retrieval** — OpenAI text-embedding-3-large + Chroma vector store
2. **Sparse retrieval (BM25)** — rank-bm25 with preprocessing

Clustering strategy
-------------------
G-codes split into 11 Chroma collections mirroring ICD-10 chapter boundaries.
Dense retrieval searches ALL collections and merges by score.

V2 improvements over V1
------------------------
* Re-ranker prompt: explicit modifier-awareness, multi-condition prioritisation,
  diagnostic note guidance, confidence gating
* Retrieval breadth: k_per_cluster=5, top_k=15
* Chart-level context injection: key chart facts passed to the re-ranker
* Few-shot examples rewritten to directly target V1 failure modes

V3 improvement over V2
-----------------------
* Selective multi-query retrieval: multi-query is only applied to complex
  multi-finding note types (DIAGNOSTICS, ASSESSMENT, PHYSICAL EXAM).
  Simple notes (ROS, VITALS, ALLERGIES etc.) use a single query to avoid
  candidate flooding and re-ranker confusion.
"""

from __future__ import annotations

import csv
import json
import os
import re
import string
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
load_dotenv()

from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_core.documents import Document
from openai import OpenAI
from rank_bm25 import BM25Okapi

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent.parent
CODES_CSV = BASE_DIR / "data" / "g_codes.csv"
CHROMA_DIR = BASE_DIR / "outputs" / "chroma_db"

# ---------------------------------------------------------------------------
# Code normalisation
# ---------------------------------------------------------------------------

def normalise_code(code: str) -> str:
    """
    Strip dots from an ICD-10 code string for consistent comparison.

    The source CSV uses no dots (``G20A2``); the gold standard uses dots
    (``G20.A2``). Stripping dots from both sides makes them comparable.

    :param code: Raw ICD-10 code string, with or without dots.
    :returns: Code string with all dots removed, uppercased.
    :rtype: str
    """
    if not code:
        return ""
    return code.replace(".", "").upper().strip()


# ---------------------------------------------------------------------------
# Cluster definitions
# ---------------------------------------------------------------------------

CLUSTER_RANGES: list[tuple[int, int, str]] = [
    (0,   9,  "inflammatory_cns"),
    (10,  14, "systemic_atrophies"),
    (20,  26, "movement_disorders"),
    (30,  32, "degenerative_diseases"),
    (35,  37, "demyelinating"),
    (40,  47, "episodic_paroxysmal"),
    (50,  59, "nerve_root_plexus"),
    (60,  65, "polyneuropathies"),
    (70,  73, "neuromuscular_junction"),
    (80,  83, "cerebral_palsy"),
    (89,  99, "other_nervous_system"),
]


def _get_cluster(code: str) -> str:
    """
    Return the cluster collection name for a given G-code string.

    :param code: ICD-10 code string (with or without dots).
    :returns: Cluster name used as the Chroma collection name.
    :rtype: str
    """
    m = re.match(r"G(\d+)", code.upper().replace(".", ""))
    if not m:
        return "other_nervous_system"
    num = int(m.group(1))
    for start, end, name in CLUSTER_RANGES:
        if start <= num <= end:
            return name
    return "other_nervous_system"


# ---------------------------------------------------------------------------
# Stopwords & preprocessing
# ---------------------------------------------------------------------------

_STOPWORDS = {
    "a", "an", "the", "and", "or", "of", "in", "to", "for", "with",
    "on", "at", "by", "from", "as", "is", "are", "was", "were", "be",
    "been", "being", "have", "has", "had", "do", "does", "did", "will",
    "would", "could", "should", "may", "might", "shall", "can", "not",
    "no", "nor", "so", "yet", "but", "if", "then", "than", "that",
    "this", "it", "its", "their", "there", "they", "which", "who",
    "whom", "what", "when", "where", "how", "all", "each", "other",
    "due", "into", "out", "up", "about", "after", "before", "between",
    "during", "without", "within", "through", "against", "per",
}

try:
    from nltk.stem import PorterStemmer as _PS
    _stemmer = _PS()
    _stem = _stemmer.stem
except ImportError:
    _stem = lambda w: w  # noqa: E731


def _preprocess(text: str) -> list[str]:
    """
    Tokenise text for BM25 indexing and querying.

    Pipeline: lowercase -> replace hyphens with spaces -> strip punctuation ->
    split -> remove stopwords -> Porter stem.

    :param text: Raw input string.
    :returns: List of preprocessed tokens.
    :rtype: list[str]
    """
    text = text.lower().replace("-", " ")
    text = text.translate(str.maketrans("", "", string.punctuation))
    tokens = text.split()
    return [_stem(t) for t in tokens if t not in _STOPWORDS and len(t) > 1]


# ---------------------------------------------------------------------------
# Load G-codes
# ---------------------------------------------------------------------------

def load_g_codes() -> list[dict[str, str]]:
    """
    Read ``data/g_codes.csv`` and return billable G-code records.

    Only rows where ``valid_for_transaction == 1`` are returned.

    :returns: List of dicts with keys ``code``, ``short_description``,
              ``long_description``, ``cluster``.
    :rtype: list[dict[str, str]]
    """
    records = []
    with open(CODES_CSV, newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            code = row.get("icd_code", "").strip()
            valid = row.get("valid_for_transaction", "0").strip()
            short = row.get("short_description", "").strip()
            long_ = row.get("long_description", "").strip() or short
            if not code.upper().startswith("G") or valid != "1":
                continue
            records.append({
                "code": code,
                "short_description": short,
                "long_description": long_,
                "cluster": _get_cluster(code),
            })
    return records


# ---------------------------------------------------------------------------
# Vector Store
# ---------------------------------------------------------------------------

def _get_embeddings() -> OpenAIEmbeddings:
    """
    Return a configured OpenAI embeddings instance.

    :returns: OpenAIEmbeddings using text-embedding-3-large.
    :rtype: OpenAIEmbeddings
    """
    return OpenAIEmbeddings(model="text-embedding-3-large")


def build_vector_store(force_rebuild: bool = False) -> dict[str, Chroma]:
    """
    Build or load the persisted Chroma vector store for all G-code clusters.

    :param force_rebuild: Recreate all collections from scratch if True.
    :returns: Dict mapping cluster name to Chroma collection.
    :rtype: dict[str, Chroma]
    """
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    embeddings = _get_embeddings()
    codes = load_g_codes()

    clusters: dict[str, list[dict]] = {}
    for c in codes:
        clusters.setdefault(c["cluster"], []).append(c)

    stores: dict[str, Chroma] = {}
    for cluster_name, cluster_codes in clusters.items():
        persist_path = str(CHROMA_DIR / cluster_name)
        already_built = (
            not force_rebuild
            and Path(persist_path).exists()
            and any(Path(persist_path).iterdir())
        )
        if already_built:
            store = Chroma(
                collection_name=cluster_name,
                embedding_function=embeddings,
                persist_directory=persist_path,
            )
        else:
            docs = [
                Document(
                    page_content=c["long_description"],
                    metadata={
                        "code": c["code"],
                        "short_description": c["short_description"],
                        "cluster": cluster_name,
                    },
                )
                for c in cluster_codes
            ]
            store = Chroma.from_documents(
                documents=docs,
                embedding=embeddings,
                collection_name=cluster_name,
                persist_directory=persist_path,
            )
        stores[cluster_name] = store
    return stores


# ---------------------------------------------------------------------------
# BM25 Index
# ---------------------------------------------------------------------------

class BM25Index:
    """
    In-memory BM25 retrieval index over all billable G-code descriptions.

    :param codes: List of code dicts from :func:`load_g_codes`.
    """

    def __init__(self, codes: list[dict[str, str]]):
        """
        Initialise the BM25 index.

        :param codes: List of code dicts with ``code`` and
                      ``long_description`` keys.
        """
        self._codes = codes
        self._bm25 = BM25Okapi([_preprocess(c["long_description"]) for c in codes])

    def retrieve(self, query: str, k: int = 15) -> list[dict[str, Any]]:
        """
        Retrieve the top-k codes by BM25 score.

        :param query: Clinical note text.
        :param k: Number of candidates to return.
        :returns: List of candidate dicts with ``code``, ``short_description``,
                  ``long_description``, ``score``.
        :rtype: list[dict[str, Any]]
        """
        scores = self._bm25.get_scores(_preprocess(query))
        top_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [
            {
                "code": self._codes[i]["code"],
                "short_description": self._codes[i]["short_description"],
                "long_description": self._codes[i]["long_description"],
                "score": float(scores[i]),
            }
            for i in top_idx
        ]


# ---------------------------------------------------------------------------
# Dense Retrieval
# ---------------------------------------------------------------------------

# Note titles that warrant multi-query retrieval.
# These contain multiple independent clinical findings in a single note.
_MULTI_QUERY_TITLES = {"DIAGNOSTICS", "ASSESSMENT", "PHYSICAL EXAM"}


def dense_retrieve(
    note_text: str,
    stores: dict[str, Chroma],
    k_per_cluster: int = 5,
    top_k: int = 15,
    note_title: str = "",
) -> list[dict[str, Any]]:
    """
    Retrieve candidate ICD-10 codes via cosine similarity across all clusters.

    V3: Selective multi-query retrieval. Multi-query (full note + individual
    sentences) is only applied to DIAGNOSTICS, ASSESSMENT, and PHYSICAL EXAM
    notes. For these note types a single embedding averages across multiple
    conditions and misses individual findings (e.g. PSG confirming sleep apnea
    gets buried by Parkinson's mentions). All other note types use a single
    combined query to avoid candidate flooding and reranker confusion.

    :param note_text: Combined note title and body text as the query.
    :param stores: Dict of cluster name to Chroma store.
    :param k_per_cluster: Candidates retrieved per cluster per query.
    :param top_k: Final candidates after merging all queries and clusters.
    :param note_title: Section title used to select single vs multi-query.
    :returns: List of candidate dicts sorted by descending score.
    :rtype: list[dict[str, Any]]
    """
    use_multi_query = any(t in note_title.upper() for t in _MULTI_QUERY_TITLES)

    if use_multi_query:
        # Split on sentence boundaries; cap at 8 to bound API calls
        sentences = [
            s.strip() for s in re.split(r'[.!?\n]', note_text)
            if len(s.strip()) > 25
        ]
        queries = [note_text] + sentences[:8]
    else:
        queries = [note_text]

    seen: set[str] = set()
    all_candidates: list[dict[str, Any]] = []

    for query in queries:
        for cluster_name, store in stores.items():
            try:
                results = store.similarity_search_with_relevance_scores(
                    query, k=k_per_cluster
                )
            except Exception:
                continue
            for doc, score in results:
                code = doc.metadata.get("code", "")
                if code and code not in seen:
                    seen.add(code)
                    all_candidates.append({
                        "code": code,
                        "short_description": doc.metadata.get("short_description", ""),
                        "long_description": doc.page_content,
                        "score": float(score),
                    })

    all_candidates.sort(key=lambda x: x["score"], reverse=True)
    return all_candidates[:top_k]


# ---------------------------------------------------------------------------
# Chart context extraction
# ---------------------------------------------------------------------------

def extract_chart_context(notes: list[dict[str, Any]]) -> str:
    """
    Extract a concise chart-level summary from key notes for context injection.

    Derived from HPI, ASSESSMENT, and PAST MEDICAL HISTORY notes. Passed to
    the reranker for every note so cross-note knowledge (e.g. "motor
    fluctuations" in the assessment) is available when coding individual notes
    that don't state it explicitly.

    :param notes: List of note dicts with ``title`` and ``content`` keys.
    :returns: Concise chart context string, or empty string if not available.
    :rtype: str
    """
    context_parts = []
    priority_titles = {"HPI", "ASSESSMENT", "PAST MEDICAL HISTORY"}

    for note in notes:
        title = note.get("title", "").upper()
        if any(p in title for p in priority_titles):
            content = note.get("content", "")
            snippet = content[:300].strip()
            if snippet:
                context_parts.append(f"[{title}]: {snippet}")

    return "\n".join(context_parts) if context_parts else ""


# ---------------------------------------------------------------------------
# LLM Reranker
# ---------------------------------------------------------------------------

_FEW_SHOT_EXAMPLES = [
    {
        "note": (
            "72-year-old male with known Parkinson's disease. Physical exam shows "
            "resting tremor, cogwheel rigidity, and bradykinesia. No dyskinesia noted "
            "on exam today."
        ),
        "chart_context": (
            "[ASSESSMENT]: Parkinson's disease with motor fluctuations - patient "
            "experiencing ON/OFF phenomena and wearing-off between doses."
        ),
        "code": "G20A2",
        "description": "Parkinson's disease without dyskinesia, with fluctuations",
        "justification": (
            "Although the exam note does not explicitly say 'fluctuations', the chart "
            "context confirms motor fluctuations are documented. No dyskinesia is noted "
            "on exam. G20A2 (without dyskinesia, WITH fluctuations) is correct."
        ),
    },
    {
        "note": (
            "Diagnostic results: NCS shows mild median neuropathy at the wrist. "
            "Polysomnography: moderate obstructive sleep apnea, AHI 22/hr. "
            "MRI brain: unremarkable."
        ),
        "chart_context": (
            "[ASSESSMENT]: Primary new diagnosis is obstructive sleep apnea confirmed "
            "on PSG. CPAP therapy initiated."
        ),
        "code": "G4733",
        "description": "Obstructive sleep apnea (adult) (pediatric)",
        "justification": (
            "The PSG confirms obstructive sleep apnea as the primary confirmed active "
            "diagnosis from this workup. G4733 is correct - code the primary confirmed "
            "diagnostic finding, not the incidental NCS result."
        ),
    },
    {
        "note": (
            "Assessment: Patient with established Parkinson's disease presenting with "
            "new-onset generalized tonic-clonic seizures. EEG shows generalized "
            "epileptiform discharges. Initiating antiepileptic therapy."
        ),
        "chart_context": (
            "[HPI]: New-onset convulsive seizures over the past 3 months. "
            "Parkinson's disease is a known chronic condition."
        ),
        "code": "G40309",
        "description": (
            "Generalized idiopathic epilepsy and epileptic syndromes, "
            "not intractable, without status epilepticus"
        ),
        "justification": (
            "The new diagnosis requiring new treatment is generalized epilepsy - "
            "this is the primary finding of today's assessment. Parkinson's is chronic "
            "and stable. Code the new active diagnosis, not the longstanding one."
        ),
    },
]


def _sanitize(text: str) -> str:
    """
    Remove characters that can break JSON serialisation in OpenAI API calls.

    Replaces em dashes and en dashes with regular hyphens, and strips ASCII
    control characters (except tab and newline) that may cause a 400 error.
    This is applied to all messages before sending to the OpenAI API.

    :param text: Raw string to sanitise.
    :returns: Cleaned string safe for JSON payloads.
    :rtype: str
    """
    # Replace typographic dashes with plain hyphens
    text = text.replace("\u2014", "-").replace("\u2013", "-")
    # Strip control characters except tab (\x09) and newline (\x0a)
    text = "".join(c for c in text if c >= " " or c in "\t\n")
    return text


def _build_reranker_prompt(
    note_text: str,
    candidates: list[dict[str, Any]],
    prompt_type: str = "zero_shot",
    chart_context: str = "",
) -> tuple[str, str]:
    """
    Build system and user messages for the LLM reranker.

    :param note_text: Clinical note text to be coded.
    :param candidates: Candidate code dicts.
    :param prompt_type: ``"zero_shot"``, ``"one_shot"``, or ``"three_shot"``.
    :param chart_context: Optional chart-level summary from key notes.
    :returns: Tuple of (system_message, user_message).
    :rtype: tuple[str, str]
    """
    candidate_block = "\n".join(
        f"  [{i+1}] {c['code']} - {c['long_description']}"
        for i, c in enumerate(candidates)
    )

    system_msg = (
        "You are a certified medical coder specialising in ICD-10-CM coding.\n"
        "Select the SINGLE most appropriate active G-code from the candidates.\n\n"

        "=== WHEN TO RETURN NULL ===\n"
        "Return null when ANY of these apply:\n"
        "  * NEGATED: 'denies', 'ruled out', 'no history of', 'does not have'\n"
        "  * RESOLVED/HISTORICAL: fully treated, no current symptoms, no active "
        "treatment, 'considered resolved', 'successfully tapered and discontinued'\n"
        "  * FAMILY HISTORY ONLY: condition only in relatives, not the patient\n"
        "  * NO ACTIVE NEUROLOGICAL CONDITION: vitals only, 'Reviewed', "
        "allergies, social history, surgical history\n\n"

        "=== CODING RULES ===\n"
        "1. MODIFIERS ARE CRITICAL - use chart context if the individual note "
        "does not state the modifier explicitly:\n"
        "   * 'with fluctuations' vs 'without fluctuations' -> different codes\n"
        "   * 'with dyskinesia' vs 'without dyskinesia' -> different codes\n"
        "   * 'intractable' vs 'not intractable' -> different codes\n"
        "   * 'with status epilepticus' vs 'without' -> different codes\n\n"
        "2. MULTIPLE CONDITIONS - when several conditions appear:\n"
        "   * Code the NEW diagnosis over a longstanding chronic condition\n"
        "   * An assessment with a new finding -> code that new finding\n"
        "   * Past medical history -> code the most prominent listed condition\n\n"
        "3. DIAGNOSTIC NOTES - multiple test results:\n"
        "   * Code the PRIMARY confirmed active finding (e.g. PSG-confirmed "
        "sleep apnea > incidental NCS finding)\n\n"
        "4. SPECIFICITY - always choose the most specific available code\n\n"
        "5. USE CHART CONTEXT - if chart context is provided below, use it to "
        "resolve ambiguities that the individual note alone cannot resolve\n\n"

        "Respond ONLY with valid JSON:\n"
        '{"code": "<CODE_or_null>", "score": <float 0-1>, '
        '"justification": "<two to three sentences citing specific evidence>"}'
    )

    examples_block = ""
    if prompt_type in ("one_shot", "three_shot"):
        n = 1 if prompt_type == "one_shot" else 3
        lines = []
        for ex in _FEW_SHOT_EXAMPLES[:n]:
            ctx_line = (
                f"CHART CONTEXT: {ex['chart_context']}\n"
                if ex.get("chart_context") else ""
            )
            lines.append(
                f"NOTE: {ex['note']}\n"
                f"{ctx_line}"
                f"CANDIDATES: [{ex['code']} - {ex['description']}]\n"
                f'ANSWER: {{"code": "{ex["code"]}", "score": 0.95, '
                f'"justification": "{ex["justification"]}"}}'
            )
        examples_block = (
            "\n\n--- EXAMPLES ---\n"
            + "\n\n".join(lines)
            + "\n--- END EXAMPLES ---\n"
        )

    context_block = ""
    if chart_context:
        context_block = (
            f"\nCHART CONTEXT (use to resolve ambiguities):\n{chart_context}\n"
        )

    user_msg = (
        f"{examples_block}\n"
        f"Now code the following note.\n"
        f"{context_block}\n"
        f"NOTE:\n{note_text}\n\n"
        f"CANDIDATE CODES:\n{candidate_block}\n\n"
        f"Respond with JSON only."
    )
    return system_msg, user_msg


def llm_rerank(
    note_text: str,
    candidates: list[dict[str, Any]],
    prompt_type: str = "zero_shot",
    openai_client: OpenAI | None = None,
    chart_context: str = "",
) -> dict[str, Any]:
    """
    Use GPT-4o to select the best ICD-10 code from the candidate list.

    Confidence gating: if score < 0.4 and justification contains uncertainty
    language, override to null to avoid low-confidence false positives.

    Both the system and user messages are sanitised via :func:`_sanitize`
    before being sent to the OpenAI API to prevent ``400 BadRequestError``
    caused by em dashes and other special characters in the prompt text.

    :param note_text: Clinical note text.
    :param candidates: Retrieved candidate code dicts.
    :param prompt_type: Reranker prompt mode.
    :param openai_client: Optional pre-initialised OpenAI client.
    :param chart_context: Optional chart-level summary for context injection.
    :returns: Dict with ``code`` (str or None), ``score`` (float),
              ``justification`` (str).
    :rtype: dict[str, Any]
    """
    if not candidates:
        return {"code": None, "score": 0.0, "justification": "No candidates retrieved."}

    if openai_client is None:
        openai_client = OpenAI()

    system_msg, user_msg = _build_reranker_prompt(
        note_text, candidates, prompt_type, chart_context
    )

    response = openai_client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": _sanitize(system_msg)},
            {"role": "user", "content": _sanitize(user_msg)},
        ],
        temperature=0.0,
        max_tokens=400,
    )

    raw = response.choices[0].message.content.strip()
    raw = re.sub(r"^```(?:json)?\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw)

    try:
        result = json.loads(raw)
    except json.JSONDecodeError:
        code_m = re.search(r'"code"\s*:\s*"([^"]*)"', raw)
        score_m = re.search(r'"score"\s*:\s*([\d.]+)', raw)
        just_m = re.search(r'"justification"\s*:\s*"([^"]*)"', raw)
        result = {
            "code": code_m.group(1) if code_m else None,
            "score": float(score_m.group(1)) if score_m else 0.0,
            "justification": just_m.group(1) if just_m else raw,
        }

    if result.get("code") in (None, "null", "NULL", "", "none", "None"):
        result["code"] = None

    result["score"] = float(result.get("score", 0.0))

    _UNCERTAINTY = (
        "unclear", "ambiguous", "cannot determine", "insufficient",
        "no clear", "not enough", "cannot identify",
    )
    just_lower = result.get("justification", "").lower()
    if (
        result["code"] is not None
        and result["score"] < 0.4
        and any(w in just_lower for w in _UNCERTAINTY)
    ):
        result["code"] = None
        result["justification"] = f"[Confidence gated] {result['justification']}"

    return result


# ---------------------------------------------------------------------------
# Full Pipeline
# ---------------------------------------------------------------------------

def code_chart_notes(
    notes: list[dict[str, Any]],
    retrieval_strategy: str = "dense",
    prompt_type: str = "zero_shot",
    top_k: int = 15,
    stores: dict[str, Chroma] | None = None,
    bm25_index: "BM25Index | None" = None,
) -> list[dict[str, Any]]:
    """
    Run the full coding pipeline (retrieve -> rerank) for a list of notes.

    :param notes: List of note dicts with ``note_id``, ``title``, ``content``.
    :param retrieval_strategy: ``"dense"`` or ``"sparse"``.
    :param prompt_type: Reranker prompt variant.
    :param top_k: Candidates to retrieve before reranking (default 15).
    :param stores: Pre-built Chroma stores.
    :param bm25_index: Pre-built BM25 index.
    :returns: List of result dicts, one per note.
    :rtype: list[dict[str, Any]]
    """
    if stores is None and retrieval_strategy == "dense":
        stores = build_vector_store()
    if bm25_index is None and retrieval_strategy == "sparse":
        bm25_index = BM25Index(load_g_codes())

    chart_context = extract_chart_context(notes)
    client = OpenAI()
    results = []

    for note in notes:
        note_text = note.get("content", "")
        note_title = note.get("title", "")
        query = f"{note_title} {note_text}".strip()

        if retrieval_strategy == "dense":
            candidates = dense_retrieve(
                query,
                stores,
                k_per_cluster=5,
                top_k=top_k,
                note_title=note_title,  # <- selective multi-query
            )
        else:
            candidates = bm25_index.retrieve(query, k=top_k)

        rerank_result = llm_rerank(
            note_text, candidates, prompt_type, client, chart_context
        )

        results.append({
            "note_id": note.get("note_id", ""),
            "title": note_title,
            "candidates": [
                {
                    "code": c["code"],
                    "short_description": c.get("short_description", ""),
                    "score": c.get("score", 0.0),
                }
                for c in candidates
            ],
            "selected_code": rerank_result.get("code"),
            "similarity_score": rerank_result.get("score", 0.0),
            "justification": rerank_result.get("justification", ""),
            "retrieval_strategy": retrieval_strategy,
            "reranker_prompt_type": prompt_type,
        })

    return results