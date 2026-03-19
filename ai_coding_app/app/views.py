from django.shortcuts import render
from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework.request import Request
from rest_framework import status
from .models import TestModel

#### #! DO NOT MODIFY THIS CODE #! ####

class TestView(APIView):
    """
    This is a test view for the app. It returns a list of all the records in the TestModel.
    """

    def get(self, request: Request) -> Response :
        f"""
        Get all the records from the TestModel and return them as a list of dictionaries.

        :param request: The HTTP request object.

        :return: A JSON response containing the list of records.
        :rtype: Response
        """
        records = TestModel.objects.all()
        return Response([record.to_dict() for record in records], status=status.HTTP_200_OK)

#### #! END OF DO NOT MODIFY THIS CODE #! ####

# Create your views here.

import json
from typing import Any
from .models import MedicalChart, ChartNote, ICD10Code, CodeAssignment
from .coding_service import (
    build_vector_store,
    BM25Index,
    load_g_codes,
    code_chart_notes,
)

# Module-level caches — built once per Django process lifetime
_VECTOR_STORES: dict | None = None
_BM25_INDEX: BM25Index | None = None


def _get_vector_stores() -> dict:
    """
    Lazily build and cache the Chroma vector stores.
 
    :returns: Dict mapping cluster name → ``Chroma`` store.
    :rtype: dict
    """
    global _VECTOR_STORES
    if _VECTOR_STORES is None:
        _VECTOR_STORES = build_vector_store()
    return _VECTOR_STORES
 
 
def _get_bm25_index() -> BM25Index:
    """
    Lazily build and cache the BM25 index.
 
    :returns: Initialised ``BM25Index`` instance.
    :rtype: BM25Index
    """
    global _BM25_INDEX
    if _BM25_INDEX is None:
        _BM25_INDEX = BM25Index(load_g_codes())
    return _BM25_INDEX
 
 
class ChartSchemaView(APIView):
    """
    Return a JSON description of the relational schema used to store charts.
 
    This is a read-only endpoint that requires no request body.  The schema
    reflects the ``MedicalChart`` and ``ChartNote`` Django models.
 
    **GET /app/chart-schema/**
 
    :returns: JSON object with ``schema`` key describing each model's fields.
    """
 
    def get(self, request: Request) -> Response:
        """
        Handle GET /app/chart-schema/.
 
        :param request: Django HTTP request.
        :returns: DRF Response with schema description.
        :rtype: Response
        """
        schema = {
            "MedicalChart": {
                "id": "integer (auto primary key)",
                "chart_id": "string (unique business identifier, e.g. 'case12')",
                "patient_name": "string (optional)",
                "source_filename": "string (optional)",
                "created_at": "datetime (UTC, auto-set on creation)",
            },
            "ChartNote": {
                "id": "integer (auto primary key)",
                "chart": "foreign key → MedicalChart.id",
                "note_id": "string (unique within chart, e.g. 'note-hpi-case12')",
                "title": "string (ALL-CAPS section heading, e.g. 'HPI')",
                "content": "text (free-text body of the note)",
                "sequence": "integer (position within chart, 0-indexed)",
            },
            "ICD10Code": {
                "id": "integer (auto primary key)",
                "code": "string (unique, no dots, e.g. 'G20A2')",
                "short_description": "string",
                "long_description": "text",
                "category_prefix": "string (first 3 chars, e.g. 'G20')",
                "valid_for_transaction": "boolean",
            },
            "CodeAssignment": {
                "id": "integer (auto primary key)",
                "note": "foreign key → ChartNote.id",
                "icd_code": "foreign key → ICD10Code.id (nullable)",
                "similarity_score": "float (reranker confidence, 0–1)",
                "retrieval_strategy": "string ('dense' | 'sparse')",
                "reranker_prompt_type": "string ('zero_shot' | 'one_shot' | 'three_shot')",
                "candidates": "JSON list of candidate code dicts",
                "justification": "text (LLM reasoning)",
                "created_at": "datetime (UTC, auto-set on creation)",
            },
        }
        return Response({"schema": schema}, status=status.HTTP_200_OK)
 
 
class UploadChartView(APIView):
    """
    Idempotently ingest a medical chart into the SQLite database.
 
    Idempotency is achieved via ``get_or_create`` on ``MedicalChart.chart_id``
    and ``unique_together`` on ``(chart, note_id)`` for notes.  Re-uploading
    the same chart is safe and produces no duplicate rows.
 
    **POST /app/upload-chart/**
 
    Expected request body::
 
        {
            "chart_id": "case12",
            "patient_name": "John Doe",       // optional
            "source_filename": "chart.txt",   // optional
            "notes": [
                {
                    "note_id": "note-hpi-case12",
                    "title": "HPI",
                    "content": "68-year-old male ...",
                    "sequence": 0
                },
                ...
            ]
        }
 
    :returns: JSON with ``message`` and ``count`` (total notes for this chart).
    """
 
    def post(self, request: Request) -> Response:
        """
        Handle POST /app/upload-chart/.
 
        :param request: Django HTTP request with JSON body.
        :returns: DRF Response with success message and note count.
        :rtype: Response
        """
        data = request.data
        if not data:
            return Response(
                {"error": "Invalid or empty JSON body."},
                status=status.HTTP_400_BAD_REQUEST,
            )
 
        chart_id = data.get("chart_id")
        if not chart_id:
            return Response(
                {"error": "'chart_id' is required."},
                status=status.HTTP_400_BAD_REQUEST,
            )
 
        chart, _ = MedicalChart.objects.get_or_create(
            chart_id=chart_id,
            defaults={
                "patient_name": data.get("patient_name", ""),
                "source_filename": data.get("source_filename", ""),
            },
        )
 
        for i, note_data in enumerate(data.get("notes", [])):
            note_id = note_data.get("note_id", f"note-{i+1:03d}-{chart_id}")
            ChartNote.objects.get_or_create(
                chart=chart,
                note_id=note_id,
                defaults={
                    "title": note_data.get("title", ""),
                    "content": note_data.get("content", ""),
                    "sequence": note_data.get("sequence", i),
                },
            )
 
        count = ChartNote.objects.filter(chart=chart).count()
        return Response(
            {
                "message": "Successfully uploaded chart to SQLite database!",
                "count": count,
            },
            status=status.HTTP_200_OK,
        )
 
 
class ListChartsView(APIView):
    """
    Return all stored charts together with their embedded notes.
 
    **GET /app/charts/**
 
    :returns: JSON with a ``charts`` list; each entry contains chart metadata
              and a ``notes`` sub-list.
    """
 
    def get(self, request: Request) -> Response:
        """
        Handle GET /app/charts/.
 
        :param request: Django HTTP request.
        :returns: DRF Response listing all charts and notes.
        :rtype: Response
        """
        charts = []
        for chart in MedicalChart.objects.prefetch_related("notes").all():
            charts.append({
                **chart.to_dict(),
                "notes": [note.to_dict() for note in chart.notes.all()],
            })
        return Response({"charts": charts}, status=status.HTTP_200_OK)
 
 
class CodeChartView(APIView):
    """
    Run the AI coding pipeline on a stored chart and return ICD-10 assignments.
 
    **POST /app/code-chart/**
 
    Expected request body::
 
        {
            "chart_id": "case12",
            "retrieval_strategy": "dense",   // "dense" | "sparse" (default: "dense")
            "prompt_type": "zero_shot",      // "zero_shot"|"one_shot"|"three_shot"
            "persist": true,                 // optional, default false
            "top_k": 10                      // optional, default 10
        }
 
    :returns: JSON with ``chart_id``, ``retrieval_strategy``, ``prompt_type``,
              and ``results`` list — one entry per note.
    """
 
    def post(self, request: Request) -> Response:
        """
        Handle POST /app/code-chart/.
 
        :param request: Django HTTP request with JSON body.
        :returns: DRF Response with coding results for each note.
        :rtype: Response
        """
        data = request.data
        chart_id = data.get("chart_id")
        if not chart_id:
            return Response(
                {"error": "'chart_id' is required."},
                status=status.HTTP_400_BAD_REQUEST,
            )
 
        try:
            chart = MedicalChart.objects.prefetch_related("notes").get(
                chart_id=chart_id
            )
        except MedicalChart.DoesNotExist:
            return Response(
                {"error": f"Chart '{chart_id}' not found."},
                status=status.HTTP_404_NOT_FOUND,
            )
 
        retrieval_strategy = data.get("retrieval_strategy", "dense")
        prompt_type = data.get("prompt_type", "zero_shot")
        persist = bool(data.get("persist", False))
        top_k = int(data.get("top_k", 10))
 
        notes = list(chart.notes.order_by("sequence"))
        note_dicts = [
            {"note_id": n.note_id, "title": n.title, "content": n.content}
            for n in notes
        ]
 
        stores = _get_vector_stores() if retrieval_strategy == "dense" else None
        bm25_idx = _get_bm25_index() if retrieval_strategy == "sparse" else None
 
        coding_results = code_chart_notes(
            notes=note_dicts,
            retrieval_strategy=retrieval_strategy,
            prompt_type=prompt_type,
            top_k=top_k,
            stores=stores,
            bm25_index=bm25_idx,
        )
 
        if persist:
            _persist_results(notes, coding_results)
 
        return Response(
            {
                "chart_id": chart_id,
                "retrieval_strategy": retrieval_strategy,
                "prompt_type": prompt_type,
                "results": coding_results,
            },
            status=status.HTTP_200_OK,
        )
 
 
def _persist_results(
    notes: list[ChartNote],
    coding_results: list[dict[str, Any]],
) -> None:
    """
    Save coding results to the ``CodeAssignment`` table.
 
    Existing assignments for the same ``(note, strategy, prompt_type)``
    combination are deleted before inserting, keeping the table clean across
    repeated runs.
 
    :param notes: Ordered list of ``ChartNote`` ORM instances.
    :param coding_results: Pipeline output aligned by index with ``notes``.
    """
    note_map = {n.note_id: n for n in notes}
 
    for result in coding_results:
        note = note_map.get(result["note_id"])
        if note is None:
            continue
 
        strategy = result.get("retrieval_strategy", "dense")
        prompt_type = result.get("reranker_prompt_type", "zero_shot")
 
        # Delete stale assignments for this configuration
        CodeAssignment.objects.filter(
            note=note,
            retrieval_strategy=strategy,
            reranker_prompt_type=prompt_type,
        ).delete()
 
        selected_code_str = result.get("selected_code")
        icd_obj = None
        if selected_code_str:
            icd_obj, _ = ICD10Code.objects.get_or_create(
                code=selected_code_str,
                defaults={
                    "short_description": "",
                    "long_description": "",
                    "category_prefix": selected_code_str[:3] if len(selected_code_str) >= 3 else "",
                },
            )
 
        CodeAssignment.objects.create(
            note=note,
            icd_code=icd_obj,
            similarity_score=result.get("similarity_score", 0.0),
            retrieval_strategy=strategy,
            reranker_prompt_type=prompt_type,
            candidates=result.get("candidates", []),
            justification=result.get("justification", ""),
        )