from django.db import models

#### #! DO NOT MODIFY THIS CODE #! ####

class TestModel(models.Model):
    """
    This is a test model for the app. An example record has been created in the native SQLite database.

    Attributes:
        field1 (str): A string field
        field2 (int): An integer field
    """

    field1 = models.CharField(max_length=100)
    field2 = models.IntegerField()

    def __str__(self) -> str:
        f"""
        Return the string representation of the model instance.

        :return: The string representation of the model instance.
        :rtype: str
        """
        return self.field1

    def to_dict(self) -> dict:
        f"""
        Convert the model instance to a dictionary for JSON serialization.

        :return: The dictionary representation of the model instance.
        :rtype: dict
        """
        return {
            'id': self.id,
            'field1': self.field1,
            'field2': self.field2,
        }

#### #! END OF DO NOT MODIFY THIS CODE #! ####


class MedicalChart(models.Model):
    """
    Top-level container representing a single medical chart / patient encounter.

    The ``chart_id`` is extracted from the source file (e.g. ``case12``) and is
    marked unique so that re-uploading the same chart is fully idempotent.

    chart_id: Business-level identifier parsed from note IDs (e.g. ``case12``).
    patient_name: Optional patient name extracted from the chart header.
    source_filename: Original filename kept for traceability.
    created_at: UTC timestamp of first ingestion (auto-set on creation).
    """

    chart_id = models.CharField(max_length=200, unique=True)
    patient_name = models.CharField(max_length=300, blank=True, default="")
    source_filename = models.CharField(max_length=500, blank=True, default="")
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self) -> str:
        """
        Return string representation.
        """
        return f"MedicalChart(chart_id={self.chart_id})"

    def to_dict(self) -> dict:
        """
        Serialize chart metadata (without notes) to a dictionary.
        """
        return {
            "id": self.id,
            "chart_id": self.chart_id,
            "patient_name": self.patient_name,
            "source_filename": self.source_filename,
            "created_at": self.created_at.isoformat(),
        }


class ChartNote(models.Model):
    """
    A single note (section) within a `MedicalChart`.

    Notes are the atomic unit of analysis — the coding pipeline processes each
    note independently.  The `unique_together` constraint on `(chart, note_id)`
    ensures idempotent re-uploads: re-sending the same chart never creates
    duplicate notes.

    chart: FK to the parent `MedicalChart`.
    note_id: Identifier from the source file (e.g. `note-hpi-case12`).
    title: ALL-CAPS section heading (e.g. ``HPI``).
    content: Full free-text body of the note.
    sequence: Integer position within the chart (0-indexed), used for deterministic ordering.
    """

    chart = models.ForeignKey(
        MedicalChart, on_delete=models.CASCADE, related_name="notes"
    )
    note_id = models.CharField(max_length=200)
    title = models.CharField(max_length=500)
    content = models.TextField()
    sequence = models.PositiveIntegerField(default=0)

    class Meta:
        unique_together = ("chart", "note_id")
        ordering = ["sequence"]

    def __str__(self) -> str:
        """
        Return string representation.
        """
        return f"ChartNote(note_id={self.note_id}, title={self.title[:40]})"

    def to_dict(self) -> dict:
        """
        Serialize note to a dictionary.
        """
        return {
            "id": self.id,
            "chart_id": self.chart.chart_id,
            "note_id": self.note_id,
            "title": self.title,
            "content": self.content,
            "sequence": self.sequence,
        }


class ICD10Code(models.Model):
    """
    Reference table for ICD-10 G-codes loaded from `data/g_codes.csv`.

    Normalising codes into their own table means long descriptions are stored
    once and reused across many ``CodeAssignment`` rows.

    Note: codes are stored without dots exactly as they appear in the CSV
    (e.g. ``G20A2``).  The gold standard uses dots (e.g. ``G20.A2``); the
    comparison layer strips dots before matching.

    code: ICD-10 code string as in the CSV (e.g. ``G20A2``).
    short_description: Abbreviated description from the CSV.
    long_description: Full clinical description; used as the embedding source.
    category_prefix: First 3 characters of the code (e.g. ``G20``), used for cluster routing into Chroma.
    valid_for_transaction: Whether the code is billable (``valid_for_transaction=1`` in the CSV).
    """

    code = models.CharField(max_length=20, unique=True)
    short_description = models.CharField(max_length=500, blank=True, default="")
    long_description = models.TextField(blank=True, default="")
    category_prefix = models.CharField(max_length=10, blank=True, default="")
    valid_for_transaction = models.BooleanField(default=True)

    class Meta:
        ordering = ["code"]

    def __str__(self) -> str:
        """
        Return string representation.

        :return: String representation of the ICD-10 code.
        :rtype: str
        """
        return f"ICD10Code({self.code})"


class CodeAssignment(models.Model):
    """
    Records the AI pipeline's assignment of an ICD-10 code to a ``ChartNote``.

    A ``null`` ``icd_code`` FK correctly represents notes where the pipeline
    determined no active G-code should be assigned (negated, historically
    resolved, or family-history notes).

    Storing ``retrieval_strategy`` and ``reranker_prompt_type`` here enables
    ablation queries without separate tables: you can compare dense vs. sparse
    or zero-shot vs. few-shot results with a simple filter.

    :param note: FK to the ``ChartNote`` being coded.
    :param icd_code: FK to the assigned ``ICD10Code`` (nullable when no G-code applies).
    :param similarity_score: Confidence score from the reranker LLM (0–1).
    :param retrieval_strategy: ``"dense"`` or ``"sparse"`` — which pipeline variant
                               produced the candidates.
    :param reranker_prompt_type: ``"zero_shot"``, ``"one_shot"``, or ``"three_shot"``.
    :param candidates: JSON list of candidate codes considered before reranking.
    :param justification: LLM's free-text reasoning for the selected code.
    :param created_at: UTC timestamp of record creation (auto-set).
    """

    RETRIEVAL_CHOICES = [("dense", "Dense (vector)"), ("sparse", "Sparse (BM25)")]
    PROMPT_CHOICES = [
        ("zero_shot", "Zero-shot"),
        ("one_shot", "One-shot"),
        ("three_shot", "Three-shot"),
    ]

    note = models.ForeignKey(
        ChartNote, on_delete=models.CASCADE, related_name="code_assignments"
    )
    icd_code = models.ForeignKey(
        ICD10Code,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="assignments",
    )
    similarity_score = models.FloatField(default=0.0)
    retrieval_strategy = models.CharField(
        max_length=20, choices=RETRIEVAL_CHOICES, default="dense"
    )
    reranker_prompt_type = models.CharField(
        max_length=20, choices=PROMPT_CHOICES, default="zero_shot"
    )
    candidates = models.JSONField(default=list)
    justification = models.TextField(blank=True, default="")
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self) -> str:
        """
        Return string representation.

        :return: String representation of the assignment.
        :rtype: str
        """
        code_str = self.icd_code.code if self.icd_code else "None"
        return f"CodeAssignment(note={self.note.note_id}, code={code_str})"

    def to_dict(self) -> dict:
        """
        Serialize assignment to a dictionary.

        :return: Dictionary of assignment fields.
        :rtype: dict
        """
        return {
            "id": self.id,
            "note_id": self.note.note_id,
            "icd_code": self.icd_code.code if self.icd_code else None,
            "similarity_score": self.similarity_score,
            "retrieval_strategy": self.retrieval_strategy,
            "reranker_prompt_type": self.reranker_prompt_type,
            "candidates": self.candidates,
            "justification": self.justification,
            "created_at": self.created_at.isoformat(),
        }