# Earnest RCM Independent Coding Task

Last Updated: March 2026

## Introduction

Welcome to the independent coding portion of the interview process with Earnest RCM. We love the way you think and would like to give you an opportunity to turn those thoughts into action! This task will enable us to measure how strong you are at building quality code quickly.

**Your Task**

Medical coding is the process of taking textual data from an actual patient visit to a healthcare provider (a *medical chart*) and ascribing *codes* to the diagnoses and procedures that were documented during the visit.

*Diagnoses* include the symptoms and conditions of the patient and are codified by International Classification of Diseases (ICD-10) codes. *Procedures* include what the doctor does to the patient and are codified by Current Procedural Terminology (CPT) codes.

Medical coding is traditionally a manual and error-prone process that leads to doctors losing revenue or having their claims get denied.

In the last stage of the process, you were exposed to the process of AI Medical Coding. You worked through reading and understanding the SOTA research in the space and designing an architecture that would make sense.

Now, you will build a minimum viable product (MVP) in Python that solves this problem and ascribes diagnosis codes (ICD-10) for an example medical chart. There are three main services you will work on:

1. An API to upload, manage, and code medical charts using Django
2. A retrieval-augmented AI coding service using LangChain and Chroma
3. A Python script to test your API

This is a microcosm of the technology we've built out here at Earnest.

**Rules**

- This is an independent, open-book, open-internet coding task. Use whatever resources you like. However, you *may not* otherwise discuss, share, or collaborate on this task with any other individual. Any violation of this policy will result in disqualification.
- You are not only allowed but *encouraged* to use AI tools in developing your code. This includes, but is not limited to: OpenAI models/ChatGPT, Claude/Claude Code, Gemini, Cursor.
    - If you have any concerns regarding access or are in need of financial assistance, please contact us (see below).
- While you may develop your code on separate branches, only the latest commit on either the `main` or `master` branch of your submitted GitHub repository will be evaluated.
- Startups are all about handling messy, unstructured tasks. The instructions provided are intentionally vague. While you have been given a blueprint repository to start building, it's up to you to decide how the code should be written and structured. If you need support or clarification, contact us (see below).

**Submission and Deadline**

You must reply to the email containing this task with a link to a public GitHub repository of your code **no later than** **24 hours after receipt**. No commits made after this deadline will be evaluated.

That being said, in startups the biggest advantage is speed of execution. To reflect this, **the earlier the task is submitted before the deadline, the more favorably it will be evaluated.** Keep in mind, however, that quality of code is just as important.

**Next Steps**

Once you have submitted your code, we will review it for completeness, quality, accuracy, and efficiency. If we think you're a great fit, we'll invite you for a **final-round onsite at our office in midtown NYC** where you'll work with our production codebase and real healthcare data.

**Contact**

We encourage you to reach out to us if you're stuck or need anything. If you have any questions or concerns, please reach out to:

Rohan Kulkarni

Text: (908) 552-8307

Email: [rohan@earnestrcm.com](mailto:rohan@earnestrcm.com)

**Good luck!**

---

## Step 1: Setup

You have been provided a blueprint codebase that will enable you to get started quickly.

1. **Clone the repository here:** https://github.com/Earnest-RCM/ai-coding-mvp.git
2. **Follow the instructions to install `task` and `uv` for your device, if not already configured:**

    https://taskfile.dev/docs/installation

    https://docs.astral.sh/uv/getting-started/installation/

3. **Run `uv sync` to configure the Python virtual environment.**

    If you decide to use any additional libraries or packages, feel free to add them using `uv add` or otherwise.

4. **Familiarize yourself with the structure of the repository:**

```
.
├── ai_coding_app/
│   ├── ai_coding_app/       ## Django project, do not modify
│   │   └── <files>
│   ├── app/                 ## Django app, most development will be here
│   │   ├── __init__.py
│   │   ├── admin.py
│   │   ├── apps.py
│   │   ├── migrations/
│   │   ├── models.py        ## Build schemas to interact with Django SQLite
│   │   ├── tests.py
│   │   ├── urls.py          ## Build URL endpoints
│   │   └── views.py         ## Build endpoint views and logic
│   ├── db.sqlite3           ## SQLite DB for storing data
│   └── manage.py
├── data/
│   ├── g_codes.csv          ## Input: ICD-10 medical codes (category G)
│   ├── gold_standard.json   ## Input: gold standard code annotations for evaluation
│   └── medical_chart.txt    ## Input: an example medical chart
├── outputs/                 ## Do not modify
├── scripts/
│   └── test_api_script.py   ## Build script to test your application
├── taskfile.yaml            ## Do not modify
├── pyproject.toml           ## Managed by uv, handles packages and libraries
└── uv.lock                  ## Managed by uv, handles packages and libraries
```

5. **Verify your setup**

    The repository already contains an example endpoint, model, and some test data stored in the SQLite database. You can see this implementation in `app/`.

    1. Verify you can run the API by running `task run-local` in your terminal.

        You should see that the Django server has started on `127.0.0.1:8000` with no issues.

    2. While your API is running, open a separate terminal tab. Verify your repo works by running `task test-api`.

        You should see the output generated with the test output from the database at the top:

        ```
        ##### OUTPUT GENERATION #####

        Test Output:

        [{'id': 1, 'field1': 'hello world!', 'field2': 123}]

        --------------------------------
        ```

        All the output underneath will have `None` values. Your responsibility is to build everything required so that output is printed for all of those items.

---

## Step 2: Build

### Chart Ingestion and Storage

The first capability you need to build is the ability for the application to process, schematize, and store medical charts. Specifically, you should transform and upload the sample medical chart given in `data/medical_chart.txt`.

The medical chart is a collection of *notes*, each note having a title in all caps, a unique note ID, and the content of what the doctor documented for the patient. You should make a design decision on a relational schema and store this data in the SQLite relational database. You will have to implement the schema in `models.py` and `migrations` to support this functionality.

*Note: The exact normalization strategy, field names, and schema design are up to you. Be prepared to justify your design decisions.*

Because the input data is a text file, you will have to somehow transform it so that you can perform the upload using an API endpoint (see `transform_chart_to_json()` below).

**Implement the following API endpoints:**

1. **GET /app/chart-schema**

    Output: JSON object of the schema of how the charts are stored in the SQLite database

2. **POST /app/upload-chart**

    Input: a JSON object of a chart to upload into the SQLite database. Ensure that this operation is idempotent with whatever implementation you deem necessary.

    Output: JSON object like the following:

    ```
    {
        "message": "Successfully uploaded chart to SQLite database!",
        "count": <total-integer-number-of-items-in-SQLite-database>
    }
    ```

3. **GET /app/charts**

    Output: JSON object of all charts stored in the SQLite database

---

### Chart Coding

For the purposes of this task, you will only have to code the chart with ICD-10 category G codes (pertaining to diseases of the nervous system). You can find a CSV with all of applicable codes, including their descriptions and other metadata, in `data/g_codes.csv`. The general flow will be to store *embeddings* (i.e., numerical vector representations) of the codes in one or many collections (i.e., "tables") in a vector database. Then, for notes in a chart that are embedded by the same embedding model, candidate codes are retrieved using a method called *semantic search*, also colloquially known as *similarity search* or *vector search* (see documentation and resources below).

**Clustering and Vector Store**

First, you must build a vector store of all the applicable ICD-10 codes. Your vector store may include one or many collections. Use LangChain as your framework and locally-running Chroma DB as your vector store (see documentation and resources below). Feel free to use OpenAI's `text-embedding-3-large` as your embedding model. Ensure to persist the Chroma DB locally so that you don't have to keep building your store every time you run your application.

If you skim the G-codes, you will notice that they are organized into clusters. For example, codes G000-G039 are all meningitis-related diagnoses; G40-G40919 are all epilepsy-related diagnoses. Make a design decision for an effective way to cluster and store these codes in Chroma. You may use as simple or complex of a technique as you would like (if you Google, you will find that there is a lot of research in clustering methods), but keep in mind that simpler techniques are generally faster to implement and may even provide better results. Be prepared to justify your design decisions.

Once you've initiated your Chroma DB, add each code as a `Document` into your clustered collection(s), where the `page_content` is the `long_description` of that code. Once you've added all the documents, you're ready to code the chart!

**Coding**

Implement the actual functionality to code the chart. Use the input of the specified chart to pull all notes pertaining to that chart from your SQLite DB. For each note in the chart, you must implement and compare **two distinct retrieval strategies**:

1. **Dense retrieval** — semantic/vector search using your Chroma vector store and embeddings, as described above.
2. **Sparse retrieval (BM25)** — keyword-based retrieval using the BM25 algorithm (e.g., using the `rank-bm25` Python library). Note: `rank-bm25` performs no text preprocessing on its own — you must handle tokenization, lowercasing, stopword removal, and optionally stemming before passing text to the BM25 index. Your preprocessing choices are a design decision; be prepared to justify them.

For each strategy, run the full coding pipeline (retrieve → rerank → evaluate against the gold standard). Report the results of both in your README and discuss which performed better and why.

**Reranking**

Once you have retrieved candidate codes for a given note using either strategy, use an LLM call to rerank them and select the single best code. Your LLM call should take the note text and the list of candidate codes (with their descriptions) as context and return the most appropriate code along with a brief justification.

You must implement and ablate **three versions** of the reranker prompt:

1. **Zero-shot** — no in-context examples; the LLM relies entirely on its priors
2. **1-shot** — one example of a note → ICD-10 code pair provided in the prompt
3. **3-shot** — three examples of note → ICD-10 code pairs provided in the prompt

The examples you provide for 1-shot and 3-shot must be invented by you from your own domain knowledge or synthesized from context. **Do not use entries from `data/gold_standard.json` as your examples** — doing so would introduce train/test leakage and invalidate your evaluation. In your README, justify your choice of examples and discuss whether example quality affected the results.

For each prompt configuration, evaluate against the gold standard and report precision, recall, and F1. Discuss which configuration performed best and why.

The final output for each note should include:
- The candidate codes retrieved before reranking (from the strategy used)
- The final selected code and its score after reranking
- The LLM's justification for the selection

*Note on ICD-10 coding rules: In medical coding, an active diagnosis code is only assigned to a condition that is **currently active and present** at the time of the visit. This has several implications for the chart:*

- *A **negated condition** (e.g., "Patient denies meningitis") must not receive an active code — the clinician is explicitly ruling it out.*
- *A **resolved or historical condition** (e.g., a diagnosis that was treated and is documented as fully resolved with no current symptoms or active treatment) must not receive an active G code. Resolved conditions are captured using personal history Z codes (e.g., Z87.39), which are outside the scope of this task — so the correct output for such a note is no G code at all.*
- *A **family history note** documents conditions in relatives, not the patient — these use family history Z codes (e.g., Z82.0), not the condition's own G code.*

*The chart contains examples of all three scenarios. A correct pipeline must distinguish between active diagnoses and historical/negated/family-history documentation and return no G code where none is clinically appropriate. In your README, describe how your system identifies and handles each of these cases.*

**Code Output Storage**

To add persistence and traceability to your coding results, you will now store the generated codes in the SQLite database. This requires designing a normalized relational schema that captures the many-to-many relationship between notes and ICD-10 codes. The schema should capture:

- The ICD-10 code itself
- The assignment relationship between the note and code identifiers
- Similarity score
- Record creation timestamp

Implement this schema in `models.py` and create the necessary migrations.

*Note: The exact normalization strategy, field names, and schema design are up to you. Be prepared to justify your design decisions.*

**Implement the following API endpoints:**

1. **POST /app/code-chart**

    Input: a JSON object that somehow specifies which chart to code

    Output: a JSON object with a list of ICD-10 codes ascribed to that chart, their similarity scores, candidate codes considered before reranking, and the LLM's justification for each selection

    Additional functionality: include a parameter to optionally persist the code assignments to the SQLite database. Link each note to its assigned code with the corresponding similarity score.

---

### Coding Evaluation

A gold standard annotation file has been provided in `data/gold_standard.json`. It contains the correct ICD-10 G codes for a subset of notes in the chart. You should not modify this file.

ICD-10 codes are hierarchical — for example, G56 (mononeuropathies of upper limb) → G56.0 (carpal tunnel syndrome) → G56.03 (bilateral). A more specific code is always preferable to a parent category code. The gold standard uses the most specific correct code for each annotated note.

Use this file to evaluate the quality of your coding pipeline. Specifically, implement `evaluate_coding_accuracy()` in the test script (see Step 3) that:

1. Calls your `/app/code-chart` endpoint to retrieve assigned codes
2. Compares the assigned codes against the gold standard annotations using **two scoring modes**:
   - **Exact match** — full credit (1.0) only when the predicted code matches the gold standard exactly
   - **Hierarchical** — partial credit based on the `scoring` weights in `gold_standard.json`: exact match = 1.0, one hierarchy level up = 0.5, two levels up = 0.25, no match = 0.0. For notes annotated with `null` (no active code should be assigned), predicting any code scores 0.0.
3. Computes and returns precision, recall, and F1 under both scoring modes

Report both sets of metrics in your `README.md` and include a discussion of what the gap between exact-match and hierarchical F1 reveals about your pipeline's specificity behavior.

---

## Step 3: Test

Build a script that tests the functionality of your application. A blueprint script has already been made for you in `scripts/test_api_script.py`.

*Do not* add any parameters into the definitions/signatures of these functions. Any paths, specifications, settings, hyperparameters, or configurations you decide are applicable should be hardcoded inside of the function logic.

**Implement the following functions:**

1. **get_chart_schema()**

    Description: should call the `GET /app/chart-schema` endpoint

    Output: the API response

2. **transform_chart_to_json()**

    Description: This function should process the raw `data/medical_chart.txt` file and transform it into the schema that you designed to store the chart and its contained notes.

    Output: a JSON object of the transformed chart

3. **upload_chart()**

    Description: should call `transform_chart_to_json()` and the `POST /app/upload-chart` endpoint

    Output: the API response

4. **list_charts()**

    Description: should call the `GET /app/charts` endpoint

    Output: the API response

5. **code_chart()**

    Description: should call the `POST /app/code-chart` endpoint and persist results to the database

    Output: the API response

6. **evaluate_coding_accuracy()**

    Description: should load `data/gold_standard.json` and compare the results of `code_chart()` against the gold standard annotations. Compute precision, recall, and F1 under both exact-match and hierarchical scoring modes.

    Output: a dictionary with exact-match and hierarchical precision, recall, and F1 scores

7. **compare_reranker_prompts()**

    Description: should run the coding pipeline three times — once each with the zero-shot, 1-shot, and 3-shot reranker prompt — and evaluate each against the gold standard. The examples used in the 1-shot and 3-shot prompts must not come from `data/gold_standard.json`.

    Output: a dictionary with keys `zero_shot`, `one_shot`, and `three_shot`, each containing precision, recall, and F1 for that prompt configuration

Run your API like this:

```
$> task run-local
```

In a separate terminal, run your test script like this:

```
$> task test-api
```

When running the test script, the output for each of the implemented functions should populate and print to terminal.

---

## Step 4: Documentation

Ensure that every class/method/function you implement is documented analogous to the Python Sphinx documentation protocol (i.e., with triple quote descriptions, `:param:`, `:returns:` and `:rtype:` keys, etc.). See the `TestModel` and `TestView` classes as well as the functions in `scripts/test_api_script.py` as a reference.

*Note: This does not have to be perfect, but ensure that the knowledgeable reader can effectively navigate your codebase and understand what is going on.*

Update the `README.md` with a description of your codebase and API structure, how it works, and usage instructions. Include the following:

- A description of your clustering strategy and why you chose it
- A comparison of your dense retrieval and BM25 sparse retrieval strategies: implementation details, preprocessing decisions for BM25, and which performed better on the gold standard and why
- A description of your reranking implementation and how you designed the LLM prompt
- Your few-shot ablation results (zero-shot vs. 1-shot vs. 3-shot P/R/F1), your choice of in-context examples, and your interpretation of the results
- Both exact-match and hierarchical F1 scores from `evaluate_coding_accuracy()`, and what the gap between them reveals about your pipeline's specificity
- How your system handles negated conditions, historically resolved conditions, and the adversarial note — and whether it correctly assigns no active code to the adversarial note
- For the two schemas you implemented (the chart schema and the code output schema), a brief paragraph justifying your design decisions for their structures

---

## Resources and Tips

- Use the `scripts/test_api_script.py` to your advantage as you develop the API. You can use the methods to test whether each of your endpoints is working and debug using any `print()` statements or otherwise.
- Resources for Django + SQLite
    - https://medium.com/django-unleashed/django-project-structure-a-comprehensive-guide-4b2ddbf2b6b8
    - https://sites.google.com/view/web-development-bloge/python/how-to-use-django-with-sqlite-database
    - https://medium.com/@codewithbushra/using-sqlite-as-a-database-backend-in-django-projects-code-with-bushra-d23e3100686e
- Resources for Embeddings, Vector DBs, and Vector Search
    - https://huggingface.co/blog/qdrddr/what-are-embeddings-and-vector-databases
    - https://www.pinecone.io/learn/what-is-similarity-search/
- Resources for LangChain + Chroma:
    - https://docs.langchain.com/oss/python/integrations/vectorstores/chroma
- Resources for BM25 Sparse Retrieval:
    - https://github.com/dorianbrown/rank_bm25 (`rank-bm25` Python library)
    - Note: `rank-bm25` performs no text preprocessing — you must implement tokenization, lowercasing, stopword removal, etc. yourself
- Do NOT modify:
    - any files in `ai_coding_app/ai_coding_app/`
    - any files with the following:

    ```
    #### #! DO NOT MODIFY THIS FILE #! ####
    ```

    - any sections which have the following delimiters:

    ```
    #### #! DO NOT MODIFY THIS CODE #! ####

    <do not modify any code here>

    #### #! END OF DO NOT MODIFY THIS CODE #! ####
    ```

    - any files in the `data` directory (you may manipulate these programmatically to perform transformations and uploads but do not change the contents of the actual files)
