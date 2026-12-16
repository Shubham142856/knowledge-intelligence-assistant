# Phase 5B · CPU search for admissions PDFs

This is an offline retrieval prototype separate from the FastAPI and Titans paths.
Use a fresh folder. Windows users can run demo/start_pdf.ps1 from that folder.
It downloads five pinned project files, creates .pdf-env with Python 3.13,
installs the PDF and embedding packages, and caches a pinned MiniLM ONNX model.
Use -LexicalOnly to omit the model and semantic dependencies. Installation needs
internet. The search code sends no document text or queries to a remote service.
Rerun the Python commands directly to avoid repeating installation.

From the installed folder in PowerShell:

    .\.pdf-env\Scripts\python.exe pdf_search.py --manifest .\fictional-campus\manifest.json
    .\.pdf-env\Scripts\python.exe pdf_search.py "D:\Policies\Brochure.pdf" "D:\Policies\Notice.pdf"
    .\.pdf-env\Scripts\python.exe pdf_search.py --method lexical "D:\Policies\Brochure.pdf"

Press Enter on a blank question to exit. Returned passages are source excerpts,
not authoritative answers. Inspect the cited physical PDF page (numbered from 1,
which can differ from printed numbering). Relevance is not confidence. Direct PDF
mode assumes you may read all supplied material. Never mix tenants or feed it
restricted files. It does not check approval, conflicts or expiry. Scans without
a text layer need OCR. Tables, unusual encodings and mixed-column text need review.
For long files, the in-memory index is rebuilt on launch.

## Reviewed records

Use the fictional manifest for schema examples. Keep the complete policy series
in the same trusted directory. Each record names the PDF, SHA-256, physical page,
exact quote with normalized whitespace, canonical policy key, tenant, group,
approval flag, integer revision and effective date. Optional expires is exclusive.
Revoked revisions should remain in history with revoked=true. Only the local
demo/public scope is supported by the CLI. Changing a PDF requires fresh review.
A hash binds bytes to the manifest but cannot authenticate its author.

The resolver sees authorized history before ranking. The highest eligible approved
revision wins. Different quotes at that revision trigger review even if the
wording is semantically similar. Withheld keys are printed at startup. A search
can still return less relevant passages on other topics. This is a staff search
tool with no learned abstention or autonomous decision authority.

## Reproduce on Python 3.13

Run inside research from a fresh checkout and dedicated virtual environment.

    python -m pip install -r pdf-requirements.txt
    python -m unittest -v test_guarded test_router test_pdf
    python pdf_demo.py --benchmark
    python pdf_search.py --prepare
    python pdf_search.py --manifest fictional-campus/manifest.json

The fixture generator refuses to overwrite an existing demo. The benchmark
compares BM25, mean-pooled normalized MiniLM embeddings and a fixed blend
(70% cosine, 30% peak-normalized lexical score). The blend was not tuned on
the second panel. On 32 answerable English questions with eight reviewed excerpts,
top-1 counts were 13, 32 and 25. On 24 other questions with full pages, counts
were 9, 23 and 16. Both prompt set and index changed, so this comparison does
not isolate the effect of headings. For “Document checklist?” semantic search
ranked the application fee above the documents page. Review cases were excluded.
These small synthetic panels measure ranking, not answer accuracy on real policies.

[Benchmark run](https://github.com/Shubham142856/knowledge-intelligence-assistant/actions/runs/49799633407)
and [per-method misses](results/phase5b.json).

[Windows launch and offline lookup](https://github.com/Shubham142856/knowledge-intelligence-assistant/actions/runs/49799697452).
