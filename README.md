# Resume–Job Matcher

LLM pipeline with retrieval, grounded evidence checks and an evaluation harness.

```
resume ─ redact ─ chunk ─┐
                         ├─ top-4 per requirement ─ LLM label + quote ─ verify ─ score
job ─ LLM extract JSON ──┘
```

## Run
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env        # add your key
streamlit run app.py
python evaluate.py          # compare the three methods
pytest                      # offline tests, no key needed
```
The first run downloads the `all-MiniLM-L6-v2` embedding model.

## LLM techniques
- **Context engineering:** each labelling call sees one requirement and four resume chunks.
- **Prompting:** explicit rubric, random data tags against prompt injection.
- **Structured output:** Pydantic validation, one retry with the error fed back.
- **Grounding:** quotes are checked in code (whitespace and curly punctuation normalised).
- **Evaluation:** agreement, Cohen's kappa, latency and tokens against two baselines.

## Scoring
met = 1, partial = 0.5, missing = 0; must-haves count double. The UI also shows a
verified-only score, where unverified quotes count as 0.

## Evaluation notes
- All sample data is made up. The labels in `data/test_set.json` are drafts:
  replace them with your own judgement before reporting results.
- All methods label the same listed requirements, so extraction quality is not scored.
- Embedding thresholds (0.55 / 0.35) are untuned. Tune them on separate data.
- Three cases are a smoke test, not a benchmark. Aim for 30 or more.

## Limitations
- Redaction is heuristic. It drops text above the first section heading, labelled
  personal fields, contacts and the name. Gender or age can still leak through
  pronouns, dates or club names, so check the redacted view.
- A real quote can still fail to support its label.
- Retrieval can miss relevant evidence.
- Not suitable for automated hiring decisions.
