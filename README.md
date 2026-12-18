# NLP Product Search API

[![tests](https://github.com/nikolamilovic1/py_nlp_search/actions/workflows/tests.yml/badge.svg)](https://github.com/nikolamilovic1/py_nlp_search/actions/workflows/tests.yml)

A FastAPI service that turns natural-language shopping queries ("electronics under $100", "women's clothing with 4+ stars") into structured filters with a local LLM, then returns the matching products from the FakeStore API.

```mermaid
flowchart LR
    Q["Query<br/>'electronics under $100'"] --> API["FastAPI<br/>/nlp-search"]
    API --> LLM["Mistral 7B via Ollama<br/>JSON mode"]
    LLM --> V["Pydantic<br/>validation"]
    V --> G["Rule-based guards<br/>prices, categories, sort"]
    G --> F["Filter FakeStore<br/>products"]
    F --> R["Filters +<br/>matching products"]
```

## How it works

1. A local Mistral 7B model, served by Ollama in JSON mode at temperature 0.1, converts the query into a filter object: categories, keywords, price range, minimum rating and sort order.
2. Pydantic validates the model's output. Output that doesn't fit the schema becomes a clear error instead of a crash.
3. Rule-based guards fix what LLMs often get wrong. Prices written in the query ("under 100", "between 20 and 50") override the model, and unknown categories or sort values are mapped to valid ones.
4. Products are fetched from the FakeStore API and filtered in memory.

Stack: FastAPI, Pydantic, httpx, Ollama (Mistral 7B).

## Run it

You need Python 3.10+ and [Ollama](https://ollama.com). The model takes about 4.4 GB of disk and runs on a CPU (slower) or a GPU.

```bash
git clone https://github.com/nikolamilovic1/py_nlp_search.git
cd py_nlp_search
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

ollama pull mistral
uvicorn main:app --reload --port 8000
```

Try it:

```bash
curl -X POST http://localhost:8000/nlp-search \
  -H "Content-Type: application/json" \
  -d '{"query": "Show me electronics under $100"}'
```

The response holds the parsed `filters`, the `count` and the matching `results`. Interactive API docs are at http://localhost:8000/docs.

If Ollama isn't running, the API answers with status 503 and tells you how to start it.

For a web interface, run the [storefront](https://github.com/nikolamilovic1/ecommerce): a React shop whose search box calls this API and shows how each query was understood.

Settings: `OLLAMA_URL` (default `http://localhost:11434`) and `OLLAMA_MODEL` (default `mistral`).

## Tests

The tests cover price parsing, category and sort normalization, filtering and error handling. They need neither Ollama nor internet access.

```bash
pip install -r requirements-dev.txt
pytest
```

## Assumptions and limitations

- FakeStore has four categories: men's clothing, women's clothing, jewelery and electronics. Words like "shoes" map to no category and may return zero results.
- Keywords match case-insensitively across title, description and category, and all of them must match.
- "Good reviews" sorts by rating instead of setting a threshold. Only an explicit threshold ("4+ stars") sets `rating_min`.
- FakeStore is a small demo catalog, so this project shows the query-parsing approach rather than search quality at scale.

## License

The code is under the [MIT license](LICENSE).
