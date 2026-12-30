# Connected Knowledge Lab

**Embeddings find what is similar. Ontologies reveal what is connected. The combination makes knowledge actionable.**

An open reference implementation for ontology-driven, graph-enriched knowledge retrieval across heterogeneous enterprise artifacts (documents, accelerators, software, videos, repositories).

Companion proof-of-concept to the Medium article:

> **Beyond Embeddings: From Enterprise Search to Connected Knowledge**  
> Why ontologies, semantic tagging and knowledge graphs deserve a place in modern AI retrieval architectures.

*(Article link to be added upon publication)*

## What this demonstrates

- Hybrid retrieval combining TF-IDF cosine similarity (or optional dense embeddings) with explicit semantic relationships from an RDF/SKOS ontology.
- How graph traversal can recover relevant assets that pure lexical/vector similarity misses (including assets with zero similarity scores).
- Privacy-mode filtering as a simple policy constraint.
- Interactive ontology explorer, semantic tagging studio (with human review), asset catalogue, and discovery paths.
- Local RDFLib SPARQL + optional GraphDB adapter.

All data is synthetic and company-neutral. No real healthcare records or proprietary content.

## Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:8765

The server binds to loopback only. No LLM API key required.

## Optional: dense embeddings

```bash
pip install sentence-transformers
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2 python app.py
```

## Optional: GraphDB backend

1. Create a repository named `knowledge` in GraphDB Workbench and import `knowledge.ttl`.
2. Launch with:
   ```bash
   GRAPHDB_ENDPOINT=http://localhost:7200/repositories/knowledge python app.py
   ```

## Key files

- `app.py` — Python backend (HTTP server, retrieval, SPARQL, tagging)
- `index.html` — Responsive web portal (discovery, explorer, tagging studio, catalogue, copilot launcher)
- `knowledge.ttl` — RDF/SKOS ontology + synthetic knowledge assets (includes proposed `skos:relatedMatch` to MeSH D008498)
- `requirements.txt`

New annotations are persisted to `annotations.ttl` (gitignored). Delete it to reset.

## Architecture (simplified)

Content assets → Semantic enrichment (concepts, relationships, provenance) → RDF graph (GraphDB / RDFLib) + Vector index → Hybrid retrieval orchestrator (concept linking + graph expansion + ranking + policy filtering) → Semantic Context Compiler (minimum sufficient, governed context).

## Standards & references

- [SKOS](https://www.w3.org/TR/skos-reference/)
- [MeSH D008498 – Medical Record Linkage](https://meshb.nlm.nih.gov/record/ui?ui=D008498) (relatedMatch, not exactMatch)
- GraphDB search connectors
- metaphactory-style governed annotation (proposed)

## Limitations

This is a controlled demonstration of an architectural principle, not a production system or a claim that graph retrieval universally outperforms dense embeddings. Ranking is intentionally simple. No real multimodal ingestion, production auth, or compliance guarantees are included.

## License

MIT
