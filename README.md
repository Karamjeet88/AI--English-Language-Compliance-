# AI-Language-Compliance
AI Language Compliance

This project implements an **AI-powered system** that:
- Accepts **PDF/DOCX uploads**
- Uses a **LangChain Agent** to **assess** English guideline compliance
- Lets users **revise** the document per guidelines and **download** a corrected version
Open:
- UI: http://localhost:8000/
- Docs: http://localhost:8000/docs

## Endpoints (Agent-Only)

- `POST /agent/upload` — upload file (PDF/DOCX), extract & store text
- `POST /agent/assess` — agent computes metrics + JSON compliance report
- `POST /agent/revise` — agent rewrites text to meet guidelines and generates DOCX/PDF
- `GET /agent/report/{file_id}` — fetch last stored report
- `GET /agent/download/{file_id} — download revised file

## Guidelines

Default:
```python
DEFAULT_GUIDELINES = [
    "G1: Grammar must be correct; no spelling mistakes.",
    "G2: Use precise vocabulary; avoid ambiguity."
]
