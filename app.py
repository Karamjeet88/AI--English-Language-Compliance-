import os
import json
import uuid
from pathlib import Path
from typing import List, Optional, Literal
import uvicorn
from dotenv import load_dotenv
load_dotenv(override=True)  # loads .env from the current directory

from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from pypdf import PdfReader
import docx2txt
import textstat
from docx import Document
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

from langchain.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain.agents import initialize_agent, AgentType
from langchain.tools import Tool

# config & paths 
ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
UPLOADS = DATA / "uploads"
OUTPUTS = DATA / "outputs"
for p in (DATA, UPLOADS, OUTPUTS):
    p.mkdir(parents=True, exist_ok=True)


MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
MAX_MB = int(os.getenv("MAX_FILE_MB", "20"))
ALLOWED = {".pdf", ".docx"}

STORE = {}  # file_id -> dict(path, filename, size, text, report, revised_docx, revised_pdf)


DEFAULT_GUIDELINES = [
    "G1: Grammar must be correct; no spelling mistakes.",
    "G2: Use precise vocabulary; avoid ambiguity."
]

# pydantic models
class UploadResp(BaseModel):
    file_id: str
    filename: str
    size: int

class AssessReq(BaseModel):
    file_id: str
    guidelines_override: Optional[List[str]] = None

class GuidelineItem(BaseModel):
    guideline_id: str
    guideline_text: str
    status: Literal["PASS", "FAIL", "WARN"]
    evidence: List[str] = []
    fixes: List[str] = []

class ComplianceReport(BaseModel):
    file_id: str
    overall_score: int
    word_count: int
    readability: float
    grammar_issues: int
    summary: str
    items: List[GuidelineItem]

class ReviseReq(BaseModel):
    file_id: str
    user_instructions: Optional[str] = ""
    preserve_headings: bool = True
    target_tone: Literal["formal", "neutral", "conversational"] = "formal"

class ReviseResp(BaseModel):
    file_id: str
    revised_docx_path: str
    revised_pdf_path: Optional[str] = None

# utils
def new_id() -> str:
    return str(uuid.uuid4())

def extract_text(path: Path) -> str:
    ext = path.suffix.lower()
    if ext == ".pdf":
        reader = PdfReader(str(path))
        pages = [p.extract_text() or "" for p in reader.pages]
        return "\n".join(pages)
    if ext == ".docx":
        return docx2txt.process(str(path)) or ""
    raise ValueError("unsupported file type")


def basic_metrics(text: str):
    wc = len(text.split())
    readability = textstat.flesch_reading_ease(text or "short text.")
    grammar_issues = 0

    # Allow disabling via env if desired
    if os.getenv("USE_GRAMMAR_TOOL", "1") != "1":
        return wc, readability, grammar_issues

    try:
        import language_tool_python
        try:
            
            tool = language_tool_python.LanguageTool("en-US")
        except Exception:
            # Fallback
            tool = language_tool_python.LanguageToolPublicAPI("en-US")

        matches = tool.check((text or "")[:20000])  # cap for speed
        grammar_issues = len(matches)
    except Exception as e:
        
        print(f"[basic_metrics] Grammar check disabled: {e}")

    return wc, readability, grammar_issues

from langchain_openai import ChatOpenAI

def build_llm():
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        raise HTTPException(500, "OPENAI_API_KEY not set")
    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    return ChatOpenAI(model=model, temperature=0.0, api_key=key, timeout=60, max_retries=2)


def assess_with_llm(text: str, metrics: dict, guidelines: List[str]) -> dict:
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system",
             "You review English writing for compliance. "
             "Return JSON only with keys: overall_score(int0-100), summary(str), "
             "items(list of {{guideline_id, guideline_text, status(PASS|FAIL|WARN), evidence[list], fixes[list]}})."),
            ("user",
             "RAW:\n```text\n{raw}\n```\n\n"
             "METRICS:\n{metrics}\n\n"
             "GUIDELINES:\n{guidelines}\n\n"
             "Return JSON only.")
        ]
    )
    result = (prompt | build_llm()).invoke(
        {"raw": text[:35000], "metrics": metrics, "guidelines": guidelines}
    )
    return json.loads(result.content)

def revise_with_llm(text: str, guidelines: List[str], notes: str, tone: str, preserve: bool) -> str:
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system",
             "You are an editor. Rewrite RAW so it complies with GUIDELINES. "
             "Apply USER_NOTES. Keep structure intact if PRESERVE_HEADINGS is true. "
             "Return only the revised text."),
            ("user",
             "RAW:\n```text\n{raw}\n```\n\n"
             "GUIDELINES:\n{guidelines}\n\n"
             "USER_NOTES:\n{notes}\n\n"
             "TARGET_TONE: {tone}\n"
             "PRESERVE_HEADINGS: {preserve}")
        ]
    )
    llm = ChatOpenAI(model=MODEL, temperature=0.2)
    result = (prompt | llm).invoke(
        {"raw": text[:35000], "guidelines": guidelines, "notes": notes, "tone": tone, "preserve": str(preserve)}
    )
    return result.content

def write_docx(text: str, path: Path, preserve_headings: bool):
    doc = Document()
    if preserve_headings:
        for block in text.split("\n\n"):
            blk = block.strip()
            if not blk:
                continue
            first = blk.splitlines()[0]
            if first.isupper() and len(first.split()) <= 10:
                doc.add_heading(first, level=2)
                rest = "\n".join(blk.splitlines()[1:])
                if rest.strip():
                    doc.add_paragraph(rest)
            else:
                doc.add_paragraph(blk)
    else:
        for block in text.split("\n\n"):
            if block.strip():
                doc.add_paragraph(block.strip())
    doc.save(str(path))

def write_pdf(text: str, path: Path):
    c = canvas.Canvas(str(path), pagesize=A4)
    w, h = A4
    x, y = 50, h - 50
    for line in text.splitlines():
        if y < 80:
            c.showPage()
            y = h - 50
        c.drawString(x, y, line[:110])
        y -= 16
    c.save()

def get_text_by_file_id(file_id: str) -> str:
    d = STORE.get(file_id)
    if not d or "text" not in d:
        raise ValueError("file not found or text not extracted")
    return d["text"]
# direct tool functions
def assess_tool(file_id: str, guidelines: Optional[List[str]] = None) -> str:
    """Return a JSON string report (overall_score, summary, items[]) for the given file_id."""
    g = guidelines or DEFAULT_GUIDELINES
    text = get_text_by_file_id(file_id)
    wc, readability, grammar_issues = basic_metrics(text)
    report = assess_with_llm(
        text,
        {"word_count": wc, "readability": readability, "grammar_issues": grammar_issues},
        g,
    )
    return json.dumps(report)


def revise_tool(
    file_id: str,
    guidelines: Optional[List[str]] = None,
    user_instructions: str = "",
    tone: str = "formal",
    preserve: bool = True,
) -> str:
    """Return revised text (plain string) for the given file_id."""
    g = guidelines or DEFAULT_GUIDELINES
    text = get_text_by_file_id(file_id)
    return revise_with_llm(text, g, user_instructions or "", tone, preserve)

# agent tools
def tool_get_text(file_id: str) -> str:
    return get_text_by_file_id(file_id)

def tool_basic_metrics(file_id: str) -> str:
    text = get_text_by_file_id(file_id)
    wc, readability, grammar_issues = basic_metrics(text)
    return json.dumps({"word_count": wc, "readability": readability, "grammar_issues": grammar_issues})

def tool_assess(payload_json: str) -> str:
    data = json.loads(payload_json)
    file_id = data["file_id"]
    guidelines = data.get("guidelines") or DEFAULT_GUIDELINES
    text = get_text_by_file_id(file_id)
    wc, readability, grammar_issues = basic_metrics(text)
    report = assess_with_llm(text, {"word_count": wc, "readability": readability, "grammar_issues": grammar_issues}, guidelines)
    return json.dumps(report)

def tool_revise(payload_json: str) -> str:
    data = json.loads(payload_json)
    file_id = data["file_id"]
    guidelines = data.get("guidelines") or DEFAULT_GUIDELINES
    notes = data.get("user_instructions", "")
    tone = data.get("tone", "formal")
    preserve = bool(data.get("preserve", True))
    text = get_text_by_file_id(file_id)
    return revise_with_llm(text, guidelines, notes, tone, preserve)

def build_agent():
    llm = build_llm()
    tools = [
        Tool(name="GetText", func=tool_get_text, description="Return RAW text for a given file_id"),
        Tool(name="ComputeMetrics", func=tool_basic_metrics, description="Return JSON with word_count, readability, grammar_issues for a file_id"),
        Tool(
            name="AssessCompliance",
            func=tool_assess,
            description='Assess compliance. Input JSON: {"file_id":"...","guidelines":["..."]}. Returns JSON string report.'
        ),
        Tool(
            name="ReviseDocument",
            func=tool_revise,
            description='Rewrite to comply with guidelines. Input JSON: {"file_id":"...","guidelines":["..."],"user_instructions":"...","tone":"formal|neutral|conversational","preserve":true}'
        ),
    ]
    return initialize_agent(tools, llm, agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION, verbose=False)

# FastAPI 
app = FastAPI(title="AI English Compliance API", version="1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_headers=["*"], allow_methods=["*"], allow_credentials=True,
)

@app.get("/health")
def health():
    return {"ok": True}

# agent upload (stores + extracts text)
@app.post("/agent/upload", response_model=UploadResp)
async def agent_upload(file: UploadFile = File(...)):
    name = file.filename or "upload"
    ext = Path(name).suffix.lower()
    if ext not in ALLOWED:
        raise HTTPException(400, f"only {ALLOWED} allowed")
    content = await file.read()
    if len(content) > MAX_MB * 1024 * 1024:
        raise HTTPException(400, f"file too large (>{MAX_MB} MB)")
    fid = str(uuid.uuid4())
    path = UPLOADS / f"{fid}_{name}"
    with open(path, "wb") as f:
        f.write(content)
    try:
        text = extract_text(path)
    except Exception as e:
        raise HTTPException(400, f"extract failed: {e}")
    STORE[fid] = {"path": str(path), "filename": name, "size": len(content), "text": text}
    return UploadResp(file_id=fid, filename=name, size=len(content))


@app.post("/agent/assess", response_model=ComplianceReport)
def agent_assess(payload: AssessReq):
    if not payload.file_id or payload.file_id not in STORE:
        raise HTTPException(400, "Unknown file_id. Upload first at /agent/upload.")
    if "text" not in STORE[payload.file_id]:
        raise HTTPException(400, "Text not extracted for this file_id.")

    g = payload.guidelines_override or DEFAULT_GUIDELINES

    # direct call
    raw = json.loads(assess_tool(file_id=payload.file_id, guidelines=g))

    text = STORE[payload.file_id]["text"]
    wc, readability, grammar_issues = basic_metrics(text)
    items = [
        GuidelineItem(
            guideline_id=i.get("guideline_id", f"G{idx+1}"),
            guideline_text=i.get("guideline_text", ""),
            status=i.get("status", "WARN"),
            evidence=i.get("evidence", []) or [],
            fixes=i.get("fixes", []) or [],
        )
        for idx, i in enumerate(raw.get("items", []))
    ]
    report = ComplianceReport(
        file_id=payload.file_id,
        overall_score=int(raw.get("overall_score", 70)),
        word_count=wc,
        readability=float(readability),
        grammar_issues=int(grammar_issues),
        summary=raw.get("summary", ""),
        items=items,
    )
    STORE[payload.file_id]["report"] = report.model_dump()
    return report

# agent-based revise
@app.post("/agent/revise", response_model=ReviseResp)
def agent_revise(payload: ReviseReq):
    if not payload.file_id or payload.file_id not in STORE:
        raise HTTPException(400, "Unknown file_id. Upload first at /agent/upload.")
    if "text" not in STORE[payload.file_id]:
        raise HTTPException(400, "Text not extracted for this file_id.")

    # LLM directly
    revised_text = revise_tool(
        file_id=payload.file_id,
        guidelines=DEFAULT_GUIDELINES,
        user_instructions=payload.user_instructions or "",
        tone=payload.target_tone,
        preserve=payload.preserve_headings,
    )

    docx_path = OUTPUTS / f"{payload.file_id}_revised.docx"
    pdf_path  = OUTPUTS / f"{payload.file_id}_revised.pdf"
    write_docx(revised_text, docx_path, payload.preserve_headings)
    write_pdf(revised_text, pdf_path)

    d = STORE.get(payload.file_id, {})
    d["revised_docx"] = str(docx_path)
    d["revised_pdf"]  = str(pdf_path)
    STORE[payload.file_id] = d

    return ReviseResp(file_id=payload.file_id, revised_docx_path=str(docx_path), revised_pdf_path=str(pdf_path))


# agent report fetch
@app.get("/agent/report/{file_id}", response_model=ComplianceReport)
def agent_report(file_id: str):
    d = STORE.get(file_id)
    if not d or "report" not in d:
        raise HTTPException(404, "no report yet")
    return d["report"]

# agent download
@app.get("/agent/download/{file_id}")
def agent_download(file_id: str, fmt: str = Query("docx", enum=["docx", "pdf"])):
    d = STORE.get(file_id) or {}
    path = d.get("revised_docx") if fmt == "docx" else d.get("revised_pdf")
    if not path or not Path(path).exists():
        raise HTTPException(404, f"no {fmt} available — run /agent/revise first")
    return FileResponse(path, filename=Path(path).name, media_type="application/octet-stream")

if __name__ == "__main__":
   
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)