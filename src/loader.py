"""多格式文档加载 + 智能切分

支持：.txt .md .markdown .csv .json .log .pdf .docx
输出统一结构：[{"text": 单元文本, "source": 相对路径, "page": 页码或 None}]
"""
import os
import re
from pathlib import Path

SUPPORTED = {".txt", ".md", ".markdown", ".csv", ".json", ".log", ".pdf", ".docx"}


# ---------------- 文件发现 ----------------
def iter_docs(docs_dir):
    """递归找出 docs 目录下所有支持的文件，按路径排序"""
    root = Path(docs_dir)
    if not root.exists():
        return []
    files = [
        p for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED and not p.name.startswith(".")
    ]
    return sorted(files)


# ---------------- 各格式读取 ----------------
def _read_text(path):
    for enc in ("utf-8", "utf-8-sig", "gbk"):
        try:
            return path.read_text(encoding=enc)
        except UnicodeDecodeError:
            continue
    return path.read_text(encoding="utf-8", errors="ignore")


def _read_pdf(path):
    """PDF 按页读取，保留页码用于引用"""
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception:
            text = ""
        if text.strip():
            pages.append({"text": text, "page": i})
    return pages


def _read_docx(path):
    """Word 按段落读取；表格内容也一并取出"""
    from docx import Document

    doc = Document(str(path))
    parts = [p.text.strip() for p in doc.paragraphs if p.text.strip()]

    for table in doc.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells if c.text.strip()]
            if cells:
                parts.append(" | ".join(cells))

    return [{"text": "\n".join(parts), "page": None}] if parts else []


# ---------------- 切分 ----------------
def _split_by_sentence(text, chunk_size, overlap):
    """超长段落按标点切成不超过 chunk_size 的块，带重叠"""
    seps = ["\n", "。", "！", "？", "；", ". ", "! ", "? ", "; ", "，", ", ", " ", ""]

    def rec(t, i):
        if i >= len(seps) or len(t) <= chunk_size:
            if len(t) <= chunk_size:
                return [t.strip()] if t.strip() else []
            step = max(chunk_size - overlap, 1)
            return [t[j:j + chunk_size].strip() for j in range(0, len(t), step) if t[j:j + chunk_size].strip()]

        sep = seps[i]
        if not sep or sep not in t:
            return rec(t, i + 1)

        out, cur = [], ""
        for part in t.split(sep):
            part = part.strip()
            if not part:
                continue
            cand = f"{cur}{sep}{part}" if cur else part
            if len(cand) <= chunk_size:
                cur = cand
            else:
                if cur:
                    out.append(cur)
                if len(part) > chunk_size:
                    out.extend(rec(part, i + 1))
                    cur = ""
                else:
                    start = max(0, len(cur) - overlap)
                    cur = (cur[start:] + sep + part) if cur else part
        if cur:
            out.append(cur)
        return out

    return rec(text, 0)


def split_units(text, chunk_size=500, overlap=100):
    """把一段文本切成若干检索单元

    规则：
      1. 先按空行分段
      2. 段内若是「多行且每行都很短」→ 认为是一条条的笔记，一行一个单元（知识库常见写法）
      3. 否则整段作为一个单元；段落超长时再按句子切
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    blocks = [b.strip() for b in re.split(r"\n\s*\n", text) if b.strip()]

    units = []
    for block in blocks:
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]

        # 笔记式：多行、且每行都不长 → 一行一条
        if len(lines) > 1 and all(len(ln) <= 120 for ln in lines):
            units.extend(lines)
            continue

        if len(block) <= chunk_size:
            units.append(block)
        else:
            units.extend(_split_by_sentence(block, chunk_size, overlap))

    return units


# ---------------- 总入口 ----------------
def load_document(path, docs_dir, chunk_size=500, overlap=100):
    """读取单个文件 → 切分 → 返回带来源信息的单元列表"""
    path = Path(path)
    suffix = path.suffix.lower()
    try:
        rel = str(path.relative_to(Path(docs_dir))).replace("\\", "/")
    except ValueError:
        rel = path.name

    if suffix == ".pdf":
        sections = _read_pdf(path)
    elif suffix == ".docx":
        sections = _read_docx(path)
    else:
        sections = [{"text": _read_text(path), "page": None}]

    units = []
    for sec in sections:
        for u in split_units(sec["text"], chunk_size, overlap):
            units.append({"text": u, "source": rel, "page": sec.get("page")})
    return units


def load_all(docs_dir, chunk_size=500, overlap=100):
    """加载 docs 目录下所有文档，返回 (单元列表, 统计)"""
    files = iter_docs(docs_dir)
    all_units, stats = [], {}

    for f in files:
        units = load_document(f, docs_dir, chunk_size, overlap)
        rel = f.relative_to(Path(docs_dir)).as_posix() if f.is_relative_to(Path(docs_dir)) else f.name
        stats[rel] = len(units)
        all_units.extend(units)

    return all_units, stats