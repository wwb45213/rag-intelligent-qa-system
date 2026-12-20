"""向量库：FAISS 索引 + 元数据（来源文件、页码）

与旧版的区别：不只是存文本，还记录每个片段的出处，供答案做引用标注。
"""
import json
import os

import faiss
import numpy as np

import config
import embedding as emb


class VectorStore:
    def __init__(self):
        self.index = None
        self.records = []  # [{"text":..., "source":..., "page":...}]

    # ---------- 构建 ----------
    def build(self, units, progress=None):
        """units: [{"text","source","page"}]"""
        if not units:
            raise RuntimeError(f"没有可入库的内容，请检查 {config.DOCS_DIR} 目录是否为空")

        texts = [u["text"] for u in units]
        vectors = emb.embed(texts)

        index = faiss.IndexFlatL2(vectors.shape[1])
        index.add(vectors.astype("float32"))

        os.makedirs(config.VECTOR_DIR, exist_ok=True)
        faiss.write_index(index, config.INDEX_PATH)

        self.records = [
            {"text": u["text"], "source": u.get("source", ""), "page": u.get("page")}
            for u in units
        ]
        with open(config.META_PATH, "w", encoding="utf-8") as f:
            json.dump(self.records, f, ensure_ascii=False, indent=1)

        self.index = index
        if progress:
            progress(1.0, f"完成：{len(units)} 个片段")
        return {"chunks": len(units), "dim": int(vectors.shape[1])}

    # ---------- 加载 ----------
    def load(self):
        if not (os.path.exists(config.INDEX_PATH) and os.path.exists(config.META_PATH)):
            return False
        self.index = faiss.read_index(config.INDEX_PATH)
        with open(config.META_PATH, encoding="utf-8") as f:
            self.records = json.load(f)
        return True

    def loaded(self):
        return self.index is not None and bool(self.records)

    # ---------- 检索 ----------
    def search(self, query, top_k=None, threshold=None):
        """返回 [{text, source, page, score}]，按相似度降序"""
        if not self.loaded():
            return []

        top_k = top_k or config.TOP_K
        threshold = config.RETRIEVAL_THRESHOLD if threshold is None else threshold

        q = emb.embed_one(query).astype("float32").reshape(1, -1)
        k = min(top_k, len(self.records))
        distances, indices = self.index.search(q, k)

        hits = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx < 0 or idx >= len(self.records):
                continue
            # 向量已归一化：L2 距离平方 = 2 - 2*cos，故 cos = 1 - d/2
            score = 1.0 - float(dist) / 2.0
            if score < threshold:
                continue
            rec = dict(self.records[idx])
            rec["score"] = round(score, 4)
            hits.append(rec)

        hits.sort(key=lambda h: h["score"], reverse=True)
        return hits

    # ---------- 统计 ----------
    def stats(self):
        sources = {}
        for r in self.records:
            sources.setdefault(r["source"], 0)
            sources[r["source"]] += 1
        return {"chunks": len(self.records), "sources": sources}


store = VectorStore()


def build_index(progress=None):
    """扫描 docs/ 全量重建索引"""
    from loader import load_all

    units, file_stats = load_all(config.DOCS_DIR, config.CHUNK_SIZE, config.CHUNK_OVERLAP)
    result = store.build(units, progress=progress)
    result["files"] = file_stats
    return result


def build_citation_block(hits):
    """把检索结果格式化成带编号的引用块，供提示词使用"""
    if not hits:
        return "（无相关资料）", []

    lines, refs = [], []
    for i, h in enumerate(hits, start=1):
        loc = f"{h['source']}"
        if h.get("page"):
            loc += f" 第{h['page']}页"
        lines.append(f"[{i}] 来源：{loc}\n{h['text']}")
        refs.append({"index": i, "source": h["source"], "page": h.get("page"), "text": h["text"], "score": h["score"]})
    return "\n\n".join(lines), refs


def format_sources(refs):
    """给界面显示的来源列表"""
    if not refs:
        return "（未检索到相关内容）"
    out = []
    for r in refs:
        loc = r["source"] + (f" 第{r['page']}页" if r.get("page") else "")
        out.append(f"[{r['index']}] {loc}（相似度 {r['score']}）\n{r['text'][:120]}...")
    return "\n\n".join(out)