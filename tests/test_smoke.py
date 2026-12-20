"""冒烟测试：不联网、不下载模型，只验证「加载 → 切分 → 建库 → 检索 → 引用」这条链路。

向量化在这里被替换成确定性假函数（见 _fake_embed），所以 CI 上跑不需要 API Key，
也不需要下载 bge 模型。
"""
import sys
from pathlib import Path

import pytest

# 让测试能 import src 下的模块（这些模块之间是平级 import，比如 store 里 import embedding）
SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

import config  # noqa: E402
import embedding  # noqa: E402
import loader  # noqa: E402
import store as store_mod  # noqa: E402


# ---------------- 假向量：按关键词映射到固定方向 ----------------
def _fake_embed(texts):
    """把文本映射成 3 维单位向量：命中关键词决定方向，保证检索结果可预测。"""
    import numpy as np

    if isinstance(texts, str):
        texts = [texts]

    out = []
    for t in texts:
        if "苹果" in t:
            v = [1.0, 0.0, 0.0]
        elif "香蕉" in t:
            v = [0.0, 1.0, 0.0]
        else:
            v = [0.0, 0.0, 1.0]
        out.append(v)
    return np.asarray(out, dtype="float32")


# ---------------- 切分 ----------------
def test_split_units_note_style_one_line_per_unit():
    block = "第一行笔记\n第二行笔记\n第三行笔记"
    units = loader.split_units(block, chunk_size=500, overlap=100)
    assert units == ["第一行笔记", "第二行笔记", "第三行笔记"]


def test_split_units_respects_chunk_size_for_long_paragraph():
    text = "这是一句测试文本。" * 200  # 远超 chunk_size
    units = loader.split_units(text, chunk_size=100, overlap=20)
    assert units, "长段落必须切出至少一个单元"
    assert all(len(u) <= 100 for u in units), "单元长度不能超过 chunk_size"


def test_split_units_keeps_blank_line_separated_blocks():
    units = loader.split_units("第一段内容\n\n第二段内容")
    assert units == ["第一段内容", "第二段内容"]


# ---------------- 加载 ----------------
def test_load_all_records_source_and_order(tmp_path):
    (tmp_path / "笔记.md").write_text("苹果是很常见的水果。", encoding="utf-8")
    (tmp_path / "子目录").mkdir()
    (tmp_path / "子目录" / "资料.txt").write_text("香蕉是黄色的。", encoding="utf-8")
    (tmp_path / "忽略.logx").write_text("不该被读", encoding="utf-8")

    units, stats = loader.load_all(tmp_path, chunk_size=500, overlap=100)

    sources = {u["source"] for u in units}
    assert "笔记.md" in sources
    assert "子目录/资料.txt" in sources
    assert all(not s.endswith("忽略.logx") for s in sources)
    assert stats["笔记.md"] >= 1


def test_iter_docs_skips_hidden_files(tmp_path):
    (tmp_path / ".hidden.md").write_text("隐藏", encoding="utf-8")
    (tmp_path / "正常.md").write_text("正常", encoding="utf-8")
    names = [p.name for p in loader.iter_docs(tmp_path)]
    assert names == ["正常.md"]


# ---------------- 建库 + 检索 ----------------
def test_store_build_and_search(tmp_path, monkeypatch):
    monkeypatch.setattr(embedding, "embed", _fake_embed)
    monkeypatch.setattr(config, "VECTOR_DIR", str(tmp_path))
    monkeypatch.setattr(config, "INDEX_PATH", str(tmp_path / "faiss.index"))
    monkeypatch.setattr(config, "META_PATH", str(tmp_path / "meta.json"))

    st = store_mod.VectorStore()
    result = st.build([
        {"text": "苹果是一种水果", "source": "a.md", "page": None},
        {"text": "香蕉也是一种水果", "source": "b.md", "page": None},
    ])

    assert result["chunks"] == 2
    assert result["dim"] == 3

    hits = st.search("苹果", top_k=4, threshold=0.48)
    assert hits, "应当检索到与「苹果」同向的片段"
    assert hits[0]["source"] == "a.md"
    assert hits[0]["score"] > 0.9
    # 低相似度的片段应被阈值挡掉
    assert all(h["source"] != "b.md" for h in hits)


def test_store_roundtrip_through_disk(tmp_path, monkeypatch):
    monkeypatch.setattr(embedding, "embed", _fake_embed)
    monkeypatch.setattr(config, "VECTOR_DIR", str(tmp_path))
    monkeypatch.setattr(config, "INDEX_PATH", str(tmp_path / "faiss.index"))
    monkeypatch.setattr(config, "META_PATH", str(tmp_path / "meta.json"))

    first = store_mod.VectorStore()
    first.build([{"text": "香蕉是黄色的", "source": "b.md", "page": 2}])

    second = store_mod.VectorStore()
    assert second.load() is True
    hits = second.search("香蕉", threshold=0.48)
    assert hits[0]["page"] == 2
    assert hits[0]["source"] == "b.md"


def test_search_on_empty_store_returns_no_hits():
    st = store_mod.VectorStore()
    assert st.loaded() is False
    assert st.search("任何问题") == []


# ---------------- 引用格式 ----------------
def test_build_citation_block_numbers_and_sources():
    hits = [
        {"text": "苹果是水果", "source": "a.md", "page": None, "score": 0.9},
        {"text": "香蕉也是水果", "source": "b.pdf", "page": 3, "score": 0.7},
    ]
    block, refs = store_mod.build_citation_block(hits)

    assert "[1] 来源：a.md" in block
    assert "[2] 来源：b.pdf 第3页" in block
    assert [r["index"] for r in refs] == [1, 2]


def test_build_citation_block_empty():
    block, refs = store_mod.build_citation_block([])
    assert block == "（无相关资料）"
    assert refs == []


def test_require_key_raises_without_env(monkeypatch):
    monkeypatch.setattr(config, "API_KEY", None)
    with pytest.raises(RuntimeError, match="AI_API_KEY"):
        config.require_key()
