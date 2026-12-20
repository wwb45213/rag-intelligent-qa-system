"""大模型调用 + 联网检索"""

import json

import requests

import config


def _headers():
    return {
        "Authorization": f"Bearer {config.require_key()}",
        "Content-Type": "application/json",
    }


def chat(messages, model=None, temperature=0.3, stream=False, timeout=180):
    """调用对话模型

    messages: [{"role": "user"/"assistant"/"system", "content": "..."}]
    stream=True 时返回生成器，逐段吐出增量文本
    """
    payload = {
        "model": model or config.CHAT_MODEL,
        "messages": messages,
        "temperature": temperature,
    }

    if not stream:
        r = requests.post(config.BASE_URL, headers=_headers(), json=payload, timeout=timeout)
        if r.status_code != 200:
            raise RuntimeError(f"模型调用失败 HTTP {r.status_code}：{r.text[:300]}")
        return r.json()["choices"][0]["message"]["content"]

    payload["stream"] = True
    r = requests.post(config.BASE_URL, headers=_headers(), json=payload,
                      timeout=timeout, stream=True)
    if r.status_code != 200:
        raise RuntimeError(f"模型调用失败 HTTP {r.status_code}：{r.text[:300]}")

    def gen():
        for raw in r.iter_lines(decode_unicode=True):
            if not raw or not raw.startswith("data:"):
                continue
            data = raw[5:].strip()
            if data == "[DONE]":
                break
            try:
                delta = json.loads(data)["choices"][0].get("delta", {})
            except Exception:
                continue
            piece = delta.get("content")
            if piece:
                yield piece

    return gen()


def web_search(query, count=6, engine=None):
    """智谱联网检索，返回 [{"index","title","link","content","publish_date","media"}]"""
    r = requests.post(
        config.WEB_SEARCH_URL,
        headers=_headers(),
        json={
            "search_engine": engine or config.SEARCH_ENGINE,
            "search_query": query,
            "count": count,
        },
        timeout=60,
    )
    if r.status_code != 200:
        raise RuntimeError(f"联网检索失败 HTTP {r.status_code}：{r.text[:200]}")

    items = r.json().get("search_result") or []
    results = []
    for i, it in enumerate(items[:count], start=1):
        results.append({
            "index": i,
            "title": it.get("title", ""),
            "link": it.get("link", ""),
            "content": (it.get("content") or "")[:800],
            "publish_date": it.get("publish_date", ""),
            "media": it.get("media", ""),
        })
    return results


def format_search_results(results):
    """把检索结果整理成给模型/界面看的文本"""
    if not results:
        return "（没有检索到结果）"
    lines = []
    for r in results:
        head = f"[{r['index']}] {r['title']}"
        meta = " · ".join(x for x in [r["media"], r["publish_date"]] if x)
        if meta:
            head += f"（{meta}）"
        lines.append(f"{head}\n{r['content']}\n链接：{r['link']}")
    return "\n\n".join(lines)