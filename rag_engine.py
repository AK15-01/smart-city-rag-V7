"""
Lightweight RAG-like engine for the Smart City demo.

This version is intentionally simple and Windows-friendly:
- no LangChain
- no ChromaDB
- no sentence-transformers / torch
- optional DeepSeek API call only when the user applies an API key in the UI
"""

import glob
import os
import re
from dataclasses import dataclass
from typing import List, Tuple

DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data"))


@dataclass
class SimpleDoc:
    page_content: str
    source: str = "local_demo_data"


def sample_docs() -> List[SimpleDoc]:
    return [
        SimpleDoc("杭州天气示例：当前天气多云，气温24°C，湿度65%，风速12km/h。未来几天可能有小雨，出行建议携带雨具。", "built_in_sample"),
        SimpleDoc("杭州交通站点示例：杭州东站连接高铁、地铁和公交；武林广场站位于市中心商圈；西湖文化广场站连接公共文化设施。", "built_in_sample"),
        SimpleDoc("智慧城市应用场景：把交通、天气、公共设施、政务服务、应急事件等城市数据整理成知识库，用于问答、辅助决策和出行建议。", "built_in_sample"),
        SimpleDoc("RAG流程：先收集城市数据，再检索与问题相关的文本，最后让大模型基于检索到的上下文回答。当前版本是轻量关键词检索演示版。", "built_in_sample"),
        SimpleDoc("面试解释：这个项目不是完整生产系统，而是 AI-assisted prototype，用于验证智慧城市知识问答流程。生产版本可以接入实时 API、向量数据库和权限管理。", "built_in_sample"),
    ]


def build_vectorstore() -> List[SimpleDoc]:
    """Load local text chunks as a simple searchable document list."""
    os.makedirs(DATA_DIR, exist_ok=True)
    patterns = ["*_chunks_*.txt", "*_chunks_demo.txt", "*.txt"]
    paths = []
    for pattern in patterns:
        paths.extend(glob.glob(os.path.join(DATA_DIR, pattern)))

    docs: List[SimpleDoc] = []
    for path in sorted(set(paths)):
        try:
            with open(path, "r", encoding="utf-8") as f:
                content = f.read()
            blocks = [b.strip() for b in re.split(r"\n-{3,}\n|---", content) if b.strip()]
            docs.extend(SimpleDoc(page_content=b, source=os.path.basename(path)) for b in blocks)
        except Exception as exc:
            docs.append(SimpleDoc(f"读取文件失败：{os.path.basename(path)}，错误：{exc}", "load_error"))

    return docs or sample_docs()


def _tokenize(text: str) -> List[str]:
    text_l = text.lower()
    tokens = re.findall(r"[\u4e00-\u9fff]|[A-Za-z0-9_]+", text_l)
    keywords = [
        "杭州", "天气", "交通", "地铁", "公交", "站点", "出行", "智慧城市", "rag",
        "知识库", "西湖", "杭州东站", "武林广场", "公共服务", "应急", "城市", "数据"
    ]
    for kw in keywords:
        if kw.lower() in text_l:
            tokens.append(kw.lower())
    return tokens


def retrieve(vectorstore: List[SimpleDoc], query: str, k: int = 4) -> List[Tuple[int, SimpleDoc]]:
    """Return top documents with simple keyword score."""
    q_tokens = _tokenize(query)
    if not q_tokens:
        return [(0, doc) for doc in vectorstore[:k]]

    scored: List[Tuple[int, SimpleDoc]] = []
    for doc in vectorstore:
        doc_text = doc.page_content.lower()
        score = 0
        for token in q_tokens:
            if token and token in doc_text:
                score += 3 if len(token) > 1 else 1
        if query and query.lower() in doc_text:
            score += 8
        scored.append((score, doc))

    scored.sort(key=lambda x: x[0], reverse=True)
    top = [(score, doc) for score, doc in scored[:k] if score > 0]
    return top or [(0, doc) for doc in vectorstore[:k]]


def local_answer(query: str, docs: List[SimpleDoc]) -> str:
    context = "\n\n".join(f"- {doc.page_content}" for doc in docs)
    return (
        "### 本地演示回答\n\n"
        f"你的问题是：**{query}**\n\n"
        "我从本地智慧城市知识库里找到了这些相关内容：\n\n"
        f"{context}\n\n"
        "**解释：**当前没有成功应用 DeepSeek API Key，所以系统使用本地检索结果直接生成演示回答。"
        "如果在左侧填入 Key 并点击「应用 API Key」，系统会尝试调用 DeepSeek 生成更自然的回答。"
    )


def deepseek_answer(query: str, docs: List[SimpleDoc], api_key: str, base_url: str = "https://api.deepseek.com", model: str = "deepseek-v4-flash") -> str:
    """Generate answer using an OpenAI-compatible DeepSeek endpoint."""
    if not api_key.strip():
        return local_answer(query, docs)

    context = "\n\n".join(f"[{i+1}] {doc.page_content}" for i, doc in enumerate(docs))
    try:
        from openai import OpenAI
        client = OpenAI(api_key=api_key.strip(), base_url=base_url.rstrip("/"))
        kwargs = dict(
            model=model,
            messages=[
                {"role": "system", "content": "你是智慧城市数据助手。请严格基于给定上下文回答，不要编造实时数据。回答要清楚、实用、适合业务汇报。"},
                {"role": "user", "content": f"检索到的城市数据：\n{context}\n\n用户问题：{query}"},
            ],
            temperature=0.3,
            max_tokens=900,
        )
        if model.startswith("deepseek-v4"):
            # DeepSeek V4 defaults to thinking mode. Disable it for this simple demo so content is returned directly.
            kwargs["extra_body"] = {"thinking": {"type": "disabled"}}
        resp = client.chat.completions.create(**kwargs)
        content = getattr(resp.choices[0].message, "content", None)
        if content and content.strip():
            return content.strip()
        return "### API 有返回，但回答内容为空\n\n这通常是模型处于 thinking 模式或返回字段不兼容导致的。请切换模型为 deepseek-v4-flash，并重新测试。"
    except Exception as exc:
        return (
            "### API 调用失败，已回退到本地演示回答\n\n"
            f"错误信息：`{exc}`\n\n"
            + local_answer(query, docs)
        )


def test_deepseek(api_key: str, base_url: str = "https://api.deepseek.com", model: str = "deepseek-v4-flash") -> str:
    """Return a short status message for UI testing."""
    if not api_key.strip():
        return "请先填写 API Key。"
    try:
        from openai import OpenAI
        client = OpenAI(api_key=api_key.strip(), base_url=base_url.rstrip("/"))
        kwargs = dict(
            model=model,
            messages=[{"role": "user", "content": "请只回复：连接成功"}],
            temperature=0,
            max_tokens=80,
        )
        if model.startswith("deepseek-v4"):
            # DeepSeek V4 defaults to thinking mode. Disable it for connection tests.
            kwargs["extra_body"] = {"thinking": {"type": "disabled"}}
        resp = client.chat.completions.create(**kwargs)
        content = getattr(resp.choices[0].message, "content", None)
        if content and content.strip():
            return "连接成功：" + content.strip()
        return "连接失败：API 有返回，但 message.content 为空。请切换 deepseek-v4-flash 或检查 SDK/模型参数。"
    except Exception as exc:
        return f"连接失败：{exc}"
