"""
Streamlit front end for the lightweight Smart City RAG demo.
Run: streamlit run src/app.py

v6 changes:
- optional live weather refresh using Open-Meteo (no API key)
- clearer DeepSeek API status and model options
- explicit note: this is not a production real-time crawler unless you click refresh
"""

import os
import sys
from datetime import datetime
import streamlit as st

sys.path.insert(0, os.path.dirname(__file__))
from rag_engine import build_vectorstore, retrieve, local_answer, deepseek_answer, test_deepseek
from scraper import fetch_weather, fetch_transit_stations, save_and_chunk

st.set_page_config(page_title="智慧城市 RAG 问答系统", page_icon="🏙️", layout="wide")

DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data"))

# -----------------------------
# Session defaults
# -----------------------------
def init_state():
    defaults = {
        "deepseek_api_key": os.environ.get("DEEPSEEK_API_KEY", ""),
        "deepseek_base_url": os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
        "deepseek_model": os.environ.get("DEEPSEEK_MODEL", "deepseek-v4-flash"),
        "api_applied": bool(os.environ.get("DEEPSEEK_API_KEY", "")),
        "messages": [],
        "city": "杭州",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

init_state()

# -----------------------------
# Sidebar: API configuration
# -----------------------------
with st.sidebar:
    st.header("🔑 API Key 设置")
    st.caption("先填 Key，再点击「应用 API Key」。不填也能用本地演示模式。")

    input_key = st.text_input(
        "DeepSeek API Key",
        type="password",
        value=st.session_state.deepseek_api_key,
        placeholder="sk-...",
        help="只保存在本次 Streamlit 会话，不会自动上传 GitHub。",
    )
    input_base = st.text_input("Base URL", value=st.session_state.deepseek_base_url)
    models = ["deepseek-v4-flash", "deepseek-v4-pro", "deepseek-chat", "deepseek-reasoner"]
    current_model = st.session_state.deepseek_model if st.session_state.deepseek_model in models else models[0]
    input_model = st.selectbox("Model", models, index=models.index(current_model))

    col_apply, col_clear = st.columns(2)
    with col_apply:
        if st.button("✅ 应用 API Key", use_container_width=True):
            st.session_state.deepseek_api_key = input_key.strip()
            st.session_state.deepseek_base_url = input_base.strip() or "https://api.deepseek.com"
            st.session_state.deepseek_model = input_model
            st.session_state.api_applied = bool(st.session_state.deepseek_api_key)
            if st.session_state.deepseek_api_key:
                os.environ["DEEPSEEK_API_KEY"] = st.session_state.deepseek_api_key
                os.environ["DEEPSEEK_BASE_URL"] = st.session_state.deepseek_base_url
                os.environ["DEEPSEEK_MODEL"] = st.session_state.deepseek_model
                st.success("已应用 Key，本次会话可调用 DeepSeek。")
            else:
                os.environ.pop("DEEPSEEK_API_KEY", None)
                st.info("未填写 Key，使用本地演示模式。")
    with col_clear:
        if st.button("🧹 清除", use_container_width=True):
            st.session_state.deepseek_api_key = ""
            st.session_state.api_applied = False
            os.environ.pop("DEEPSEEK_API_KEY", None)
            st.rerun()

    if st.button("🔌 测试 DeepSeek 连接", use_container_width=True):
        with st.spinner("正在测试连接..."):
            msg = test_deepseek(st.session_state.deepseek_api_key, st.session_state.deepseek_base_url, st.session_state.deepseek_model)
        if "成功" in msg:
            st.success(msg)
        else:
            st.error(msg)
            st.caption("常见原因：Key 没应用、Key 无额度、网络无法访问 DeepSeek、Base URL 填错、模型名不可用。")

    st.divider()
    if st.session_state.api_applied:
        st.success(f"当前模式：DeepSeek API 回答 / {st.session_state.deepseek_model}")
    else:
        st.warning("当前模式：本地演示回答")

    st.header("🌦️ 实时数据更新")
    st.caption("默认读取本地示例。要实时天气，需要点击下面按钮抓取 Open-Meteo 免费天气 API。")
    st.session_state.city = st.selectbox("城市", ["杭州", "上海", "北京"], index=["杭州", "上海", "北京"].index(st.session_state.city))

    if st.button("🌦️ 更新实时天气（无需 Key）", use_container_width=True):
        with st.spinner("正在获取实时天气并写入本地知识库..."):
            weather = fetch_weather(st.session_state.city)
            if weather:
                chunks = save_and_chunk([], weather, st.session_state.city)
                st.cache_resource.clear()
                st.success(f"已更新 {st.session_state.city} 天气数据：{len(chunks)} 个文本块。时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
            else:
                st.error("天气获取失败。请检查网络，或稍后重试。")

    if st.button("🚇 更新交通+天气（较慢）", use_container_width=True):
        with st.spinner("正在获取交通站点和天气数据，可能需要几十秒..."):
            stations = fetch_transit_stations(st.session_state.city)
            weather = fetch_weather(st.session_state.city)
            if stations or weather:
                chunks = save_and_chunk(stations, weather, st.session_state.city)
                st.cache_resource.clear()
                st.success(f"已更新：站点 {len(stations)} 个，文本块 {len(chunks)} 个。")
            else:
                st.error("交通和天气数据均获取失败。请检查网络或 API 访问。")

    st.divider()
    st.header("💬 示例问题")
    examples = [
        "杭州现在天气怎么样？给出出行建议。",
        "杭州有哪些交通站点？",
        "这个系统有什么用？",
        "RAG 的流程是什么？",
        "这个项目面试时应该怎么解释？",
    ]
    for ex in examples:
        if st.button(ex, use_container_width=True):
            st.session_state["pending_query"] = ex
            st.rerun()

    st.divider()
    k = st.slider("检索文本数量", 1, 8, 4)

# Keep env synced after rerun when a key has already been applied
if st.session_state.api_applied and st.session_state.deepseek_api_key:
    os.environ["DEEPSEEK_API_KEY"] = st.session_state.deepseek_api_key
    os.environ["DEEPSEEK_BASE_URL"] = st.session_state.deepseek_base_url
    os.environ["DEEPSEEK_MODEL"] = st.session_state.deepseek_model

# -----------------------------
# Main page
# -----------------------------
st.title("🏙️ 智慧城市 RAG 问答系统")
st.caption("轻量演示版：本地文本检索 + 可选实时天气更新 + 可选 DeepSeek 生成回答。")

@st.cache_resource
def load_docs():
    return build_vectorstore()

vectorstore = load_docs()
st.success(f"✅ 本地知识库已加载：{len(vectorstore)} 个文本块")
st.info("说明：如果你没有点击左侧「更新实时天气」，天气回答会基于本地示例/上次抓取文件，不代表实时数据。")

with st.expander("📌 这个项目到底有什么用？", expanded=False):
    st.markdown(
        """
        它演示的是一个智慧城市知识问答流程：把交通、天气、公共服务等城市信息整理成知识库，
        用户用自然语言提问，系统先检索相关资料，再基于资料生成回答。

        当前版本不是生产级实时爬虫系统。它支持手动更新 Open-Meteo 实时天气；正式版本可以接入实时交通 API、天气 API、城市政务数据、向量数据库、权限系统和审计系统。
        """
    )

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("📄 检索到的参考文本"):
                for i, item in enumerate(msg["sources"], start=1):
                    st.text(f"[{i}] score={item['score']} source={item['source']}\n{item['text'][:800]}")

query = st.chat_input("输入你的问题，例如：杭州现在天气怎么样？")
if "pending_query" in st.session_state:
    query = st.session_state.pop("pending_query")

if query:
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    scored_docs = retrieve(vectorstore, query, k=k)
    docs = [doc for score, doc in scored_docs]
    sources = [
        {"score": score, "source": doc.source, "text": doc.page_content}
        for score, doc in scored_docs
    ]

    with st.chat_message("assistant"):
        with st.spinner("正在检索知识库并生成回答..."):
            if st.session_state.api_applied and st.session_state.deepseek_api_key:
                answer = deepseek_answer(
                    query,
                    docs,
                    api_key=st.session_state.deepseek_api_key,
                    base_url=st.session_state.deepseek_base_url,
                    model=st.session_state.deepseek_model,
                )
            else:
                answer = local_answer(query, docs)
        st.markdown(answer)
        with st.expander("📄 检索到的参考文本"):
            for i, item in enumerate(sources, start=1):
                st.text(f"[{i}] score={item['score']} source={item['source']}\n{item['text'][:800]}")

    st.session_state.messages.append({"role": "assistant", "content": answer, "sources": sources})
