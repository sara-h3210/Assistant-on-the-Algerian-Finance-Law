"""Algerian Finance Law Assistant: Streamlit interface connected to the notebook pipeline.

Files produced by the notebook (put them next to this file):
  chunks_article.json   the article chunks (cell "chunks_article.json")
  results.json          the measured numbers (export cell, optional)
Created automatically on first launch:
  embeddings_article.npy

Needs: pip install streamlit pandas numpy requests sentence-transformers
Ollama must be running with the model:  ollama serve  /  ollama pull qwen2.5:7b-instruct
Run:  streamlit run interface.py
"""
import html
import json
import os
import re
import time

import numpy as np
import pandas as pd
import requests
import streamlit as st

# ----------------------------------------------------------------- settings
CHUNKS_FILE = "chunks_article.json"
VECTORS_FILE = "embeddings_article.npy"
RESULTS_FILE = "results.json"
EMBED_MODEL = "intfloat/multilingual-e5-base"
OLLAMA_URL = "http://localhost:11434/api/chat"
LLM_NAME = "qwen2.5:7b-instruct"
THRESHOLD = None          # same value as in the notebook (set it from the score analysis)
MAX_CONTEXT_CHARS = 16000

DISCLAIMER = "This tool is not legal or tax advice. Always check the Journal officiel."
OUT_MSG = "I cannot answer: this information is not in the finance laws 2025 and 2026 of my corpus."
REFUSAL_REASONS = {
    "refused_year": "The question mentions a finance law that is not in the corpus (only 2025 and 2026).",
    "refused_score": "No retrieved article was close enough to the question.",
    "refused_llm": "The model judged that the retrieved articles do not answer the question.",
    "refused_format": "The model did not return a valid answer format, so nothing is shown.",
    "refused_unverified": "The model cited no article that was really in its context, so the answer was rejected.",
}
EXAMPLES = [
    "Quel est le taux de droits de douane sur les chauffe-eaux solaires ?",
    "Qu'est-ce qui a changé en 2026 pour l'importation de bovins et ovins vivants ?",
    "Quel est le taux de la régularisation fiscale volontaire ?",
    "Quel est le taux de l'impôt sur le revenu en France en 2026 ?",
]

# ----------------------------------------------------------------- notebook code: years
MONTHS = "janvier|février|mars|avril|mai|juin|juillet|août|septembre|octobre|novembre|décembre"
DATE = re.compile(rf"\b\d{{1,2}}(?:er)?\s+(?:{MONTHS})\s+(?:19|20)\d{{2}}"
                  r"|\b\d{1,2}/\d{1,2}/(?:19|20)\d{2}", re.I)
LAW_YEAR = re.compile(r"(?:loi\s+de\s+finances|\bLF\b)[^.?]{0,40}?\b((?:19|20)\d{2})\b", re.I)
SUPPORTED = {2025, 2026}
YOY = re.compile(r"(?:\b(?:entre|de)\s+20\d{2}\s+(?:et|à)\s+20\d{2}\b)"
                 r"|(?:\ba-t-(?:il|elle)\s+(?:évolué|changé)\b)"
                 r"|(?:\bqu'est-ce qui a changé\b)"
                 r"|(?:\b(?:a changé|a évolué|évolution|évolué|changé|par rapport à)\b)"
                 r"|(?:\b(?:selon|dans|de|pour)?\s*(?:la|les)\s+lois?\s+de\s+finances?\b)"
                 r"|(?:\b20(?:25|26)\b)", re.I)


def years_in(question):
    q = DATE.sub(" ", question)
    return sorted({int(y) for y in re.findall(r"\b(2025|2026)\b", q)}) or [2026]


def search_years(question):
    years = years_in(question)
    if len(years) == 2 or re.search(r"chang|évolu|nouveau|nouveauté|différence|par rapport",
                                    question, re.I):
        return [2025, 2026]
    return years


def unsupported_year(question):
    return bool({int(y) for y in LAW_YEAR.findall(DATE.sub(" ", question))} - SUPPORTED)


def topic_query(question):
    topic = re.sub(r"\s+", " ", YOY.sub(" ", question)).strip(" ?")
    return topic if len(topic) > 15 else question


# ----------------------------------------------------------------- notebook code: retrieval
@st.cache_resource(show_spinner="Loading the embedding model and the index (first launch takes a few minutes)...")
def load_index():
    from sentence_transformers import SentenceTransformer
    with open(CHUNKS_FILE, encoding="utf-8") as f:
        chunks = json.load(f)
    model = SentenceTransformer(EMBED_MODEL)
    vectors = None
    if os.path.exists(VECTORS_FILE):
        vectors = np.load(VECTORS_FILE)
        if len(vectors) != len(chunks):
            vectors = None                                   # chunks changed: recompute
    if vectors is None:
        vectors = np.asarray(model.encode(["passage: " + c["text"] for c in chunks],
                                          normalize_embeddings=True, show_progress_bar=False))
        np.save(VECTORS_FILE, vectors)
    return model, chunks, vectors


def search(question, idx, year, k=5, kind="article"):
    """The k closest chunks of ONE year (years are never mixed)."""
    model, chunks, vectors = idx
    q = model.encode("query: " + question, normalize_embeddings=True)
    scores = vectors @ q
    results = []
    for i in np.argsort(-scores):
        c = chunks[i]
        if c["year"] != year or (kind and c.get("kind", "article") != kind):
            continue
        results.append({**c, "score": float(scores[i])})
        if len(results) == k:
            break
    return results


def retrieve(question, idx, years=None, k=5, k_both=8, max_articles=6):
    _, chunks, _ = idx
    years = years or search_years(question)
    budget = MAX_CONTEXT_CHARS // len(years)
    items, top1 = [], 0.0
    for y in years:
        hits = search(topic_query(question), idx, y, k=k_both if len(years) == 2 else k)
        top1 = max(top1, hits[0]["score"])
        arts = list(dict.fromkeys(h["article"] for h in hits))[:max_articles]
        used = 0
        for a in arts:
            parts = sorted((c for c in chunks if c["year"] == y and c["article"] == a),
                           key=lambda c: c["part"])
            for c in parts:
                if used and used + len(c["text"]) > budget:
                    break
                items.append(c)
                used += len(c["text"])
    return {"years": years, "top1": top1, "items": items}


def build_context(items):
    out = []
    for c in items:
        tag = f"[LF {c['year']} | article {c['article']} | JO p. {c['page']}]"
        if c["amends"]:
            tag += " [MODIFICATION]"
        out.append(f"{tag}\n{c['text']}")
    return "\n\n".join(out)


# ----------------------------------------------------------------- notebook code: generation
SYSTEM = """Tu es un assistant qui explique en français simple les lois de finances algériennes de 2025 et 2026.
RÈGLES
1. Réponds UNIQUEMENT avec les EXTRAITS fournis. Aucune connaissance extérieure, aucun chiffre ou taux absent des extraits.
2. Dans "citations", liste chaque extrait utilisé : l'année de la loi de finances et le numéro de l'article DE LA LOI DE FINANCES (celui de l'en-tête de l'extrait), jamais le numéro d'un article de code cité entre guillemets.
3. Ne mélange jamais les années. Chaque information doit être attribuée à l'année indiquée dans l'en-tête de l'extrait où elle figure ([LF 2025 …] ou [LF 2026 …]). Pour une question sur deux années, écris « En 2025 : … » puis « En 2026 : … » et cite, pour chaque année, les articles utilisés. Si une année ne contient rien sur le sujet, dis-le.
4. Si les extraits ne permettent pas de répondre, mets "refused": true et "answer": "".
5. Un extrait marqué [MODIFICATION] ne fait que modifier un texte existant. Si l'extrait contient une information qui répond en partie à la question, réponds avec seulement ce qui est écrit dans l'extrait (refused: false) et précise que le reste du texte n'est pas dans l'extrait ; ne reconstitue JAMAIS la règle complète.
6. Réponse courte, claire, sans jargon inutile.
Réponds uniquement avec ce JSON, avec "year" en nombre entier et "article" en chaîne entre guillemets : {"refused": false, "answer": "...", "citations": [{"year": 2026, "article": "65"}]}. Si tu refuses : {"refused": true, "answer": "", "citations": []}.7. Vérifie que les extraits traitent exactement du sujet, du pays (Algérie) et de l'année de la question. Des mots en commun ne suffisent pas : si les extraits parlent d'autre chose, mets "refused": true et "answer": "".
8. Pour une question sur l'évolution d'un sujet entre 2025 et 2026, n'affirme qu'une année a changé ou contient une règle que si un extrait de CETTE année traite explicitement du sujet précis de la question. Sinon écris pour cette année : « aucun extrait ne traite de ce sujet », sans rien déduire d'extraits sur un autre sujet."""

LAST = {}


def llm(messages):
    messages = [{**m, "content": m["content"].encode("utf-8", "ignore").decode("utf-8")} for m in messages]
    r = requests.post(OLLAMA_URL, timeout=900, json={
        "model": LLM_NAME, "messages": messages, "stream": False, "format": "json",
        "keep_alive": "30m",
        "options": {"temperature": 0, "seed": 0, "num_ctx": 8192, "num_predict": 600}})
    if r.status_code != 200:
        raise RuntimeError(f"Ollama {r.status_code}: {r.text[:300]}")
    j = r.json()
    LAST.update(prompt_tokens=j.get("prompt_eval_count"), out_tokens=j.get("eval_count"))
    return j["message"]["content"]


def parse_llm(raw):
    try:
        return json.loads(raw)
    except Exception:
        m = re.search(r"\{.*\}", raw, re.S)
        try:
            return json.loads(m.group(0)) if m else None
        except Exception:
            return None


def amendment_notes(cited_items):
    notes, seen = [], set()
    for c in cited_items:
        key = (c["year"], c["article"])
        if key in seen or not c["amends"]:
            continue
        seen.add(key)
        target = c["amended_code"] or "an existing text"
        if c["amended_article"]:
            target += f", article {c['amended_article']}"
        if c["has_unchanged_marker"]:
            notes.append(f"Article {c['article']} of the finance law {c['year']} only amends {target}. "
                         "The passages marked \"sans changement\" are not in the corpus: "
                         "the complete rule cannot be reconstructed here.")
        else:
            notes.append(f"Article {c['article']} of the finance law {c['year']} only amends {target}. "
                         "The full text of that article is in the code itself, outside the corpus.")
    return notes


def answer_question(question, idx, years=None):
    """Same layers as the notebook. Returns a dict; `chunks` = the cited articles (all parts)."""
    res = {"question": question, "status": None, "answer": "", "citations": [], "chunks": [],
           "notes": [], "top1": None, "years": None, "dropped_citations": 0}
    if unsupported_year(question):                                           # layer 0
        res["status"] = "refused_year"
        return res
    ctx = retrieve(question, idx, years=years)
    res["top1"], res["years"] = ctx["top1"], ctx["years"]
    if THRESHOLD is not None and ctx["top1"] < THRESHOLD:                    # layer 1
        res["status"] = "refused_score"
        return res
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": f"EXTRAITS\n{build_context(ctx['items'])}\n\nQUESTION : {question}"}]
    data = parse_llm(llm(messages))                                          # layer 2
    if not isinstance(data, dict):
        res["status"] = "refused_format"
        return res
    if data.get("refused") or not str(data.get("answer", "")).strip():
        res["status"] = "refused_llm"
        return res
    available = {}
    for c in ctx["items"]:
        available.setdefault((c["year"], c["article"]), []).append(c)
    valid, dropped = [], 0
    for cit in data.get("citations") or []:                                  # layer 3
        try:
            key = (int(cit["year"]), str(cit["article"]).strip())
        except Exception:
            dropped += 1
            continue
        if key in available and key not in valid:
            valid.append(key)
        else:
            dropped += 1
    res["dropped_citations"] = dropped
    if not valid:
        res["status"] = "refused_unverified"
        return res
    cited = [available[k] for k in valid]
    res.update(status="answered", answer=str(data["answer"]).strip(), citations=valid,
               chunks=[{**parts[0], "text": "\n".join(p["text"] for p in parts)} for parts in cited],
               notes=amendment_notes([parts[0] for parts in cited]))
    return res


# ----------------------------------------------------------------- page style
CSS = """<style>
#MainMenu, footer {visibility:hidden}
.block-container {padding-top:1.4rem; max-width:1100px}
.hero {background:linear-gradient(135deg,#0E3B2E,#1B5E48); color:#F4EFE4; padding:30px 34px; border-radius:20px; margin-bottom:14px}
.hero h1 {margin:0; font-size:2.1rem; color:#F4EFE4; line-height:1.15}
.hero p {margin:8px 0 14px; color:#CFE0D6; font-size:1.02rem}
.pill {display:inline-block; background:#E0A93B; color:#1B1B1B; padding:4px 13px; border-radius:999px; font-size:.78rem; font-weight:700; margin-right:8px}
.disc {background:#FFF4D6; color:#5A4300; border-left:5px solid #E0A93B; padding:10px 16px; border-radius:10px; font-size:.9rem; margin-bottom:10px}
.card {background:#F7F4EC; color:#15231D; border:1px solid #E1D9C5; border-radius:16px; padding:18px 22px; margin:8px 0; line-height:1.55}
.card.refuse {background:#FCE8E6; color:#6B1A12; border-color:#F0B7B0}
.card.amend {background:#E8F1FB; color:#17385C; border-color:#B7D0EC; font-size:.92rem}
.badge {display:inline-block; background:#0E3B2E; color:#F4EFE4; padding:3px 11px; border-radius:7px; font-size:.76rem; font-weight:700; margin:0 6px 8px 0}
.badge.y25 {background:#7A5C12}
.quote {border-left:4px solid #E0A93B; background:#EFEADB; color:#3B4A42; padding:8px 13px; margin-top:8px; font-style:italic; font-size:.86rem; border-radius:0 9px 9px 0}
.small {font-size:.76rem; color:#6B7A72}
.metric {background:#0E3B2E; color:#F4EFE4; padding:20px 12px; border-radius:16px; text-align:center}
.metric b {display:block; font-size:2.1rem; color:#E0A93B}
.step {background:#F7F4EC; color:#15231D; border-radius:16px; padding:18px; border:1px solid #E1D9C5; height:100%}
.step i {font-style:normal; font-weight:800; font-size:1.6rem; color:#8A5A00}
</style>"""


def esc(t):
    return html.escape(t or "").replace("\n", "<br>")


def badge(c):
    return (f'<span class="badge {"y25" if c["year"] == 2025 else ""}">'
            f'Article {c["article"]} · Law {c["year"]} · JO page {c["page"]}</span>')


def show(res):
    if res["status"] != "answered":
        reason = REFUSAL_REASONS.get(res["status"], "")
        st.markdown(f'<div class="card refuse"><b>🚫 No answer</b><br>{esc(OUT_MSG)}'
                    f'<br><span class="small">Reason: {esc(reason)} (status: {res["status"]})</span></div>',
                    unsafe_allow_html=True)
        return
    badges = "".join(badge(c) for c in res["chunks"])
    st.markdown(f'<div class="card">{badges}<br>{esc(res["answer"])}</div>', unsafe_allow_html=True)
    for note in res["notes"]:
        st.markdown(f'<div class="card amend"><b>ℹ Incomplete answer.</b> {esc(note)}</div>',
                    unsafe_allow_html=True)
    st.markdown("**Extracts used** (what the answer is based on)")
    cols = st.columns(2)
    for i, c in enumerate(res["chunks"]):
        text = c["text"]
        text = text if len(text) <= 900 else text[:900] + " [...]"
        with cols[i % 2]:
            st.markdown(f'<div class="card">{badge(c)}<div class="quote">{esc(text)}</div></div>',
                        unsafe_allow_html=True)
    meta = f'Years searched: {", ".join(map(str, res["years"]))} · best retrieval score {res["top1"]:.2f} (not a confidence)'
    if res.get("seconds") is not None:
        meta += f' · {res["seconds"]:.0f} s'
    if res.get("tokens"):
        meta += f' · {res["tokens"]} prompt tokens'
    if res["dropped_citations"]:
        meta += f' · {res["dropped_citations"]} invalid citation(s) dropped'
    st.markdown(f'<span class="small">{meta}</span>', unsafe_allow_html=True)


def load_results():
    if not os.path.exists(RESULTS_FILE):
        return None
    with open(RESULTS_FILE, encoding="utf-8") as f:
        return json.load(f)


def pct(v):
    return "--" if v is None else f"{100 * v:.0f}%"


def main():
    st.set_page_config(page_title="Algerian Finance Law Assistant", page_icon="📜", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown('<div class="hero"><h1>Algerian Finance Law Assistant</h1>'
                '<p>Ask a question in plain language. Every answer cites the article and the year, '
                'or says clearly that it cannot answer. The corpus is in French, so questions and answers are in French.</p>'
                '<span class="pill">Finance law 2025</span><span class="pill">Finance law 2026</span></div>'
                f'<div class="disc"><b>⚠ Warning:</b> {DISCLAIMER}</div>', unsafe_allow_html=True)

    if not os.path.exists(CHUNKS_FILE):
        st.error(f"`{CHUNKS_FILE}` not found. Run the notebook up to the chunking cell and copy the file next to this one.")
        st.stop()
    idx = load_index()
    _, chunks, _ = idx
    n = {y: len({c["article"] for c in chunks if c["year"] == y and c["article"].isdigit()}) for y in (2025, 2026)}

    with st.sidebar:
        st.markdown("### Options")
        choice = st.radio("Law year", ["Auto", "2025", "2026", "Both"], horizontal=True,
                          help="Auto: the year is read from the question (both years for 'what changed' questions).")
        years = {"Auto": None, "2025": [2025], "2026": [2026], "Both": [2025, 2026]}[choice]
        st.markdown("### Try an example")
        for ex in EXAMPLES:
            if st.button(ex, use_container_width=True):
                st.session_state.queued = ex
        st.markdown("---")
        st.caption(f"Corpus: finance law 2025 ({n[2025]} articles) and finance law 2026 ({n[2026]} articles), French version.")
        st.caption(f"Model: {LLM_NAME} (Ollama) · embeddings: {EMBED_MODEL}")
        if st.button("🗑 Clear chat", use_container_width=True):
            st.session_state.history = []

    tab_chat, tab_eval, tab_how = st.tabs(["💬 Assistant", "📊 Evaluation", "⚙ How it works"])

    with tab_chat:
        if "history" not in st.session_state:
            st.session_state.history = []
        if not st.session_state.history:
            st.info("Ask a question below, or click an example in the sidebar.")
        for q, res in st.session_state.history:
            st.chat_message("user").write(q)
            with st.chat_message("assistant"):
                show(res)
        question = st.chat_input("Posez une question sur la loi de finances...") or st.session_state.pop("queued", None)
        if question:
            st.chat_message("user").write(question)
            with st.chat_message("assistant"):
                try:
                    t0 = time.time()
                    with st.spinner("Searching the articles and writing the answer..."):
                        res = answer_question(question, idx, years=years)
                    res["seconds"], res["tokens"] = time.time() - t0, LAST.get("prompt_tokens")
                    show(res)
                    st.session_state.history.append((question, res))
                except requests.exceptions.ConnectionError:
                    st.error("Cannot reach Ollama at localhost:11434. Start it with `ollama serve` "
                             f"and make sure `{LLM_NAME}` is pulled.")
                except Exception as e:
                    st.error(f"Error: {e}")

    with tab_eval:
        r = load_results()
        if r is None:
            st.info(f"`{RESULTS_FILE}` not found. Run the export cell of the notebook and copy the file next to this one. "
                    "No numbers are shown until real measurements exist.")
        else:
            st.caption(f"Measured on {r.get('n_questions', '?')} test questions "
                       f"({r.get('n_answerable', '?')} answerable, {r.get('n_refuse', '?')} out of corpus).")
            rec = (r.get("recall_at_5") or {}).get("article")
            for col, (label, v) in zip(st.columns(4), [
                    ("Recall@5", rec), ("Answer accuracy", r.get("answer_accuracy")),
                    ("Correct citations", r.get("citations_correct")), ("Correct refusals", r.get("refusals_correct"))]):
                col.markdown(f'<div class="metric"><b>{pct(v)}</b>{label}</div>', unsafe_allow_html=True)
            if r.get("answer_accuracy") is None:
                st.warning("Answer accuracy is not measured yet (manual check or LLM judge).")
            if r.get("recall_at_5"):
                st.markdown("### Result 4.1 · Chunking comparison (Recall@5)")
                df = pd.DataFrame({"Recall@5 (%)": {k: 100 * v for k, v in r["recall_at_5"].items()}})
                st.bar_chart(df, color="#2F7D5B")
                if len({round(v, 2) for v in r["recall_at_5"].values()}) == 1:
                    st.caption("All variants score the same: the test set cannot separate them. Say so in the defence.")
            if r.get("failures"):
                st.markdown("### Failures analysed")
                st.dataframe(pd.DataFrame(r["failures"]), use_container_width=True)

    with tab_how:
        steps = [("1", "Extract", "Read the Journal officiel PDF and clean the text."),
                 ("2", "Chunk", "One chunk per article, with article, year, page and amendment information."),
                 ("3", "Search", "Multilingual-e5 embeddings find the closest chunks, one law year at a time."),
                 ("4", "Answer", "The model answers from the chunks only, every citation is checked, or it refuses.")]
        for col, (num, t, d) in zip(st.columns(4), steps):
            col.markdown(f'<div class="step"><i>{num}</i><h4>{t}</h4>{d}</div>', unsafe_allow_html=True)
        st.markdown("#### Safeguards")
        st.markdown("- Every answer cites the article and the year, and each citation must be in the context given to the model.\n"
                    "- Questions about a law that is not in the corpus (2024, 2027...) are refused before any search.\n"
                    "- The model can refuse when the extracts do not answer.\n"
                    "- Retrieval is done per year and 2025 and 2026 are labelled separately in the context.\n"
                    "- Articles that only amend another code are flagged as incomplete, and the rule is not reconstructed.")


if __name__ == "__main__":
    main()
