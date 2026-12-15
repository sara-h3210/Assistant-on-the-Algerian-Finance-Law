"""Assistant sur la loi de finances algérienne : interface Streamlit (en français).

Fichiers produits par le notebook finance_law_rag.ipynb (à placer à côté de ce fichier) :
  chunks_article.json     les articles découpés            (section 3)
  embeddings_article.npy  les vecteurs, facultatif         (section 4)

Il faut aussi Ollama avec le modèle :   ollama serve   et   ollama pull qwen2.5:7b-instruct
Installation :  pip install -r requirements.txt
Lancement    :  streamlit run interface.py
"""
import html
import json
import os
import re
import time

import numpy as np
import requests
import streamlit as st

# ----------------------------------------------------------------- réglages
CHUNKS_FILE = "chunks_article.json"
VECTORS_FILE = "embeddings_article.npy"
EMBED_MODEL = "intfloat/multilingual-e5-base"
OLLAMA_URL = "http://localhost:11434/api/chat"
LLM_NAME = "qwen2.5:7b-instruct"
MAX_CONTEXT_CHARS = 16000

REFUSAL = ("Je ne trouve pas la réponse dans les lois de finances 2025 et 2026 du corpus. "
           "Je préfère ne pas inventer une réponse.")
DISCLAIMER = "Cet outil ne constitue pas un conseil juridique ou fiscal. Vérifiez toujours le Journal officiel."
REFUSAL_REASONS = {
    "refused_year": "La question porte sur une loi de finances absente du corpus (seules 2025 et 2026 y figurent).",
    "refused_llm": "Le modèle a jugé que les articles retrouvés ne répondent pas à la question.",
    "refused_format": "Le modèle n'a pas rendu un format de réponse valide : rien n'est affiché.",
    "refused_unverified": "Le modèle n'a cité aucun article réellement présent dans son contexte : la réponse est rejetée.",
}
EXAMPLES = [
    "Quel est le taux de droits de douane sur l'importation de bovins et ovins vivants destinés à l'abattage en 2026 ?",
    "Qu'est-ce qui a changé pour la vignette automobile entre 2025 et 2026 ?",
    "Quel est le droit de timbre pour un passeport de 48 pages ?",
    "Quel est le taux de l'impôt sur le revenu en France en 2026 ?",
]

# ----------------------------------------------------------------- code du notebook : années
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


# ----------------------------------------------------------------- code du notebook : recherche
@st.cache_resource(show_spinner="Chargement du modèle d'embeddings et de l'index (1re ouverture : quelques minutes)...")
def load_index():
    from sentence_transformers import SentenceTransformer
    with open(CHUNKS_FILE, encoding="utf-8") as f:
        chunks = json.load(f)
    model = SentenceTransformer(EMBED_MODEL)
    vectors = None
    if os.path.exists(VECTORS_FILE):
        vectors = np.load(VECTORS_FILE)
        if len(vectors) != len(chunks):
            vectors = None                                   # les chunks ont changé : on recalcule
    if vectors is None:
        vectors = np.asarray(model.encode(["passage: " + c["text"] for c in chunks],
                                          normalize_embeddings=True, show_progress_bar=False))
        np.save(VECTORS_FILE, vectors)
    return model, chunks, vectors


def search(question, idx, year, k=5, kind="article"):
    """Les k chunks les plus proches d'UNE seule année de loi (les années ne sont jamais mélangées)."""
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


# ----------------------------------------------------------------- code du notebook : génération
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
        target = c["amended_code"] or "un texte existant"
        if c["amended_article"]:
            target += f", article {c['amended_article']}"
        if c["has_unchanged_marker"]:
            notes.append(f"L'article {c['article']} de la loi de finances {c['year']} ne fait "
                         f"que modifier {target}. Les passages « sans changement » ne figurent pas dans "
                         f"le corpus : la règle complète ne peut pas être reconstituée ici.")
        else:
            notes.append(f"L'article {c['article']} de la loi de finances {c['year']} ne fait "
                         f"que modifier {target}. Le texte complet de cet article figure dans ce code, "
                         f"hors corpus.")
    return notes


def answer_question(question, idx, years=None):
    """Même logique que le notebook (sections 7.5) : trois couches de refus."""
    res = {"question": question, "status": None, "answer": REFUSAL, "citations": [],
           "sources": [], "extracts": [], "notes": [], "top1": None, "years": None,
           "dropped_citations": 0}
    if unsupported_year(question):                                           # couche 0
        res["status"] = "refused_year"
        return res
    ctx = retrieve(question, idx, years=years)
    res["top1"], res["years"] = ctx["top1"], ctx["years"]
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": f"EXTRAITS\n{build_context(ctx['items'])}\n\nQUESTION : {question}"}]
    data = parse_llm(llm(messages))                                          # couche 1
    if not isinstance(data, dict):
        res["status"] = "refused_format"
        return res
    if data.get("refused") or not str(data.get("answer", "")).strip():
        res["status"] = "refused_llm"
        return res
    available = {}                                                           # couche 2
    for c in ctx["items"]:
        available.setdefault((c["year"], c["article"]), []).append(c)
    valid, dropped = [], 0
    for cit in data.get("citations") or []:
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
    res.update(
        status="answered", answer=str(data["answer"]).strip(), citations=valid,
        notes=amendment_notes([p[0] for p in cited]),
        sources=[f"Loi de finances {p[0]['year']}, article {p[0]['article']} (JO p. {p[0]['page']})" for p in cited],
        extracts=[{"label": f"LF {p[0]['year']}, article {p[0]['article']}, JO p. {p[0]['page']}",
                   "text": "\n".join(c["text"] for c in p)} for p in cited])
    return res


# ----------------------------------------------------------------- style de la page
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
</style>"""


def esc(t):
    return html.escape(t or "").replace("\n", "<br>")


def badge(year, label):
    return f'<span class="badge {"y25" if year == 2025 else ""}">{esc(label)}</span>'


def show(res):
    if res["status"] != "answered":
        reason = REFUSAL_REASONS.get(res["status"], "")
        st.markdown(f'<div class="card refuse"><b>🚫 Pas de réponse</b><br>{esc(REFUSAL)}'
                    f'<br><span class="small">Raison : {esc(reason)} (statut : {res["status"]})</span></div>',
                    unsafe_allow_html=True)
        return
    badges = "".join(badge(y, s) for (y, _), s in zip(res["citations"], res["sources"]))
    st.markdown(f'<div class="card">{badges}<br>{esc(res["answer"])}</div>', unsafe_allow_html=True)
    for note in res["notes"]:
        st.markdown(f'<div class="card amend"><b>ℹ Réponse incomplète.</b> {esc(note)}</div>',
                    unsafe_allow_html=True)
    st.markdown("**Extraits utilisés** (ceux sur lesquels repose la réponse)")
    cols = st.columns(2)
    for i, ((year, _), e) in enumerate(zip(res["citations"], res["extracts"])):
        text = e["text"] if len(e["text"]) <= 900 else e["text"][:900] + " [...]"
        with cols[i % 2]:
            st.markdown(f'<div class="card">{badge(year, e["label"])}<div class="quote">{esc(text)}</div></div>',
                        unsafe_allow_html=True)
    meta = (f'Années recherchées : {", ".join(map(str, res["years"]))} · '
            f'meilleur score de recherche {res["top1"]:.2f} (ce n\'est pas une mesure de confiance)')
    if res.get("seconds") is not None:
        meta += f' · {res["seconds"]:.0f} s'
    if res.get("tokens"):
        meta += f' · {res["tokens"]} tokens de prompt'
    if res["dropped_citations"]:
        meta += f' · {res["dropped_citations"]} citation(s) invalide(s) écartée(s)'
    st.markdown(f'<span class="small">{meta}</span>', unsafe_allow_html=True)


def main():
    st.set_page_config(page_title="Assistant loi de finances algérienne", page_icon="📜", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown('<div class="hero"><h1>Assistant sur la loi de finances algérienne</h1>'
                '<p>Posez une question en langage simple. Chaque réponse cite l\'article et l\'année de la loi, '
                'ou indique clairement qu\'elle ne peut pas répondre.</p>'
                '<span class="pill">Loi de finances 2025</span><span class="pill">Loi de finances 2026</span></div>'
                f'<div class="disc"><b>⚠ Avertissement :</b> {DISCLAIMER}</div>', unsafe_allow_html=True)

    if not os.path.exists(CHUNKS_FILE):
        st.error(f"Fichier `{CHUNKS_FILE}` introuvable. Exécutez le notebook jusqu'à la section 3 "
                 "et placez le fichier à côté de `interface.py`.")
        st.stop()
    idx = load_index()
    _, chunks, _ = idx
    n = {y: len({c["article"] for c in chunks if c["year"] == y and c["article"].isdigit()}) for y in (2025, 2026)}

    with st.sidebar:
        st.markdown("### Options")
        choice = st.radio("Année de la loi", ["Auto", "2025", "2026", "Les deux"], horizontal=True,
                          help="Auto : l'année est lue dans la question (les deux années pour les questions « qu'est-ce qui a changé »).")
        years = {"Auto": None, "2025": [2025], "2026": [2026], "Les deux": [2025, 2026]}[choice]
        st.markdown("### Essayer un exemple")
        for ex in EXAMPLES:
            if st.button(ex, width="stretch"):
                st.session_state.queued = ex
        st.markdown("---")
        st.caption(f"Corpus : loi de finances 2025 ({n[2025]} articles) et 2026 ({n[2026]} articles), version française.")
        st.caption(f"Modèle : {LLM_NAME} (Ollama) · embeddings : {EMBED_MODEL}")
        if st.button("🗑 Effacer la conversation", width="stretch"):
            st.session_state.history = []

    if "history" not in st.session_state:
        st.session_state.history = []
    if not st.session_state.history:
        st.info("Posez une question ci-dessous, ou cliquez sur un exemple dans le menu de gauche.")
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
                with st.spinner("Recherche des articles et rédaction de la réponse..."):
                    res = answer_question(question, idx, years=years)
                res["seconds"], res["tokens"] = time.time() - t0, LAST.get("prompt_tokens")
                show(res)
                st.session_state.history.append((question, res))
            except requests.exceptions.ConnectionError:
                st.error("Impossible de joindre Ollama sur localhost:11434. Lancez `ollama serve` "
                         f"et vérifiez que le modèle `{LLM_NAME}` est téléchargé.")
            except Exception as e:
                st.error(f"Erreur : {e}")


if __name__ == "__main__":
    main()