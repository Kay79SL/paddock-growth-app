# =============================================================================
# ASK THE CHATBOT
# The ticked paddocks come from paddock_growth_app.py. graph.py finds the articles that fit them, and Claude answers from both.
# Claude sees codes (P01, P02, ...) instead of the farm and paddock IDs. The page puts the IDs back.
# =============================================================================
import anthropic
import streamlit as st

import plots
from common import keep_values
from graph import as_text, find_articles, load_graph, nodes

CLAUDE        = "claude-opus-5-6"
MAX_QUESTIONS = 10      # per visit, because all visitors use the same paid key
FIRST_ASK = "Analyse these paddocks using the Teagasc articles. Which ones need attention, what could explain it, and what should the farmer check first?"

RULES = """You help a grassland researcher in Ireland read the yield records of paddocks on one dairy farm. The farm is an invented example.
Use only two sources: the PADDOCK DATA and the ARTICLES given to you. The articles are all from Teagasc. Do not use other knowledge and do not make up numbers or references.
- The status of each paddock (No decline, Watch, Decline) and all percentages are already calculated. Use them as they are, do not recalculate them.
- The soil pH, P index and K index are in the data. Read them before you suggest checking the soil. Index 4 is the highest.
- Only say that a variety lasts longer or copes better if an article says so. A high yield does not show that.
- When you use an article, cite it exactly as it is named in the ARTICLES, for example (Hearn et al., 2023). Say so when only its abstract was read.
- Keep apart what the data show, what the articles say, and what is only a possible explanation. The data can't prove a cause.
- Before you use a finding to explain a paddock, check that it fits the paddock: its sward age, drainage and variety. A finding about new swards does not explain an old one.
- If the articles do not cover something, say that. Do not predict future yields.
- Call the paddocks by the names in the data, such as Paddock P01.
- Write in plain English with short headings: What the data show, What the articles say, What to check. Keep it under 400 words unless asked for more."""

st.set_page_config(page_title="Ask the chatbot", layout="wide")
keep_values()
ss = st.session_state

# =============================================================================
# CLAUDE
# =============================================================================
def secret(name):
    """A value from the app's Secrets. On the PC it can also stand in .streamlit/secrets.toml."""
    try:
        return st.secrets[name]
    except (FileNotFoundError, KeyError):
        return None

def ask_claude(key, system, messages):
    client = anthropic.Anthropic(api_key=key)
    with client.beta.messages.stream(
            model=CLAUDE, max_tokens=16000, thinking={"type": "adaptive"}, output_config={"effort": "medium"},
            betas=["server-side-fallback-2026-07-01"], fallbacks="default",
            system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}], messages=messages) as stream:
        yield from stream.text_stream
        reason = stream.get_final_message().stop_reason
    if reason == "refusal":
        raise RuntimeError("Claude declined to answer this question. Try to word it another way.")
    if reason == "max_tokens":
        yield "\n\n*(The answer was cut off because it was too long.)*"

# =============================================================================
# LEFT PANEL
# =============================================================================
side = st.sidebar
key  = secret("ANTHROPIC_API_KEY")
if key:                                                                 # the saved key is paid by the owner, so visitors need the password
    side.header("Password")
    typed = side.text_input("Password for the chatbot", type="password", help="Ask the person who shared the app with you.")
    if not secret("CHAT_PASSWORD") or typed != secret("CHAT_PASSWORD"):
        key = None
        side.warning("This password is not right." if typed else "Type the password to use the chatbot.")
else:
    side.header("Claude")
    key = side.text_input("Claude API key", type="password", help="From platform.claude.com. It is kept only until you close the app.")
side.header("Teagasc articles")
side.expander(f"{len(nodes('article'))} articles in the graph").markdown("\n".join(f"- {a}" for a in sorted(nodes("article"))))
side.caption("The question and the ticked paddocks go to Claude (Anthropic). Don't type names or other personal details.")

# =============================================================================
# CHAT
# =============================================================================
st.title("Ask the chatbot")
data = ss.get("chat_data")
if not data:
    st.info("Tick one or more paddocks in the table first, then press the button under it.")
    st.page_link("paddock_growth_app.py", label="Go to the paddocks")
    st.stop()

def hide(text):
    """Farm number and paddock IDs to codes, before the text goes to the model."""
    for paddock, code in data["codes"].items():
        text = text.replace(str(paddock), code)
    return text.replace(data["farm"], "this farm").replace(data["farm"].lower(), "this farm")

def short_name(article):
    """Source of an article. Two articles have the same source, so there the title is added."""
    source = load_graph().nodes[article]["source"]
    same   = [a for a in nodes("article") if load_graph().nodes[a]["source"] == source]
    return source if len(same) == 1 else f"{source}: {article.split()[0].lower()}"

def show(text):
    """Codes back to paddock IDs, for the page."""
    for paddock, code in data["codes"].items():
        text = text.replace(code, str(paddock))
    return text

if ss.get("chat_for") != data["text"]:                                  # new paddocks: start a new chat
    ss["chat_for"], ss["chat"] = data["text"], []
chat = ss["chat"]                                                       # list of {role, content}, as the models expect it

st.markdown(f"Farm **{data['farm']}**, paddocks **{', '.join(map(str, data['codes']))}**")
with st.expander("Data copied from the table"):
    st.markdown("Claude sees these codes: " + ", ".join(f"{code} = {paddock}" for paddock, code in data["codes"].items()))
    st.code(data["text"], language=None)
for i, turn in enumerate(chat):
    with st.chat_message(turn["role"]):
        st.markdown(show(turn["content"]))
        if "links" in turn:
            with st.expander(f"How the articles were found ({turn['links']['article'].nunique()} of {len(nodes('article'))})"):
                short = turn["links"].assign(article=[short_name(a) for a in turn["links"]["article"]])
                st.plotly_chart(plots.articles_used(short, 45 * max(short.nunique()) + 40), width="stretch", key=f"graph_{i}", config={"displayModeBar": False})

asked = ss.setdefault("asked", 0)
ready = bool(key) and asked < MAX_QUESTIONS
if asked >= MAX_QUESTIONS:
    st.warning(f"You have reached the limit of {MAX_QUESTIONS} questions for this visit.")
ask   = st.chat_input("Ask about these paddocks", disabled=not ready)
if not chat and st.button("Analyse these paddocks", type="primary", disabled=not ready):
    ask = FIRST_ASK

if ask:
    st.chat_message("user").markdown(ask)
    question = {"role": "user", "content": hide(ask)}
    # the first question is general, so there the paddocks alone choose the articles
    articles, links = find_articles("" if ask == FIRST_ASK else ask, data["details"])
    system   = f"{RULES}\n\nPADDOCK DATA\n{data['text']}\n\nARTICLES\n{as_text(articles)}"
    messages = [{"role": t["role"], "content": t["content"]} for t in chat] + [question]
    answer   = ""
    place    = st.chat_message("assistant").empty()
    place.markdown("*Reading the data and the articles...*")
    try:
        for piece in ask_claude(key, system, messages):
            answer += piece
            place.markdown(show(answer))
    except anthropic.AuthenticationError:
        st.error("The Claude API key is not accepted. Check the key in the left panel or in Secrets.")
    except anthropic.APIConnectionError:
        st.error("Claude could not be reached. Check that you are online.")
    except Exception as e:
        st.error(f"The model stopped with an error: {e}")
    else:
        ss["asked"] += 1
        chat += [question, {"role": "assistant", "content": answer, "links": links}]
        st.rerun()

if chat:
    st.caption("Claude can make mistakes. Check each claim against the article before you use it.")
    a, b, _ = st.columns([1, 1, 3])
    a.download_button("Save the chat", show("\n\n".join(t["content"] for t in chat)), file_name=f"chat_{data['farm']}.txt", width="stretch")
    if b.button("Start again", width="stretch"):
        ss["chat"] = []
        st.rerun()
