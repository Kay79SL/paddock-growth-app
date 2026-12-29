# =============================================================================
# ARTICLES GRAPH: finds the articles for a question about paddocks
# data/articles_graph.json links topics and varieties to the 19 Teagasc articles. It is made by make_online_files.py on the PC.
#     paddock detail or question  ->  topic or variety  ->  article
# =============================================================================
import json
import re

import networkx as nx
import pandas as pd
import streamlit as st

from common import DATA_DIR

N_ARTICLES = 8          # articles sent to Claude

@st.cache_resource
def load_graph():
    return nx.node_link_graph(json.loads((DATA_DIR / "articles_graph.json").read_text(encoding="utf-8")), edges="edges")

def nodes(kind):
    return [n for n, d in load_graph().nodes(data=True) if d["kind"] == kind]

def paddock_links(d):
    """The topics and varieties one paddock points to, as (paddock detail, topic)."""
    links = [(f"Variety {v}", v) for v in nodes("variety") if v in d["variety"]] + [("Variety", "Variety")]
    if "-" in d["variety"]:
        links.append(("Mixture of varieties", "Mixtures"))
    if d["status"] in ("Watch", "Decline"):
        links += [("Low yield", "Sward age"), ("Low yield", "Weather"), ("Low yield", "Reseeding")]
    if d["age"] is not None:
        links.append(("Sward up to 2 years old", "New swards") if d["age"] <= 2 else ("Sward over 2 years old", "Sward age"))
    if d["drainage"] in ("Moderately drained", "Poorly drained"):
        links.append((d["drainage"], "Drainage"))
    if d["ph"] < 6.3 or d["p"] < 3 or d["k"] < 3:                       # targets in Teagasc (2017): pH 6.3, index 3
        links.append(("Low soil pH, P or K", "Soil fertility"))
    return links

def question_links(question):
    """The topics and varieties named in the question."""
    words = set(re.findall(r"[a-z-]+", question.lower()))
    return ([("Your question", t) for t in nodes("topic") if words & set(load_graph().nodes[t]["words"])]
            + [("Your question", v) for v in nodes("variety") if v.lower() in question.lower()])

def find_articles(question, details):
    """The articles with the most links to the question and the paddocks. A topic in the question counts 3 times.
    Gives the article names and the links used (table with detail, topic, article)."""
    G      = load_graph()
    links  = question_links(question) + [link for d in details for link in paddock_links(d)]
    links  = list(dict.fromkeys(links))
    table  = pd.DataFrame([(detail, topic, article) for detail, topic in links for article in G[topic]], columns=["detail", "topic", "article"])
    points = table["detail"].eq("Your question") * 2 + 1
    best   = points.groupby(table["article"], sort=False).sum().sort_values(ascending=False, kind="stable").head(N_ARTICLES).index
    return list(best), table[table["article"].isin(best)]

def as_text(articles):
    """The summaries of the articles, as Claude reads them."""
    text = ""
    for a in articles:
        d = load_graph().nodes[a]
        text += f"[{d['source']}] {a}{' (only the abstract was read)' if d['abstract_only'] else ''}\n"
        text += "".join(f"{part}: {words}\n" for part, words in d["summary"].items()) + "\n"
    return text
