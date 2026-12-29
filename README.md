# Paddock growth check (online copy)

Streamlit app. Start: `streamlit run paddock_growth_app.py`.

- **Paddock growth:** coded farms from a private repository, or three invented demo farms when it is not connected. The decline rule is the one in notebook 08.
- **Ask the chatbot:** Claude answers from the ticked paddocks and from own summaries of 19 Teagasc articles. The articles are found through a small knowledge graph (`data/articles_graph.json`, read with networkx).
- **Map and regions:** means per region, only where at least 5 farms are behind a value. The numbers are in a private repository.

There is no study data here. The files in `data/` are the invented demo farms, own summaries of published articles, the list of counties and the map outline. They are made on the PC by `make_online_files.py`, which is not part of this repository.
The chatbot needs `ANTHROPIC_API_KEY` and `CHAT_PASSWORD` in the Streamlit Secrets. The coded farms, the region numbers and "Similar paddocks" need `DATA_TOKEN`. None of them is in this repository.
