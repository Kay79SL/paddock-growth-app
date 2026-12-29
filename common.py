# =============================================================================
# SETTINGS AND DATA USED BY ALL PAGES (online copy: invented demo farms; the study's files are in a private repo)
# =============================================================================
import io
import json
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

DATA_DIR      = Path(__file__).resolve().parent / "data"
BOUNDARY_PATH = DATA_DIR / "ireland_counties_26.geojson"
SEASON_COLS   = ["Spring_total", "Mid_total", "Aut_total"]
STUDY_FILES   = "https://api.github.com/repos/Kay79SL/paddock-growth-data/contents/"      # private repo
MIN_PADDOCKS  = 4       # paddocks a farm needs in a year for the farm's mean (notebook 08)
MIN_FARMS     = 5       # a region value needs at least this many farms (notebook 07)

@st.cache_data
def load_data():
    """The invented demo farms."""
    df = pd.read_csv(DATA_DIR / "demo_farms.csv")
    # farm's mean in each year (sowing year left out), and each paddock as % of it
    farm_year = df[df["age"] >= 1].groupby(["Farm_number", "YEAR"])["Total_DM_S"].agg(FARM_MEAN="mean", N="size")
    df = df.join(farm_year, on=["Farm_number", "YEAR"])
    df["PCT"] = (100 * df["Total_DM_S"] / df["FARM_MEAN"]).where(df["N"] >= MIN_PADDOCKS)
    return df

def secret(name):
    """A line of Streamlit's Secrets, or None when it is not there."""
    try:
        return st.secrets.get(name)
    except FileNotFoundError:
        return None

@st.cache_data(ttl=3600, show_spinner=False)
def study_file(name, token):
    """Text of one file in the private repo."""
    answer = requests.get(STUDY_FILES + name, headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github.raw+json"}, timeout=20)
    answer.raise_for_status()
    return answer.content.decode("utf-8")

def load_study(name):
    """A file of the private repo, or None when the app has no working access to it (DATA_TOKEN in the Secrets)."""
    if not secret("DATA_TOKEN"):
        return None
    try:
        text = study_file(name, secret("DATA_TOKEN"))
    except requests.RequestException:
        return None
    return json.loads(text) if name.endswith(".json") else pd.read_csv(io.StringIO(text))

def keep_values():
    """Streamlit forgets a field that is not on the page. Writing the value back keeps it."""
    for key in st.session_state:
        if key.startswith("in_"):
            st.session_state[key] = st.session_state[key]
