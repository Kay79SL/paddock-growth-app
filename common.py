# =============================================================================
# SETTINGS AND DATA USED BY ALL PAGES (online copy: the study's files are in a private repo)
# =============================================================================
import io
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

DATA_DIR      = Path(__file__).resolve().parent / "data"
BOUNDARY_PATH = DATA_DIR / "ireland_counties_26.geojson"
SEASON_COLS   = ["Spring_total", "Mid_total", "Aut_total"]
STUDY_FILES   = "https://api.github.com/repos/Kay79SL/paddock-growth-data/contents/"      # private repo
COLUMNS       = ["Farm_number", "PADDOCK", "YEAR", "REGION", "VARIETY", "DRAINAGE", "YEAR_SOW", "age", "Total_DM_S",
                 "Grazing_Total", "Silage_Total", "SOILPH", "P_INDEX", "K_INDEX", "SOWING_TYPE", "SOWING_RATE",
                 "W_spring_water_balance_mm", "W_mid_wet_dry_class"] + SEASON_COLS
MIN_PADDOCKS  = 4       # paddocks a farm needs in a year for the farm's mean (notebook 08)
MIN_FARMS     = 5       # a region value needs at least this many farms (notebook 07)

def secret(name):
    """A line of Streamlit's Secrets, or None when it is not there."""
    try:
        return st.secrets.get(name)
    except FileNotFoundError:
        return None

@st.cache_data(ttl=3600, show_spinner="Reading the data")
def study_file(name, token, columns):
    """One file of the private repo."""
    answer = requests.get(STUDY_FILES + name, headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github.raw+json"}, timeout=30)
    answer.raise_for_status()
    return answer.json() if name.endswith(".json") else pd.read_csv(io.BytesIO(answer.content), usecols=columns, low_memory=False)

def load_study(name, columns=None):
    """A file of the private repo, or None when the app has no working access to it (DATA_TOKEN in the Secrets)."""
    if not secret("DATA_TOKEN"):
        return None
    try:
        return study_file(name, secret("DATA_TOKEN"), columns)
    except requests.RequestException:
        return None

@st.cache_data
def add_farm_means(df):
    """Farm's mean in each year (sowing year left out), and each paddock as % of it."""
    df[["VARIETY", "DRAINAGE"]] = df[["VARIETY", "DRAINAGE"]].fillna("Unknown")
    farm_year = df[df["age"] >= 1].groupby(["Farm_number", "YEAR"])["Total_DM_S"].agg(FARM_MEAN="mean", N="size")
    df = df.join(farm_year, on=["Farm_number", "YEAR"])
    df["PCT"] = (100 * df["Total_DM_S"] / df["FARM_MEAN"]).where(df["N"] >= MIN_PADDOCKS)
    return df

def load_data():
    """The study's farms with coded IDs (paddock_model_ready.csv in the private repo), or the invented demo farms when it can't be reached."""
    farms = load_study("paddock_model_ready.csv", COLUMNS)
    return add_farm_means(pd.read_csv(DATA_DIR / "demo_farms.csv") if farms is None else farms)

def keep_values():
    """Streamlit forgets a field that is not on the page. Writing the value back keeps it."""
    for key in st.session_state:
        if key.startswith("in_"):
            st.session_state[key] = st.session_state[key]
