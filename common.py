# =============================================================================
# SETTINGS AND DATA USED BY ALL PAGES (online copy: region tables and invented demo farms only)
# =============================================================================
import json
from pathlib import Path

import pandas as pd
import streamlit as st

DATA_DIR      = Path(__file__).resolve().parent / "data"
BOUNDARY_PATH = DATA_DIR / "ireland_counties_26.geojson"
SEASON_COLS   = ["Spring_total", "Mid_total", "Aut_total"]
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

@st.cache_data
def load_model():
    return json.loads((DATA_DIR / "similar_paddocks_model.json").read_text())

@st.cache_data
def load_table(name):
    """region_by_year or region_by_age: real means, only where at least MIN_FARMS farms are behind them."""
    return pd.read_csv(DATA_DIR / f"{name}.csv")

def keep_values():
    """Streamlit forgets a field that is not on the page. Writing the value back keeps it."""
    for key in st.session_state:
        if key.startswith("in_"):
            st.session_state[key] = st.session_state[key]
