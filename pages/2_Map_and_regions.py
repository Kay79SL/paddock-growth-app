# =============================================================================
# MAP AND REGIONS: the plots of the notebooks (code in plots.py), from the tables in data/
# =============================================================================
import pandas as pd
import streamlit as st

import plots
from common import DATA_DIR, MIN_FARMS, SEASON_COLS, keep_values, load_study

st.set_page_config(page_title="Map and regions", layout="wide")
keep_values()
by_year  = load_study("region_by_year.csv")
by_age   = load_study("region_by_age.csv")
if by_year is None or by_age is None:
    st.title("Map and regions")
    st.info("The region numbers are not connected. The owner of the app has to add DATA_TOKEN in the app's Secrets, or renew it.")
    st.stop()
counties = pd.read_csv(DATA_DIR / "county_regions.csv").set_index("COUNTY")["REGION"].to_dict()
years    = by_year[by_year["YEAR"] != "All years"]

# filters
region = st.sidebar.selectbox("Region", ["All regions"] + sorted(set(counties.values())))
year   = st.sidebar.selectbox("Year", ["All years"] + sorted(years["YEAR"].unique(), reverse=True))
st.sidebar.caption(f"A value is shown only when at least {MIN_FARMS} farms are behind it. Means are rounded to 100 kg. The year changes the numbers at the top and the map.")
chosen = by_year[by_year["YEAR"] == year]
top    = chosen[chosen["REGION"] == region]
enough = len(top) > 0 and top["farms"].notna().all()

# numbers at the top
st.title("Map and regions")
st.markdown(f"**{region}, {year}**, mean kg DM/ha")
m = st.columns(5)
for box, name in zip(m, ["Total_DM_S"] + SEASON_COLS):
    box.metric(name, f"{top[name].iloc[0]:,.0f}" if enough else "-")
m[4].metric("Farms", f"{top['farms'].iloc[0]:.0f}" if enough else f"under {MIN_FARMS}")

# map and seasonal growth side by side, the other plots full width under them
left, right = st.columns(2, gap="large")
with left:
    st.subheader("Mean Total_DM_S per Region")
    st.plotly_chart(plots.region_map(chosen, counties, region), width="stretch", config={"displayModeBar": False})
    st.caption(f"Move the mouse over a region to see its numbers. Grey: fewer than {MIN_FARMS} farms. White: no data or another region. The number in brackets is the difference from the mean of all regions.")
with right:
    st.subheader("Seasonal growth by year")
    st.plotly_chart(plots.seasonal_growth_by_year(by_year[by_year["REGION"] == region]), width="stretch", config={"displayModeBar": False})
    st.caption(f"{region}. Each season against its own mean of all years. Teal: above the mean. Brown: below. Move the mouse over a bar to see the kg.")
st.subheader("Mean grass growth per region")
st.plotly_chart(plots.region_by_year(years, region), width="stretch", config={"displayModeBar": False})
st.caption(f"Teal: above the mean of all regions. Brown: below. Blank where fewer than {MIN_FARMS} farms. Regions with the highest mean are at the top. Same numbers as notebook 07, section 3.")
st.subheader(f"Sward age, {region}")
st.plotly_chart(plots.sward_age(by_age[by_age["REGION"] == region]), width="stretch", config={"displayModeBar": False})
st.caption("All years. Age 0 is the sowing year. From notebook 03, section 9.1.")
