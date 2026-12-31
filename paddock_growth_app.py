# =============================================================================
# PADDOCK GROWTH CHECK, ONLINE COPY
# Start on the PC: double-click start_app.bat, or in a terminal in this folder:
#                  python -m streamlit run paddock_growth_app.py
# common.py = settings and data, graph.py = articles graph, plots.py = all charts, pages = chatbot and map.
# The farms come from the private repo, or are invented when it is not connected. The app only reads the data, it saves nothing.
# =============================================================================
import math

import numpy as np
import pandas as pd
import streamlit as st

import plots
from common import MIN_PADDOCKS, keep_values, load_data, load_study

FIRST_FARM = "F040"
DRAINAGE   = ["Well drained", "Moderately drained", "Poorly drained", "Unknown"]
MIN_AGE    = 2          # swards are compared from age 2 (notebook 08)
LOW        = 0.90       # low = 10% or more below the earlier level (notebook 08)

st.set_page_config(page_title="Paddock growth check", layout="wide", initial_sidebar_state=370)
st.markdown("<style>.stMainBlockContainer{padding-top:2.5rem} [data-testid^=stNumberInputStep]{display:none}</style>", unsafe_allow_html=True)
keep_values()
ss, side = st.session_state, st.sidebar
df     = load_data()
DEMO   = df["Farm_number"].str.startswith("Demo").all()                 # invented farms, when the private repo is not connected
MODEL  = load_study("similar_paddocks_model.json")       # None when the private repo is not connected
SEASON = int(df["YEAR"].max()) + 1                                     # the season to enter

# =============================================================================
# LOW NEXT YEAR (decision tree)
# =============================================================================
# in 100 paddocks, how many were in the farm's bottom 25% the next year: last year up to 100%, above 100%, not known
LOW_NEXT = {"up to 85": (57, 40, 55), "85 to 100": (39, 28, 36), "above 100": (29, 16, 18)}
AVERAGE  = 29

def low_next(g, year):
    """% of the farm's mean this year and last year, and the number of the tree. None when this year is missing."""
    if year not in g.index:
        return None
    this, last = g[year], g.get(year - 1)
    group = LOW_NEXT["up to 85" if this <= 85 else "85 to 100" if this <= 100 else "above 100"]
    return this, last, group[2 if last is None else 0 if last <= 100 else 1]

# =============================================================================
# DECLINE RULE (notebook 08)
# =============================================================================
def check(g, year):
    """g = the paddock as % of the farm's mean, by year. Gives the status and the earlier level."""
    if len(g) < 3:
        return "Too few years", None
    if g.index[-1] != year:
        return "No comparison", None
    if len(g) >= 4 and year - 1 in g.index:
        level = g.iloc[:-2].mean()
        if g[year] <= LOW * level and g[year - 1] <= LOW * level:
            return "Decline", level
    level = g.iloc[:-1].mean()
    return ("Watch" if g[year] <= LOW * level else "No decline"), level

def similar(g, sown, variety, drainage):
    """How often similar paddocks declined (small mixed-effects model on the data of notebook 08)."""
    if len(g) < 2 or MODEL is None:
        return "-"
    level = g.mean()
    x = {"LEVEL": level, "LAST_PCT": 100 * (g.iloc[-1] / g.iloc[:-1].mean() - 1), "PREV_PCT": 100 * (g.iloc[-2] / level - 1),
         "SPREAD": g.std(), "AGE_NEXT": g.index[-1] + 1 - sown}
    b = MODEL["b"]
    variety_effect = {v["v"]: v["e"] for v in MODEL["v"]}.get(variety, 0)
    eta = b["(Intercept)"] + b.get("DR" + drainage, 0) + variety_effect
    eta += sum(b[k] * (x[k] - MODEL["mu"][k]) / MODEL["sd"][k] for k in x)
    p = 1 / (1 + math.exp(-eta))
    return "20%" if p > MODEL["q"][3] else "7%" if p > MODEL["q"][2] else "4%"

# =============================================================================
# LEFT PANEL: FILTERS
# =============================================================================
side.header("Filters")
region = side.selectbox("Region", ["All regions"] + sorted(df["REGION"].unique()), key="in_region")
farms  = sorted(df["Farm_number"].unique() if region == "All regions" else df.loc[df["REGION"] == region, "Farm_number"].unique())
if ss.get("in_farm") not in farms:
    ss["in_farm"] = FIRST_FARM if FIRST_FARM in farms else farms[0]
farm = side.selectbox("Farm number", farms, key="in_farm")

records  = df[df["Farm_number"] == farm].sort_values(["PADDOCK", "YEAR"])
last     = int(records["YEAR"].max())
now      = records[records["YEAR"] == last].set_index("PADDOCK")       # paddocks in the farm's last recorded year
paddocks = [int(p) for p in now.index]

pick_paddock  = side.multiselect("Paddock", paddocks, placeholder="All paddocks", key=f"in_p_{farm}")
pick_variety  = side.multiselect("Variety", sorted(now["VARIETY"].unique()), placeholder="All varieties", key=f"in_v_{farm}")
pick_drainage = side.multiselect("Drainage", [d for d in DRAINAGE if d in set(now["DRAINAGE"])], placeholder="All drainage classes", key=f"in_d_{farm}")
visible = [p for p in paddocks if (not pick_paddock or p in pick_paddock)
           and (not pick_variety or now.loc[p, "VARIETY"] in pick_variety)
           and (not pick_drainage or now.loc[p, "DRAINAGE"] in pick_drainage)]

# =============================================================================
# LEFT PANEL: DATA ENTRY
# =============================================================================
def clear():
    """Empty DM, and variety, year sown and drainage from the records."""
    for p in paddocks:
        sown = now.loc[p, "YEAR_SOW"]
        ss[f"in_grazed_{p}"] = ss[f"in_silage_{p}"] = None
        ss[f"in_variety_{p}"], ss[f"in_drainage_{p}"] = now.loc[p, "VARIETY"], now.loc[p, "DRAINAGE"]
        ss[f"in_sown_{p}"] = None if pd.isna(sown) else int(sown)

def example():
    """Last year's DM times a random number, to try the app."""
    for p in paddocks:
        f = np.random.default_rng(p).uniform(0.78, 1.12)
        ss[f"in_grazed_{p}"] = int(round(now.loc[p, "Grazing_Total"] * f, -2))
        ss[f"in_silage_{p}"] = int(round(now.loc[p, "Silage_Total"] * f, -2))

if f"in_grazed_{paddocks[0]}" not in ss:
    clear()

side.header(f"Enter the {SEASON} season")
side.caption(f"DM of the whole season in kg DM/ha, for at least {MIN_PADDOCKS} paddocks.")
a, b = side.columns(2)
a.button("Fill in example", on_click=example, width="stretch", help="Made-up numbers, to try the app")
b.button("Clear", on_click=clear, width="stretch")

varieties = sorted(df["VARIETY"].unique())
for p in visible:
    box = side.container(border=True)
    box.markdown(f"**Paddock {p}**")
    a, b = box.columns(2)
    a.number_input("Grazed DM", 0, 30000, None, 100, placeholder="kg", key=f"in_grazed_{p}")
    b.number_input("Silage", 0, 30000, None, 100, placeholder="kg", key=f"in_silage_{p}")
    with box.expander("Variety, sown, drainage"):
        st.selectbox("Variety", varieties, key=f"in_variety_{p}")
        st.number_input("Year sown", 1950, SEASON, None, 1, placeholder="year", key=f"in_sown_{p}")
        st.selectbox("Drainage", DRAINAGE, key=f"in_drainage_{p}")

# =============================================================================
# RESULTS
# =============================================================================
sown  = {p: ss[f"in_sown_{p}"] for p in paddocks}
typed = {p: ss[f"in_grazed_{p}"] + (ss[f"in_silage_{p}"] or 0) for p in paddocks if ss[f"in_grazed_{p}"] is not None}
in_mean = [dm for p, dm in typed.items() if (sown[p] or 0) < SEASON]   # paddocks sown this season are not in the farm's mean
entered = len(in_mean) >= MIN_PADDOCKS
year    = SEASON if entered else last
mean    = np.mean(in_mean) if entered else now["FARM_MEAN"].max()

growth, rows = {}, []
for p in paddocks:
    rec = records[records["PADDOCK"] == p]
    if pd.notna(now.loc[p, "YEAR_SOW"]):
        rec = rec[rec["YEAR_SOW"] == now.loc[p, "YEAR_SOW"]]           # the last sowing only
    g   = rec[rec["YEAR"] - (sown[p] or SEASON) >= MIN_AGE].set_index("YEAR")["PCT"].dropna()
    if entered and p in typed and SEASON - (sown[p] or SEASON) >= MIN_AGE:
        g.loc[SEASON] = 100 * typed[p] / mean
    status, level = check(g, year)
    growth[p] = g
    rows.append({"Paddock": p, "Variety": ss[f"in_variety_{p}"], "Status": status,
                 "Low next year": f"{low_next(g, year)[2]}%" if low_next(g, year) else "-",
                 f"Total DM {year}": typed.get(p) if entered else now.loc[p, "Total_DM_S"],
                 "% of farm's mean": g.get(year), "Earlier level %": level,
                 "Similar paddocks declined": "-" if status in ("Decline", "No comparison") else similar(g, sown[p], ss[f"in_variety_{p}"], ss[f"in_drainage_{p}"])})
results = pd.DataFrame(rows).set_index("Paddock").astype({f"Total DM {year}": float, "% of farm's mean": float, "Earlier level %": float})

st.title("Paddock growth check")
if DEMO:
    st.info("The farms on this page are invented, to show how the check works. No real farm is shown.")
if entered:
    st.markdown(f"Farm **{farm}**, season **{SEASON}**, with the numbers you entered.")
elif in_mean:
    st.info(f"{len(in_mean)} of {MIN_PADDOCKS} paddocks entered. The farm's mean needs at least {MIN_PADDOCKS} paddocks "
            f"sown before {SEASON}. Until then the results show {last}.")
else:
    st.markdown(f"Farm **{farm}**, season **{last}**, from the records. Enter {SEASON} in the left panel to update it.")
if not visible:
    st.warning("No paddock matches the filters.")
    st.stop()

table = results.loc[visible]
share = lambda n: {"value": f"{n} of {len(table)}", "delta": f"{100 * n / len(table):.0f}%", "delta_color": "off", "delta_arrow": "off"}   # paddocks of this farm
m = st.columns([1.5, 1, 1, 1, 1.2])
m[0].metric(f"Farm's mean {year}", "-" if pd.isna(mean) else f"{mean:,.0f} kg")
for box, status in zip(m[1:], ["No decline", "Watch", "Decline"]):
    box.metric(status, **share((table["Status"] == status).sum()))
higher = [p for p in visible if low_next(growth[p], year) and low_next(growth[p], year)[2] > AVERAGE]
m[4].metric("May be low next year", **share(len(higher)), help=f"Paddocks with a higher chance than average ({AVERAGE}%) of being in the farm's bottom 25% next year")

# table with tick boxes
st.caption("Tick the paddocks you want to ask the chatbot about.")
tick_all = st.checkbox("Select all paddocks", key=f"in_all_{farm}")
show = table.reset_index().astype({"Paddock": str})
show.insert(0, "Select", tick_all)
style = show.style.map(lambda s: f"color: {plots.STATUS_COLOURS[s]}; font-weight: 600", subset=["Status"]).format(
    {f"Total DM {year}": "{:,.0f}", "% of farm's mean": "{:.0f}", "Earlier level %": "{:.0f}"}, na_rep="-")
edited = st.data_editor(style, hide_index=True, width="stretch", height=min(38 + 35 * len(show), 400),
                        disabled=list(show.columns[1:]), key=f"ticks_{farm}_{tick_all}_{visible}")
ticked = [p for p, on in zip(visible, edited["Select"]) if on]

# =============================================================================
# TICKED PADDOCKS TO THE CHATBOT
# =============================================================================
def copy_data():
    """The data of the ticked paddocks as text. The model sees codes (P01, P02, ...), not the farm number or paddock IDs."""
    codes = {p: f"P{i:02d}" for i, p in enumerate(ticked, 1)}
    text  = f"""Season checked: {year} ({"this season's DM was typed in by the user" if entered else "from the records"})
Farm's mean total DM in {year}: {mean:,.0f} kg DM/ha
Rule: Watch = at least 10% below its earlier level in the last year. Decline = at least 10% below two years in a row.
Earlier level = mean of the earlier years on the same sowing from age 2, as % of the farm's mean.
"""
    for p in ticked:
        r, n, g = results.loc[p], now.loc[p], growth[p]
        text += f"\nPaddock {codes[p]}\nStatus: {r['Status']}"
        if pd.notna(r["Earlier level %"]):
            change = 100 * (g[year] / r["Earlier level %"] - 1)
            text += (f". In {year} it was {g[year]:.0f}% of the farm's mean. Its earlier level was {r['Earlier level %']:.0f}%. So it is "
                     f"{abs(change):.1f}% {'below' if change < 0 else 'above'} its earlier level (compared with the rest of the farm, not in kg).")
        text += (f"\nVariety: {r['Variety']}. Year sown: {sown[p] or 'not known'}. Sward age in {year}: {year - sown[p] if sown[p] else 'not known'}. "
                 f"Drainage: {ss[f'in_drainage_{p}']}.\nSoil pH {n['SOILPH']:.1f}, P index {n['P_INDEX']:.0f}, K index {n['K_INDEX']:.0f}. "
                 f"Sown in {sown[p] or 'not known'}: {n['SOWING_TYPE']}, {n['SOWING_RATE']:.1f} kg/ha.\n").replace("nan", "not known")
        h = records[records["PADDOCK"] == p]
        history = pd.DataFrame({"Year": h["YEAR"], "Total DM": h["Total_DM_S"], "Grazed DM": h["Grazing_Total"], "Silage": h["Silage_Total"],
                                "% of farm's mean": h["YEAR"].map(g), "Spring water balance (mm)": h["W_spring_water_balance_mm"], "Year sown": h["YEAR_SOW"]})
        if p in typed:
            history.loc[len(df)] = [SEASON, typed[p], ss[f"in_grazed_{p}"], ss[f"in_silage_{p}"] or 0, g.get(SEASON), None, sown[p]]
        text += history.astype(float).round().astype("Int64").to_csv(index=False, sep="|", na_rep="not known", lineterminator="\n")
    details = [{"variety": results.loc[p, "Variety"], "status": results.loc[p, "Status"], "age": year - sown[p] if sown[p] else None,
                "drainage": ss[f"in_drainage_{p}"], "ph": now.loc[p, "SOILPH"], "p": now.loc[p, "P_INDEX"], "k": now.loc[p, "K_INDEX"]} for p in ticked]
    return {"farm": farm, "codes": codes, "text": text, "details": details}

if st.button(f"Ask the chatbot about {len(ticked)} paddock{'' if len(ticked) == 1 else 's'}" if ticked else "Ask the chatbot", type="primary", disabled=not ticked):
    ss["chat_data"] = copy_data()
    st.switch_page("pages/1_Ask_the_chatbot.py")

# =============================================================================
# CHARTS
# =============================================================================
ALL  = "All paddocks"
a, b = st.columns([1, 2], vertical_alignment="bottom")
need = [i for i, s in enumerate(table["Status"], 1) if s in ("Decline", "Watch")]
one  = a.selectbox("Show paddock", [ALL] + visible, index=need[0] if need else 1, key=f"one_{farm}")
view = b.segmented_control("Chart", ["Against the farm", "Growth in kg", "Seasonal growth", "Next year"], default="Against the farm") or "Against the farm"

def explain(p):
    """The result of one paddock in words."""
    status, level, g = results.loc[p, "Status"], results.loc[p, "Earlier level %"], growth[p]
    if status == "No comparison":
        return f"This paddock can't be compared in {year}: it has no DM for that year, or the farm has fewer than {MIN_PADDOCKS} paddocks."
    if sown[p] is None:
        return "The year sown is missing in the records. Enter it in the left panel to see the comparison."
    if status == "Too few years":
        return "There are not enough years on this sowing to judge a decline. The app needs two earlier years and the last one."
    change = 100 * (g[year] / level - 1)
    text   = f"In {year} this paddock was {abs(change):.1f}% {'below' if change < 0 else 'above'} its earlier level."
    if status == "Decline":
        return text + f" It was also at least 10% below in {year - 1}, so it is in decline."
    if status == "Watch":
        return text + " If the next season is also low, it becomes a decline."
    return text + (" A fall counts as low from 10%." if change < 0 else "")

def why_missing(p):
    """Why the typed season is not in the chart against the farm (empty text = it is there, or nothing was typed)."""
    if not typed or SEASON in growth[p].index:
        return ""
    if len(paddocks) < MIN_PADDOCKS:
        return f"this farm has only {len(paddocks)} paddocks in the records, and the farm's mean needs at least {MIN_PADDOCKS}."
    if not entered:
        return f"you entered {len(in_mean)} paddocks and the farm's mean needs at least {MIN_PADDOCKS}. Enter {MIN_PADDOCKS - len(in_mean)} more in the left panel."
    if p not in typed:
        return "this paddock has no Grazed DM in the left panel."
    if sown[p] is None:
        return "the year sown is missing. Enter it in the left panel, under \"Variety, sown, drainage\"."
    return f"the sward is younger than {MIN_AGE} years. Paddocks are compared from age {MIN_AGE}."

def chart(p, small):
    """The chosen chart for one paddock."""
    rec, level = records[records["PADDOCK"] == p], results.loc[p, "Earlier level %"]
    height = 220 if small else 330
    if view == "Seasonal growth":                                      # recorded years only: the new season is typed in as a whole
        fig = plots.seasonal_growth(rec, list(range(df["YEAR"].min(), SEASON)), 280 if small else 400)
        st.plotly_chart(fig, width="stretch", key=f"season_{p}", config={"displayModeBar": False})
    elif view == "Growth in kg":
        d = rec[["YEAR", "Grazing_Total", "Silage_Total"]].set_axis(["Year", "Grazed DM", "Silage"], axis=1)
        if p in typed:
            d.loc[len(df)] = [SEASON, ss[f"in_grazed_{p}"], ss[f"in_silage_{p}"] or 0]
        st.altair_chart(plots.growth_in_kg(d.astype({"Year": int}), height), width="stretch")
    elif view == "Next year":
        now_last = low_next(growth[p], year)
        if now_last is None:
            st.info(f"No comparison with the farm in {year}.")
        elif small:
            st.metric("Low next year", f"{now_last[2]}%")
        else:
            st.write(f"**{len(higher)} of the {len(table)}** paddocks shown have a higher chance than average ({AVERAGE}%) of being in the farm's bottom 25% next year"
                     + (f": **{', '.join(map(str, higher))}**." if higher else ".") + f" For paddock {p} the chance is **{now_last[2]}%**.")
            st.plotly_chart(plots.low_next_tree(now_last[0], now_last[1], LOW_NEXT), width="stretch", config={"displayModeBar": False})
    elif growth[p].empty:
        st.info("No years to compare yet on this sowing.")
    else:
        st.altair_chart(plots.against_farm(growth[p], None if pd.isna(level) else level, results.loc[p, "Status"], height), width="stretch")

colour = {"No decline": "green", "Watch": "orange", "Decline": "red"}
label  = lambda p: f"Paddock {p}: :{colour.get(results.loc[p, 'Status'], 'gray')}[{results.loc[p, 'Status']}]"
if one == ALL:
    if view == "Against the farm" and typed and not entered:
        st.warning(f"{SEASON} is not in these charts yet: {why_missing(visible[0])}")
    boxes = st.columns(3)
    for i, p in enumerate(visible):
        with boxes[i % 3].container(border=True):
            st.markdown(f"**{label(p)}**")
            chart(p, small=True)
else:
    st.subheader(label(one))
    st.write(explain(one))
    if view == "Against the farm" and why_missing(one):
        st.warning(f"{SEASON} is not in this chart yet: {why_missing(one)}")
    chart(one, small=False)
st.caption({"Against the farm": "Dashed line: its earlier level. Shaded: 10% or more below it.",
            "Growth in kg": "A paddock with more than one sowing: only the last sowing is used in the comparison.",
            "Next year": "Decision tree from 5,505 paddock-years on 93 farms. A rough guide, not a forecast for this paddock.",
            "Seasonal growth": "Light teal: spring. Dark teal: mid-season. Brown: autumn. Bands: reseeding years. From notebook 02, section 3.5."}[view])

if "W_mid_wet_dry_class" not in records:                                # the invented demo farms have no weather class
    records = records.assign(W_mid_wet_dry_class=None)
st.subheader(f"Farm {farm} in dry, normal and wet summers")
summer = records[(records["age"] >= 1) & (records["N"] >= MIN_PADDOCKS)].groupby("YEAR").agg(dm=("FARM_MEAN", "first"), summer=("W_mid_wet_dry_class", "first")).dropna().reset_index()
if summer.empty:
    st.info(f"No year with at least {MIN_PADDOCKS} paddocks and a weather class.")
else:
    st.plotly_chart(plots.summers(summer), width="stretch", config={"displayModeBar": False})
    st.caption("From the farm's own records, not a prediction. Dot: one year. Other things also change between years, such as the paddocks measured.")

with st.expander("How it works"):
    st.markdown(f"""
- **% of farm's mean:** the paddock's total DM as a percentage of the farm's mean in the same year. A year needs at least {MIN_PADDOCKS} paddocks.
- **Earlier level:** the mean of the earlier years on the same sowing, from age 2.
- **Watch:** at least 10% below the earlier level in the last year. One low year is not a decline yet.
- **Decline:** at least 10% below the earlier level two years in a row. This is the rule in notebook 08, which also leaves out paddocks with a missing year just before the two low years. The app shows them.
- **Similar paddocks declined:** from 2,788 paddock-years on 79 farms, grouped by earlier level, recent changes, sward age, drainage and variety. The average is 8%. It is a rough guide, not a forecast for this paddock.
- **Low next year:** the chance of being in the farm's bottom 25% next year. A decision tree with two questions, this year's and last year's % of the farm's mean, from 5,505 paddock-years on 93 farms (from age 2). The average is {AVERAGE}%, and "higher chance" means above it. For farms with fewer than 8 paddocks the real numbers were a little higher (33 to 36%). It is a rough guide, not a forecast.
- **Dry, normal and wet summers:** the farm's mean total DM in its own recorded years, by mid-season weather (11 April to 6 August). It is not a prediction.
- Soil pH, P, K and weather are not asked for, because they had no clear link with decline.
- **Chatbot:** the data of the ticked paddocks and the matching article summaries go to Claude (Anthropic). It never gets the farm or paddock IDs.
- Nothing you type is saved. It is gone when the app is closed or the page is reloaded.
""")
