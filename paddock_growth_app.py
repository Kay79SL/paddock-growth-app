# =============================================================================
# PADDOCK GROWTH CHECK, ONLINE COPY
# Start on the PC: double-click start_app.bat, or in a terminal in this folder:
#                  python -m streamlit run paddock_growth_app.py
# common.py = settings and data, graph.py = articles graph, plots.py = all charts, pages = chatbot and map.
# The farms come from the private repo, or are invented when it is not connected. The app only reads the data. What the farmer types is saved only as a download.
# =============================================================================
import math

import numpy as np
import pandas as pd
import streamlit as st

import plots
from common import MIN_PADDOCKS, SEASON_COLS, keep_values, load_data, load_study

FIRST_FARM = "F040"
DRAINAGE   = ["Well drained", "Moderately drained", "Poorly drained", "Unknown"]
ALL        = "All paddocks"
MIN_AGE    = 2          # swards are compared from age 2 (notebook 08)
LOW        = 0.90       # low = 10% or more below the earlier level (notebook 08)

st.set_page_config(page_title="Paddock growth check", layout="wide", initial_sidebar_state=370)
st.markdown("<style>.stMainBlockContainer{padding-top:2.5rem} [data-testid^=stNumberInputStep], [data-testid=stNumberInputClearButton]{display:none} @media(min-width:768px){section[data-testid=stSidebar][data-collapsed=false]{min-width:370px}}</style>", unsafe_allow_html=True)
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
LOW_NEXT = {"up to 85": (56, 40, 55), "85 to 100": (39, 28, 36), "above 100": (29, 16, 18)}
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
DM     = {"Total DM": "total", "Grazed DM": "grazed", "Silage": "silage", "Spring DM": "spring", "Mid-season DM": "mid", "Autumn DM": "autumn"}
SOIL   = {"Soil pH": "ph", "P index": "pindex", "K index": "kindex"}
LIMITS = {name: (0, 30000) for name in DM} | {"Soil pH": (3.0, 10.0), "P index": (1, 4), "K index": (1, 4), "Year sown": (1950, SEASON)}
FIELDS = DM | SOIL | {"Variety": "variety", "Year sown": "sown", "Drainage": "drainage"}      # column in the saved file: name of the field
varieties = sorted(df["VARIETY"].unique())
value  = lambda field, p: ss[f"in_{field}_{p}"]
number = lambda x, digits=0: None if pd.isna(x) else round(float(x), digits) if digits else int(x)

def reset(p):
    """Empty DM. Soil test, variety, year sown and drainage from the records."""
    rec = now.loc[p]
    for field in DM.values():
        ss[f"in_{field}_{p}"] = None
    ss[f"in_ph_{p}"], ss[f"in_pindex_{p}"], ss[f"in_kindex_{p}"] = number(rec["SOILPH"], 1), number(rec["P_INDEX"]), number(rec["K_INDEX"])
    ss[f"in_variety_{p}"], ss[f"in_sown_{p}"], ss[f"in_drainage_{p}"] = rec["VARIETY"], number(rec["YEAR_SOW"]), rec["DRAINAGE"]

def clear():
    for p in paddocks:
        reset(p)

def example():
    """Last year's DM times a random number, to try the app."""
    for p in paddocks:
        f = np.random.default_rng(p).uniform(0.78, 1.12)
        for field, col in zip(["grazed", "silage", "spring", "mid", "autumn"], ["Grazing_Total", "Silage_Total"] + SEASON_COLS):
            ss[f"in_{field}_{p}"] = int(round(now.loc[p, col] * f, -2))
        ss[f"in_total_{p}"] = None

def total_dm(p):
    """Total DM if it was typed in, otherwise grazed DM + silage, otherwise the three seasons together."""
    if value("total", p) is not None:
        return value("total", p)
    if value("grazed", p) is not None:
        return value("grazed", p) + (value("silage", p) or 0)
    seasons = [value(x, p) for x in ("spring", "mid", "autumn")]
    return None if None in seasons else sum(seasons)

def saved_file():
    """All fields of this farm, one line per paddock."""
    lines = [{"Farm": farm, "Season": SEASON, "Paddock": p} | {name: value(field, p) for name, field in FIELDS.items()} for p in paddocks]
    return pd.DataFrame(lines).to_csv(index=False).encode("utf-8-sig")

def load():
    """Puts a saved file back into the fields. Nothing changes when something in the file is not right."""
    if ss["load_file"] is None:
        return
    try:
        t = pd.read_csv(ss["load_file"])
        assert {"Farm", "Season", "Paddock", *FIELDS} <= set(t.columns) and len(t), "This is not a file saved by this app."
        assert (t["Season"] == SEASON).all(), f"This file is for another season. The app now takes {SEASON}."
        name  = t["Farm"].iloc[0]
        known = set(df.loc[(df["Farm_number"] == name) & (df["YEAR"] == df.loc[df["Farm_number"] == name, "YEAR"].max()), "PADDOCK"])
        assert (t["Farm"] == name).all() and set(t["Paddock"]) <= known, "The farm or a paddock in this file is not in the records."
        for col, (low, high) in LIMITS.items():
            t[col] = pd.to_numeric(t[col])
            assert t[col].dropna().between(low, high).all(), f"{col} must be between {low} and {high}."
        assert t["Variety"].isin(varieties).all() and t["Drainage"].isin(DRAINAGE).all(), "A variety or drainage class in this file is not in the app's list."
    except AssertionError as problem:
        ss["load_note"] = str(problem)
        return
    except (ValueError, TypeError):                                     # not a csv file, or text where a number should be
        ss["load_note"] = "This file can't be read. Choose a file saved by this app."
        return
    ss["in_region"], ss["in_farm"], ss["load_note"] = "All regions", name, f"Loaded farm {name}."
    for _, line in t.iterrows():
        for col, field in FIELDS.items():
            ss[f"in_{field}_{int(line['Paddock'])}"] = number(line[col], 1 if field == "ph" else 0) if col in LIMITS else line[col]

def show_entered():
    """The chart moves to the paddock that is being entered, unless all paddocks are shown."""
    if ss.get(f"one_{farm}") != ALL:
        ss[f"one_{farm}"] = ss[f"in_entry_{farm}"]

for p in paddocks:
    if f"in_total_{p}" not in ss:
        reset(p)

side.header(f"Enter the {SEASON} season")
side.caption(f"Choose a paddock, fill it in, then choose the next one. The comparison needs at least {MIN_PADDOCKS} paddocks.")
a, b = side.columns(2)
a.button("Fill in example", on_click=example, width="stretch", help="Made-up numbers for all paddocks, to try the app")
b.button("Clear all", on_click=clear, width="stretch", help="Empties all paddocks of this farm")

if visible:
    if ss.get(f"in_entry_{farm}") not in visible:
        ss[f"in_entry_{farm}"] = visible[0]
    p   = side.selectbox("Paddock to enter", visible, key=f"in_entry_{farm}", on_change=show_entered)
    box = side.container(border=True)
    kg  = lambda place, name, label: place.number_input(label, 0, 30000, None, 100, placeholder="kg", key=f"in_{DM[name]}_{p}", on_change=show_entered)
    box.markdown("**DM of the whole season, kg DM/ha**")
    kg(box, "Total DM", "Total DM (or leave empty and fill in the parts)")
    a, b = box.columns(2)
    kg(a, "Grazed DM", "Grazed DM")
    kg(b, "Silage", "Silage")
    a, b, c = box.columns(3)
    kg(a, "Spring DM", "Spring")
    kg(b, "Mid-season DM", "Mid-season")
    kg(c, "Autumn DM", "Autumn")
    parts = (value("grazed", p) or 0) + (value("silage", p) or 0)
    if value("total", p) is not None and value("grazed", p) is not None and abs(value("total", p) - parts) > 100:
        box.warning(f"Grazed DM and silage add up to {parts:,} kg, not {value('total', p):,}. The app uses the total.")
    elif total_dm(p) is not None:
        box.caption(f"Total DM used: **{total_dm(p):,} kg**")
    elif value("silage", p) is not None:
        box.caption("Enter grazed DM too (0 if the paddock was not grazed).")
    box.markdown("**Soil test**")
    a, b, c = box.columns(3)
    a.number_input("pH", 3.0, 10.0, None, 0.1, "%.1f", placeholder="pH", key=f"in_ph_{p}")
    b.number_input("P index", 1, 4, None, 1, placeholder="1-4", key=f"in_pindex_{p}")
    c.number_input("K index", 1, 4, None, 1, placeholder="1-4", key=f"in_kindex_{p}")
    box.markdown("**Paddock**")
    box.selectbox("Variety", varieties, key=f"in_variety_{p}")
    a, b = box.columns([2, 3])
    a.number_input("Year sown", 1950, SEASON, None, 1, placeholder="year", key=f"in_sown_{p}")
    b.selectbox("Drainage", DRAINAGE, key=f"in_drainage_{p}")

side.caption(f"Paddocks with DM entered: **{sum(total_dm(p) is not None for p in paddocks)} of {len(paddocks)}**")
a, b = side.columns(2)
a.download_button("Save", saved_file(), f"paddocks_{farm}_{SEASON}.csv", "text/csv", on_click="ignore", width="stretch", icon=":material/download:",
                  help="Downloads what you entered for this farm to your own computer")
with b.popover("Load", width="stretch", icon=":material/upload:"):
    st.file_uploader("Choose a file you saved before", "csv", key="load_file", on_change=load)
if ss.get("load_note"):
    side.info(ss.pop("load_note"))

# =============================================================================
# RESULTS
# =============================================================================
sown  = {p: value("sown", p) for p in paddocks}
typed = {p: total_dm(p) for p in paddocks if total_dm(p) is not None}
in_mean = [dm for p, dm in typed.items() if (sown[p] or 0) < SEASON]   # paddocks sown this season are not in the farm's mean
entered = len(in_mean) >= MIN_PADDOCKS
year    = SEASON if entered else last
mean    = np.mean(in_mean) if entered else now["FARM_MEAN"].max()

growth, own, rows = {}, {}, []                                         # own = the paddock's earlier years in kg
for p in paddocks:
    rec = records[records["PADDOCK"] == p]
    if pd.notna(now.loc[p, "YEAR_SOW"]):
        rec = rec[rec["YEAR_SOW"] == now.loc[p, "YEAR_SOW"]]           # the last sowing only
    rec = rec[rec["YEAR"] - (sown[p] or SEASON) >= MIN_AGE].set_index("YEAR")
    g, own[p] = rec["PCT"].dropna(), rec["Total_DM_S"].dropna()
    if entered and p in typed and SEASON - (sown[p] or SEASON) >= MIN_AGE:
        g.loc[SEASON] = 100 * typed[p] / mean
    status, level = check(g, year)
    growth[p] = g
    rows.append({"Paddock": p, "Variety": ss[f"in_variety_{p}"], "Status": status,
                 f"Low next year ({year + 1})": f"{low_next(g, year)[2]}%" if low_next(g, year) else "-",
                 f"Total DM {year}": typed.get(p) if entered else now.loc[p, "Total_DM_S"],
                 "% of farm's mean": g.get(year), "Earlier level %": level,
                 "Similar paddocks declined": "-" if status in ("Decline", "No comparison") else similar(g, sown[p], ss[f"in_variety_{p}"], ss[f"in_drainage_{p}"])})
results = pd.DataFrame(rows).set_index("Paddock").astype({f"Total DM {year}": float, "% of farm's mean": float, "Earlier level %": float})
if typed and not entered:                                              # the typed DM is in the table from the first paddock
    results.insert(4, f"Total DM {SEASON}", results.index.map(typed).astype(float))

st.title("Paddock growth check")
if DEMO:
    st.info("The farms on this page are invented, to show how the check works. No real farm is shown.")
if entered:
    st.markdown(f"Farm **{farm}**, season **{SEASON}**, with the numbers you entered.")
elif in_mean:
    st.info(f"{SEASON} DM is entered for {len(in_mean)} of this farm's {len(paddocks)} paddocks. The status needs at least {MIN_PADDOCKS} paddocks "
            f"sown before {SEASON}. Until then it is from {last}.")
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
m[4].metric(f"May be low in {year + 1}", **share(len(higher)), help=f"Paddocks with a higher chance than average ({AVERAGE}%) of being in the farm's bottom 25% in {year + 1}")

# table with tick boxes
st.caption("Tick the paddocks you want to ask the chatbot about.")
tick_all = st.checkbox("Select all paddocks", key=f"in_all_{farm}")
show = table.reset_index().astype({"Paddock": str})
show.insert(0, "Select", tick_all)
style = show.style.map(lambda s: f"color: {plots.STATUS_COLOURS[s]}; font-weight: 600", subset=["Status"]).format(
    {f"Total DM {y}": "{:,.0f}" for y in (last, SEASON) if f"Total DM {y}" in show} | {"% of farm's mean": "{:.0f}", "Earlier level %": "{:.0f}"}, na_rep="-")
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
                 f"Drainage: {ss[f'in_drainage_{p}']}.\nSoil pH {value('ph', p)}, P index {value('pindex', p)}, K index {value('kindex', p)}. "
                 f"Sown in {sown[p] or 'not known'}: {n['SOWING_TYPE']}, {n['SOWING_RATE']:.1f} kg/ha.\n").replace("nan", "not known").replace("None", "not known")
        h = records[records["PADDOCK"] == p]
        history = pd.DataFrame({"Year": h["YEAR"], "Total DM": h["Total_DM_S"], "Grazed DM": h["Grazing_Total"], "Silage": h["Silage_Total"],
                                "% of farm's mean": h["YEAR"].map(g), "Spring water balance (mm)": h["W_spring_water_balance_mm"], "Year sown": h["YEAR_SOW"]})
        if p in typed:
            history.loc[len(df)] = [SEASON, typed[p], value("grazed", p), value("silage", p), g.get(SEASON), None, sown[p]]
            text += "".join(f"{name} in {SEASON}: {value(field, p)} kg DM/ha.\n" for name, field in DM.items() if field in ("spring", "mid", "autumn") and value(field, p) is not None)
        text += history.astype(float).round().astype("Int64").to_csv(index=False, sep="|", na_rep="not known", lineterminator="\n")
    details = [{"variety": results.loc[p, "Variety"], "status": results.loc[p, "Status"], "age": year - sown[p] if sown[p] else None,
                "drainage": ss[f"in_drainage_{p}"], "ph": value("ph", p) or np.nan, "p": value("pindex", p) or np.nan, "k": value("kindex", p) or np.nan} for p in ticked]
    return {"farm": farm, "codes": codes, "text": text, "details": details}

if st.button(f"Ask the chatbot about {len(ticked)} paddock{'' if len(ticked) == 1 else 's'}" if ticked else "Ask the chatbot", type="primary", disabled=not ticked):
    ss["chat_data"] = copy_data()
    st.switch_page("pages/1_Ask_the_chatbot.py")

# =============================================================================
# CHARTS
# =============================================================================
a, b = st.columns([1, 2], vertical_alignment="bottom")
need = [i for i, s in enumerate(table["Status"], 1) if s in ("Decline", "Watch")]
if ss.get(f"one_{farm}") not in [ALL] + visible:
    ss[f"one_{farm}"] = visible[need[0] - 1] if need else visible[0]
one  = a.selectbox("Show paddock", [ALL] + visible, key=f"one_{farm}")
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

def against(dm, mean):
    """The difference between a DM and a mean, in words."""
    return f"{abs(100 * (dm / mean - 1)):.1f}% {'below' if dm < mean else 'above'}"

def typed_season(p):
    """The typed DM of a paddock against its own earlier years. It needs no other paddocks."""
    if p not in typed:
        return ""
    text = f"**{SEASON}, this paddock only:** {typed[p]:,.0f} kg DM/ha"
    if len(own[p]) < 2:
        return text + ". It has fewer than two earlier years to compare with."
    return (text + f", {against(typed[p], own[p].mean())} its own mean of {own[p].mean():,.0f} kg ({len(own[p])} earlier years). "
            "In kg, a dry or wet year also changes this, so it gives no status.")

def same_variety(p):
    """The paddock against the other paddocks of the same variety on this farm, in the same year."""
    name, others = ss[f"in_variety_{p}"], []
    if name == "Unknown":
        return "**Same variety:** the variety of this paddock is not known."
    for y, dm in ((SEASON, typed), (last, now["Total_DM_S"].dropna().to_dict())):       # the typed season first, then the last year
        others = [dm[q] for q in dm if q != p and ss[f"in_variety_{q}"] == name and (sown[q] or y) < y]
        if others and p in dm and (sown[p] or y) < y:
            return (f"**Same variety ({name}), {y}:** {dm[p]:,.0f} kg, {against(dm[p], np.mean(others))} the mean of its other "
                    f"paddocks on this farm ({np.mean(others):,.0f} kg, {len(others)} paddock{'' if len(others) == 1 else 's'}).")
    return f"**Same variety ({name}):** no other paddock on this farm to compare with."

def why_missing(p):
    """Why the typed season is not in the chart against the farm (empty text = it is there, or nothing was typed)."""
    if not typed or SEASON in growth[p].index:
        return ""
    if len(paddocks) < MIN_PADDOCKS:
        return f"this farm has only {len(paddocks)} paddocks in the records, and the farm's mean needs at least {MIN_PADDOCKS}."
    if not entered:
        return (f"{SEASON} DM is entered for {len(in_mean)} of this farm's {len(paddocks)} paddocks, and at least {MIN_PADDOCKS} are needed "
                f"to work out the farm's mean. Enter {MIN_PADDOCKS - len(in_mean)} more in the left panel.")
    if p not in typed:
        return "this paddock has no DM in the left panel."
    if sown[p] is None:
        return "the year sown is missing. Enter it in the left panel."
    return f"the sward is younger than {MIN_AGE} years. Paddocks are compared from age {MIN_AGE}."

def chart(p, small):
    """The chosen chart for one paddock."""
    rec, level = records[records["PADDOCK"] == p], results.loc[p, "Earlier level %"]
    height = 220 if small else 330
    if view == "Seasonal growth":
        seasons = [value(x, p) for x in ("spring", "mid", "autumn")]
        if any(x is not None for x in seasons):                        # the new season, when its spring, mid-season or autumn DM was typed in
            new = pd.DataFrame([[SEASON, sown[p]] + seasons], columns=["YEAR", "YEAR_SOW"] + SEASON_COLS).astype(float)
            rec = pd.concat([rec, new], ignore_index=True)
        fig = plots.seasonal_growth(rec, list(range(df["YEAR"].min(), int(rec["YEAR"].max()) + 1 if rec["YEAR"].max() == SEASON else SEASON)), 280 if small else 400)
        st.plotly_chart(fig, width="stretch", key=f"season_{p}", config={"displayModeBar": False})
        if p in typed and seasons == [None] * 3 and not small:
            st.info(f"{SEASON} is not in this chart: it needs the spring, mid-season or autumn DM of paddock {p}.")
    elif view == "Growth in kg":
        d = rec[["YEAR", "Grazing_Total", "Silage_Total"]].set_axis(["Year", "Grazed DM", "Silage"], axis=1)
        if p in typed:
            d.loc[len(df)] = [SEASON, value("grazed", p), value("silage", p)]
            if value("grazed", p) is None:                             # only the total is known
                d["Not split"] = (d["Year"] == SEASON) * typed[p]
                d.loc[len(df), ["Grazed DM", "Silage"]] = 0
        st.altair_chart(plots.growth_in_kg(d.astype({"Year": int}), height), width="stretch")
    elif view == "Next year":
        now_last = low_next(growth[p], year)
        if now_last is None:
            st.info(f"No comparison with the farm in {year}.")
        elif small:
            st.metric(f"Low next year ({year + 1})", f"{now_last[2]}%")
        else:
            st.write(f"**{len(higher)} of the {len(table)}** paddocks shown have a higher chance than average ({AVERAGE}%) of being in the farm's bottom 25% in {year + 1}"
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
    for text in (typed_season(one), same_variety(one)):
        st.markdown(text)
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
- **This paddock only:** the DM you typed against the paddock's own earlier years in kg, from age 2. It shows from the first paddock you enter.
- **Same variety:** the other paddocks of the same variety on this farm in the same year, without the sowing year. Most farms have too few of them for a decline status.
- **Similar paddocks declined:** from 2,788 paddock-years on 79 farms, grouped by earlier level, recent changes, sward age, drainage and variety. The average is 8%. It is a rough guide, not a forecast for this paddock.
- **Low next year:** the chance of being in the farm's bottom 25% next year. A decision tree with two questions, this year's and last year's % of the farm's mean, from 5,505 paddock-years on 93 farms (from age 2). The average is {AVERAGE}%, and "higher chance" means above it. For farms with fewer than 8 paddocks the real numbers were a little higher (33 to 36%). It is a rough guide, not a forecast.
- **Dry, normal and wet summers:** the farm's mean total DM in its own recorded years, by mid-season weather (11 April to 6 August). It is not a prediction.
- **What changes the result:** total DM, year sown, variety and drainage. Soil pH, P and K index had no clear link with decline, so they go to the chatbot only. Spring, mid-season and autumn DM are for the seasonal chart, and are added up when no other DM is entered.
- **Chatbot:** the data of the ticked paddocks and the matching article summaries go to Claude (Anthropic). It never gets the farm or paddock IDs.
- **Save and load:** the app keeps nothing you type. It is gone when the app is closed or the page is reloaded. "Save" downloads a file to your own computer, and "Load" opens it next time.
""")
