# =============================================================================
# ALL CHARTS OF THE APP
# "Notebook .. cell .." = code copied from that notebook (code cell number), with the app's filters added.
# The map and region charts draw the finished tables in data/, not single records.
# =============================================================================
import json

import altair as alt
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from matplotlib.colors import to_hex
from matplotlib.patches import Patch

from common import BOUNDARY_PATH, MIN_FARMS, SEASON_COLS

SEASON_COLOURS = {"Spring": "#A8AB6E", "Mid-season": "#7F9DB5", "Autumn": "#DE9A6E"}
COLOUR_FULL, COLOUR_OVER = "#C0705A", "#A58A9A"
MIST, OLIVE, TERRACOTTA  = "#B9CAD4", "#A8AB6E", "#C0705A"
STATUS_COLOURS = {"No decline": "#2d7a43", "Watch": "#c77700", "Decline": "#c8321f", "Too few years": "#7a857d", "No comparison": "#7a857d"}

# =============================================================================
# ONE PADDOCK
# =============================================================================
def against_farm(g, level, status, height=330):
    """New for the app: % of the farm's mean by year, with the decline rule of notebook 08."""
    d = g.rename("pct").rename_axis("Year").reset_index()
    n_low = {"Decline": 2, "Watch": 1}.get(status, 0)
    d["Colour"] = [STATUS_COLOURS["No decline"]] * (len(d) - n_low) + [STATUS_COLOURS[status]] * n_low
    low, high = min(75, d["pct"].min()) - 6, max(125, d["pct"].max()) + 6
    x = alt.X("Year:O", title=None, axis=alt.Axis(labelAngle=0, labelOverlap=True))
    y = alt.Y("pct:Q", title="% of farm's mean", scale=alt.Scale(domain=[low, high], zero=False, nice=False))
    base, layers = alt.Chart(d), []
    if level is not None:
        lim = pd.DataFrame({"lo": [low], "hi": [0.9 * level], "level": [level]})
        layers += [alt.Chart(lim).mark_rect(color=STATUS_COLOURS["Decline"], opacity=0.1).encode(y=alt.Y("lo:Q"), y2="hi:Q"),
                   alt.Chart(lim).mark_rule(strokeDash=[5, 5], color="gray", size=1.5).encode(y="level:Q")]
    layers += [base.mark_line(color=STATUS_COLOURS["No decline"], strokeWidth=3).encode(x=x, y=y),
               base.mark_circle(size=130, opacity=1).encode(x=x, y=y, color=alt.Color("Colour:N", scale=None),
                                                            tooltip=["Year:O", alt.Tooltip("pct:Q", format=".1f", title="% of farm's mean")]),
               base.mark_text(dy=-16, fontSize=13, fontWeight="bold", color="gray").encode(x=x, y=y, text=alt.Text("pct:Q", format=".0f"))]
    return alt.layer(*layers).properties(height=height)

def growth_in_kg(d, height=330):
    """New for the app: grazed DM and silage by year. d has the columns Year, Grazed DM, Silage."""
    d = d.melt("Year", var_name="Part", value_name="kg DM/ha")
    d["Order"] = (d["Part"] == "Silage").astype(int)
    return alt.Chart(d).mark_bar().encode(
        x=alt.X("Year:O", title=None, axis=alt.Axis(labelAngle=0, labelOverlap=True)), y=alt.Y("kg DM/ha:Q", title="Total DM, kg DM/ha"), order="Order:Q",
        color=alt.Color("Part:N", scale=alt.Scale(domain=["Grazed DM", "Silage"], range=["#2d7a43", "#e0a030"]), legend=alt.Legend(orient="top", title=None)),
        tooltip=["Year:O", "Part:N", alt.Tooltip("kg DM/ha:Q", format=",.0f")]).properties(height=height)

def seasonal_growth(rec, years, size=(12, 4)):
    """Notebook 02, cell 17: spring, mid-season and autumn growth of a paddock, with its reseeding years."""
    p = rec.set_index("YEAR").reindex(years)
    sowings = rec.dropna(subset=["YEAR_SOW"]).groupby("YEAR_SOW")["SOWING_TYPE"].first().reset_index()
    sowings = sowings[sowings["YEAR_SOW"].between(rec["YEAR"].min(), rec["YEAR"].max())]      # sowings inside the recorded years
    top = max(14000, 1.12 * rec[SEASON_COLS].max().max())
    fig, ax = plt.subplots(figsize=size)
    for _, s in sowings.iterrows():
        full = s["SOWING_TYPE"] == "Full reseed"
        colour = COLOUR_FULL if full else COLOUR_OVER
        ax.axvspan(s["YEAR_SOW"] - 0.5, s["YEAR_SOW"] + 0.5, color=colour, alpha=0.10)
        ax.axvline(s["YEAR_SOW"] - 0.5, color=colour, ls="--", lw=1)
        ax.text(s["YEAR_SOW"], 0.97 * top, "full" if full else "over", ha="center", va="top", color=colour, fontsize=8, fontweight="bold")
    for col, (name, colour) in zip(SEASON_COLS, SEASON_COLOURS.items()):
        ax.plot(years, p[col].values, color=colour, lw=2.2, marker="o", ms=4, label=name)
    ax.set_xticks(years if size[0] > 8 else years[::2])
    ax.set_ylim(0, top)
    ax.set_ylabel("Seasonal growth (kg DM/ha)")
    if size[0] > 8:
        extra = [Patch(color=COLOUR_FULL, alpha=0.25, label="Full reseed year"), Patch(color=COLOUR_OVER, alpha=0.25, label="Over-sowing year")]
        ax.legend(handles=ax.get_legend_handles_labels()[0] + extra, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1))
    plt.tight_layout()
    return fig

# =============================================================================
# MAP AND REGIONS (t = rows of region_by_year.csv or region_by_age.csv)
# =============================================================================
@st.cache_data
def load_counties():
    """Notebook 01, cell 69: outer ring of each polygon, per county. Every 4th point is kept, so the map loads fast."""
    boundaries = json.load(open(BOUNDARY_PATH, encoding="utf-8"))
    return {f["properties"]["county"]: [np.array(polygon[0][::4] + [polygon[0][-1]]) for polygon in f["geometry"]["coordinates"]]
            for f in boundaries["features"]}

def region_map(t, counties, chosen):
    """Notebook 01, cell 70 (left map), by region. counties = region of each county. The map zooms in on the chosen region."""
    t = t.set_index("REGION")
    low, high = 10000, 17000                                            # the same colours in every year
    fig, places, inside = go.Figure(), {}, []
    for county, rings in load_counties().items():
        place = counties.get(county)
        if place is None or chosen not in ("All regions", place):
            colour, hover = "whitesmoke", f"<b>{county}</b><br>no data in this selection"
        else:
            inside += rings
            places.setdefault(place, []).append(max(rings, key=len).mean(axis=0))
            colour, hover = "#D9D9D3", f"<b>{place}</b><br>fewer than {MIN_FARMS} farms"
            if pd.notna(t.loc[place, "farms"]):
                mean   = t.loc[place, "Total_DM_S"]
                colour = to_hex(plt.cm.YlGn((mean - low) / (high - low)))
                hover  = f"<b>{place}</b><br>Mean Total_DM_S: {mean:,.0f} kg DM/ha<br>Farms: {t.loc[place, 'farms']:.0f}"
        outline = np.vstack([np.vstack([ring, [np.nan, np.nan]]) for ring in rings])                # nan = gap between islands
        fig.add_trace(go.Scatter(x=outline[:, 0], y=outline[:, 1], mode="lines", line=dict(color="grey", width=0.7), fill="toself",
                                 fillcolor=colour, hoveron="fills", hoverinfo="text", text=hover, showlegend=False))
    for place, centres in places.items():
        x, y  = np.mean(centres, axis=0)
        label = place if pd.isna(t.loc[place, "farms"]) else f"{place}<br>{t.loc[place, 'Total_DM_S']:,.0f}<br>({t.loc[place, 'farms']:.0f} farms)"
        fig.add_annotation(x=x, y=y, text=label, showarrow=False, font=dict(size=11, color="black"))
    # colour bar
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", showlegend=False, marker=dict(
        color=[low], cmin=low, cmax=high, colorscale="YlGn", showscale=True,
        colorbar=dict(title="Mean Total_DM_S (kg DM/ha)", orientation="h", y=-0.1, thickness=14, len=0.8, tickformat=","))))
    (x0, y0), (x1, y1) = np.vstack(inside).min(axis=0) - 0.15, np.vstack(inside).max(axis=0) + 0.15
    fig.update_xaxes(visible=False, range=[x0, x1])
    fig.update_yaxes(visible=False, range=[y0, y1], scaleanchor="x", scaleratio=1 / np.cos(np.radians(53.5)))
    fig.update_layout(height=720, margin=dict(l=0, r=0, t=10, b=0), dragmode=False, hoverlabel=dict(bgcolor="white", font_size=14, font_color="black"))
    return fig

def region_by_year(t, chosen):
    """Notebook 07, cells 6 and 9: mean growth per region and year. The other regions are paler when one is chosen."""
    fig, ax = plt.subplots(figsize=(16, 6))
    for region, part in t.groupby("REGION"):
        style = dict(color="black", lw=3) if region == "All regions" else dict(lw=1.5)
        pale  = chosen != "All regions" and region not in (chosen, "All regions")
        ax.plot(part["YEAR"].astype(int), part["Total_DM_S"] / 1000, marker="o", label=region, alpha=0.2 if pale else 1, **style)
    ax.set_xlabel("Year")
    ax.set_ylabel("Mean growth (t DM/ha, rounded)")
    ax.set_xticks(sorted(t["YEAR"].astype(int).unique()))
    ax.grid(alpha=0.3)
    ax.legend(ncol=2, fontsize=9)
    plt.tight_layout()
    return fig

def seasonal_growth_by_year(t):
    """Notebook 01, cell 54: mean and median of each season per year."""
    fig = go.Figure()
    for c, colour in zip(SEASON_COLS, SEASON_COLOURS.values()):
        fig.add_trace(go.Scatter(x=t["YEAR"], y=t[c], mode="lines+markers", name=f"{c} mean", line=dict(color=colour)))
        fig.add_trace(go.Scatter(x=t["YEAR"], y=t[f"{c}_median"], mode="lines", name=f"{c} median", line=dict(color=colour, dash="dash")))
    fig.update_layout(yaxis_title="kg DM/ha", height=720, margin=dict(l=0, r=0, t=10, b=0), hovermode="x unified", yaxis_hoverformat=",.0f",
                      xaxis=dict(dtick=1, tickangle=-45), legend=dict(orientation="h", y=-0.1))
    return fig

def sward_age(t):
    """Notebook 03, cell 28, panels 1 and 2."""
    fig, axes = plt.subplots(2, 1, figsize=(16, 12))
    rel    = t.dropna(subset=["mean_rel"])
    labels = lambda d: [str(a) if a < 15 else "15+" for a in d["AGE_C"]]
    ax = axes[0]
    ax.bar(t["AGE_C"], t["mean"], yerr=t["ci"], capsize=3, color=MIST, edgecolor="black")
    for x, m_, ci, n in zip(t["AGE_C"], t["mean"], t["ci"], t["n"]):
        ax.text(x, m_ + ci + 150, f"n={n:.0f}", rotation=90, ha="center", va="bottom", fontsize=9)
    ax.set_xticks(t["AGE_C"], labels(t))
    ax.set_ylim(0, t["mean"].max() * 1.25)
    ax.set_ylabel("Total_DM_S (kg DM/ha, mean +/- 95% CI)")
    ax.set_title("Mean Total_DM_S by Sward Age", fontsize=15)
    ax = axes[1]
    ax.bar(rel["AGE_C"], rel["mean_rel"], yerr=rel["ci_rel"], capsize=3, edgecolor="black",
           color=[TERRACOTTA if v < 0 else OLIVE for v in rel["mean_rel"]])
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(rel["AGE_C"], labels(rel))
    ax.set_ylabel("Paddock minus farm-year mean (kg DM/ha)")
    ax.set_title("Compared with Other Paddocks on the Same Farm, Same Year", fontsize=15)
    for ax in axes:
        ax.set_xlabel("Sward age (years since sowing)")
    plt.tight_layout(h_pad=3)
    return fig

# =============================================================================
# ARTICLES GRAPH
# =============================================================================
def articles_used(links, height):
    """New for the app: the part of the graph behind an answer. links = table with detail, topic, article (short name)."""
    fig, place = go.Figure(), {}
    for x, col in enumerate(["detail", "topic", "article"]):
        names = list(dict.fromkeys(links[col]))
        place.update({(col, name): (x, 1 - (i + 0.5) / len(names)) for i, name in enumerate(names)})
    lines = {((a, r[a]), (b, r[b])) for r in links.to_dict("records") for a, b in [("detail", "topic"), ("topic", "article")]}
    for a, b in sorted(lines):
        fig.add_trace(go.Scatter(x=[place[a][0], place[b][0]], y=[place[a][1], place[b][1]], mode="lines", line=dict(color="#c9d3c4", width=1.5), hoverinfo="skip"))
    for col, colour, side in [("detail", "#c77700", "middle left"), ("topic", "#2d7a43", "top center"), ("article", "#7F9DB5", "middle right")]:
        points = [(name, xy) for (c, name), xy in place.items() if c == col]
        fig.add_trace(go.Scatter(x=[xy[0] for _, xy in points], y=[xy[1] for _, xy in points], text=[name for name, _ in points], textposition=side,
                                 mode="markers+text", marker=dict(size=13, color=colour), hoverinfo="text"))
    fig.update_layout(showlegend=False, height=height, margin=dict(l=0, r=0, t=10, b=0), dragmode=False, plot_bgcolor="rgba(0,0,0,0)")
    fig.update_xaxes(visible=False, range=[-0.7, 2.7])
    fig.update_yaxes(visible=False, range=[-0.03, 1.05])
    return fig
