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
from plotly.subplots import make_subplots

from common import BOUNDARY_PATH, MIN_FARMS, SEASON_COLS

NUMBER         = "%{y:,.0f}<extra></extra>"      # hover: the line of the legend and the number, no name
BROWN, SAND, LIGHT_TEAL, TEAL = "#BF812D", "#DFC27D", "#5AB2A8", "#01665E"      # earth colours, the same in all charts
EARTH          = [[p, to_hex(plt.cm.BrBG(0.1 + 0.8 * p))] for p in np.linspace(0, 1, 11)]      # brown = low, white = middle, teal = high
SEASON_COLOURS = {"Spring": LIGHT_TEAL, "Mid-season": TEAL, "Autumn": BROWN}
COLOUR_FULL, COLOUR_OVER = "#8C510A", "#A6813F"
STATUS_COLOURS = {"No decline": TEAL, "Watch": "#c77700", "Decline": "#c8321f", "Too few years": "#7a857d", "No comparison": "#7a857d"}

# =============================================================================
# NEXT YEAR AND SUMMERS
# =============================================================================
def low_next_tree(this, last, rates):
    """New for the app: the decision tree of "Low next year". The path of this paddock is green."""
    split  = list(rates)                                                # up to 85, 85 to 100, above 100
    mine   = 0 if this <= 85 else 1 if this <= 100 else 2
    branch = None if last is None else 0 if last <= 100 else 1
    fig, green, grey = go.Figure(), STATUS_COLOURS["No decline"], "#c9d3c4"
    def line(x0, y0, x1, y1, on):
        fig.add_trace(go.Scatter(x=[x0, x1], y=[y0, y1], mode="lines", line=dict(color=green if on else grey, width=4 if on else 1.5), hoverinfo="skip"))
    def box(x, y, text, on):
        fig.add_annotation(x=x, y=y, text=text, showarrow=False, bgcolor="white", bordercolor=green if on else grey, borderwidth=2 if on else 1, borderpad=6,
                           font=dict(size=13, color="black" if on else "gray"))
    leaves = []
    for i, name in enumerate(split):
        y = 4 - 2 * i
        line(0, 2, 1, y, i == mine)
        for j, side in enumerate(["up to 100%", "above 100%"]):
            on = i == mine and j == branch
            line(1, y, 2, y + 0.5 - j, on)
            leaves.append((2, y + 0.5 - j, f"last year {side}:  <b>{rates[name][j]}%</b>", on))
    box(0, 2, f"<b>This year: {this:.0f}%</b><br>of the farm's mean", True)
    for i, name in enumerate(split):
        extra = f"<br><b>{rates[name][2]}%</b> (last year not known)" if i == mine and branch is None else ""
        box(1, 4 - 2 * i, f"this year {name}%{extra}", i == mine)
    for leaf in leaves:
        box(*leaf)
    fig.update_layout(height=400, margin=dict(l=0, r=0, t=10, b=0), showlegend=False, plot_bgcolor="white",
                      xaxis=dict(visible=False, range=[-0.35, 2.45], fixedrange=True), yaxis=dict(visible=False, range=[-1, 5], fixedrange=True))
    return fig

def summers(t):
    """New for the app: farm's mean total DM in dry, normal and wet mid-seasons. Bar = mean of the years, dot = one year."""
    colours = {"dry": BROWN, "normal": SAND, "wet": LIGHT_TEAL}
    fig = go.Figure()
    for name, colour in colours.items():
        part = t[t["summer"] == name]
        if len(part):
            fig.add_trace(go.Bar(x=[name], y=[part["dm"].mean()], marker_color=colour, opacity=0.55, width=0.6, hovertemplate=NUMBER,
                                 text=f"{part['dm'].mean():,.0f} kg<br>{len(part)} year{'s' if len(part) > 1 else ''}", textposition="inside", insidetextanchor="start", textfont=dict(color="black", size=13)))
            fig.add_trace(go.Scatter(x=[name] * len(part), y=part["dm"], mode="markers+text", marker=dict(color=colour, size=11, line=dict(color="black", width=1)),
                                     text=part["YEAR"].astype(str), textposition="middle right", customdata=part[["YEAR"]],
                                     hovertemplate="%{customdata[0]}: %{y:,.0f}<extra></extra>"))
    fig.update_layout(height=380, margin=dict(l=0, r=0, t=10, b=0), showlegend=False, yaxis_title="Farm's mean total DM (kg DM/ha)",
                      xaxis=dict(title="Mid-season weather (11 April to 6 August)", categoryorder="array", categoryarray=list(colours)))
    return fig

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
    """New for the app: grazed DM and silage by year. d has the columns Year, Grazed DM, Silage (and Not split, when only the total is known)."""
    parts = list(d.columns[1:])
    d = d.melt("Year", var_name="Part", value_name="kg DM/ha")
    d["Order"] = (d["Part"] == "Silage").astype(int)
    return alt.Chart(d).mark_bar().encode(
        x=alt.X("Year:O", title=None, axis=alt.Axis(labelAngle=0, labelOverlap=True)), y=alt.Y("kg DM/ha:Q", title="Total DM, kg DM/ha"), order="Order:Q",
        color=alt.Color("Part:N", scale=alt.Scale(domain=parts, range=[TEAL, SAND, LIGHT_TEAL][:len(parts)]), legend=alt.Legend(orient="top", title=None)),
        tooltip=["Year:O", "Part:N", alt.Tooltip("kg DM/ha:Q", format=",.0f")]).properties(height=height)

def seasonal_growth(rec, years, height=400):
    """Notebook 02, cell 17: spring, mid-season and autumn growth of a paddock, with its reseeding years."""
    p = rec.set_index("YEAR").reindex(years)
    sowings = rec.dropna(subset=["YEAR_SOW"]).groupby("YEAR_SOW")["SOWING_TYPE"].first().reset_index()
    sowings = sowings[sowings["YEAR_SOW"].between(rec["YEAR"].min(), rec["YEAR"].max())]      # sowings inside the recorded years
    top = max(14000, 1.12 * rec[SEASON_COLS].max().max())
    fig = go.Figure()
    for _, s in sowings.iterrows():
        full = s["SOWING_TYPE"] == "Full reseed"
        colour = COLOUR_FULL if full else COLOUR_OVER
        fig.add_vrect(x0=s["YEAR_SOW"] - 0.5, x1=s["YEAR_SOW"] + 0.5, fillcolor=colour, opacity=0.12, line_width=0)
        fig.add_vline(x=s["YEAR_SOW"] - 0.5, line=dict(color=colour, dash="dash", width=1))
        fig.add_annotation(x=s["YEAR_SOW"], y=0.97 * top, text="<b>full</b>" if full else "<b>over</b>", showarrow=False, font=dict(color=colour, size=11))
    for col, (name, colour) in zip(SEASON_COLS, SEASON_COLOURS.items()):
        fig.add_trace(go.Scatter(x=years, y=p[col], mode="lines+markers", name=name, line=dict(color=colour, width=2.5), hovertemplate=NUMBER))
    fig.update_layout(height=height, margin=dict(l=0, r=0, t=30, b=0), hovermode="x unified", legend=dict(orientation="h", y=1.02, yanchor="bottom"),
                      yaxis=dict(title="Seasonal growth (kg DM/ha)", range=[0, top]), xaxis=dict(dtick=1 if height > 300 else 2, range=[years[0] - 0.6, years[-1] + 0.6]))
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

LABEL_COUNTY = {"North-west": "Donegal", "West": "Galway", "Midlands": "Laois", "East and North-east": "Meath",
                "Mid-west": "Limerick", "South-east": "Wexford", "South-west": "Cork"}      # county that carries the name of the region

def region_map(t, counties, chosen):
    """New for the app: each region's mean against the mean of all regions. Green-blue = above, brown = below."""
    t     = t.set_index("REGION")
    all_mean, limit = t.loc["All regions", "Total_DM_S"], 2000          # the same colours in every year
    fig, centres, inside = go.Figure(), {}, []
    for county, rings in load_counties().items():
        place = counties.get(county)
        if place is None or chosen not in ("All regions", place):
            colour, hover = "whitesmoke", f"<b>{county}</b><br>no data in this selection"
        else:
            inside += rings
            if county == LABEL_COUNTY[place]:
                centres[place] = max(rings, key=len).mean(axis=0)
            colour, hover = "#D9D9D3", f"<b>{place}</b><br>fewer than {MIN_FARMS} farms"
            if pd.notna(t.loc[place, "farms"]):
                mean   = t.loc[place, "Total_DM_S"]
                colour = to_hex(plt.cm.BrBG(0.5 + 0.4 * np.clip((mean - all_mean) / limit, -1, 1)))
                hover  = f"<b>{place}</b><br>{mean:,.0f} kg DM/ha<br>{mean - all_mean:+,.0f} against all regions<br>Farms: {t.loc[place, 'farms']:.0f}"
        outline = np.vstack([np.vstack([ring, [np.nan, np.nan]]) for ring in rings])                # nan = gap between islands
        fig.add_trace(go.Scatter(x=outline[:, 0], y=outline[:, 1], mode="lines", line=dict(color="white", width=1), fill="toself",
                                 fillcolor=colour, hoveron="fills", hoverinfo="text", text=hover, showlegend=False))
    for place, (x, y) in centres.items():
        label = f"<b>{place}</b>" if pd.isna(t.loc[place, "farms"]) else f"<b>{place}</b><br>{t.loc[place, 'Total_DM_S']:,.0f} ({t.loc[place, 'Total_DM_S'] - all_mean:+,.0f})"
        fig.add_annotation(x=x, y=y, text=label, showarrow=False, font=dict(size=12, color="black"), bgcolor="rgba(255,255,255,0.75)", borderpad=2)
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", showlegend=False, marker=dict(
        color=[0], cmin=-limit, cmax=limit, colorscale=EARTH, showscale=True,
        colorbar=dict(title="kg DM/ha against all regions", orientation="h", y=-0.1, thickness=14, len=0.8, tickformat="+,", tickvals=[-limit, 0, limit]))))
    (x0, y0), (x1, y1) = np.vstack(inside).min(axis=0) - 0.15, np.vstack(inside).max(axis=0) + 0.15
    fig.update_xaxes(visible=False, range=[x0, x1])
    fig.update_yaxes(visible=False, range=[y0, y1], scaleanchor="x", scaleratio=1 / np.cos(np.radians(53.5)))
    fig.update_layout(height=640, margin=dict(l=0, r=0, t=10, b=0), dragmode=False, hoverlabel=dict(bgcolor="white", font_size=14, font_color="black"))
    return fig

def region_by_year(t, chosen):
    """New for the app: a table of colours, one row per region and one column per year. White = the mean of all regions."""
    grid  = t.pivot(index="REGION", columns="YEAR", values="Total_DM_S") / 1000
    order = grid.drop(index="All regions").mean(axis=1).sort_values().index.tolist() + ["All regions"]
    grid  = grid.loc[order]
    names = [f"<b>{r}</b>" if r in (chosen, "All regions") else r for r in order]
    middle = grid.loc["All regions"].mean()
    fig = go.Figure(go.Heatmap(z=grid, x=grid.columns.astype(str), y=names, colorscale=EARTH, zmin=middle - 4, zmax=middle + 4, xgap=3, ygap=3, texttemplate="%{z:.1f}",
                               textfont=dict(size=14), hovertemplate="%{y}, %{x}: %{z:.1f}<extra></extra>", hoverongaps=False,
                               colorbar=dict(title="t DM/ha", thickness=14)))
    fig.update_layout(height=430, margin=dict(l=0, r=0, t=10, b=0), plot_bgcolor="#F1F1EE", xaxis=dict(type="category", showgrid=False), yaxis=dict(showgrid=False))
    return fig

def seasonal_growth_by_year(t):
    """New for the app: each season above or below its own mean of all years. Teal = above, brown = below."""
    season = t.set_index("YEAR")[SEASON_COLS]
    mean   = season.loc["All years"]
    season = season.drop(index="All years")
    change = season - mean
    limit  = 1.35 * np.nanmax(np.abs(change.to_numpy()))                # the same scale for the three seasons
    fig    = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.07, subplot_titles=[f"<b>{c}</b>, mean {mean[c]:,.0f} kg DM/ha" for c in SEASON_COLS])
    for i, c in enumerate(SEASON_COLS, 1):
        fig.add_trace(go.Bar(x=change.index.astype(str), y=change[c], text=[f"{v:+,.0f}" if pd.notna(v) else "" for v in change[c]], textposition="outside", constraintext="none", textfont=dict(size=10), cliponaxis=False,
                             marker=dict(color=[BROWN if v < 0 else LIGHT_TEAL for v in change[c]]),
                             customdata=season[c], hovertemplate="%{customdata:,.0f} kg DM/ha<extra></extra>"), row=i, col=1)
        fig.add_hline(y=0, line=dict(color="black", width=1), row=i, col=1)
    fig.update_yaxes(range=[-limit, limit], tickformat="+,", dtick=1000, zeroline=False)
    fig.update_yaxes(title="kg DM/ha against the mean of the season", row=2, col=1)
    fig.update_xaxes(type="category", tickangle=-45, showgrid=False)
    fig.update_annotations(x=0, xanchor="left", font_size=14)
    fig.update_layout(height=640, margin=dict(l=0, r=0, t=30, b=0), showlegend=False, bargap=0.3, hoverlabel=dict(bgcolor="white", font_size=14, font_color="black"))
    return fig

def sward_age(t):
    """Notebook 03, cell 28, panel 2."""
    ages  = lambda d: [str(a) if a < 15 else "15+" for a in d["AGE_C"]]
    rel_t = t.dropna(subset=["mean_rel"])
    rel = go.Figure(go.Bar(x=ages(rel_t), y=rel_t["mean_rel"], marker=dict(color=[BROWN if v < 0 else LIGHT_TEAL for v in rel_t["mean_rel"]], line=dict(color="black", width=1)),
                           error_y=dict(array=rel_t["ci_rel"], thickness=1.2), customdata=rel_t[["ci_rel"]],
                           hovertemplate="%{y:+,.0f} kg DM/ha (+/- %{customdata[0]:,.0f})<extra></extra>"))
    rel.update_layout(title="Compared with Other Paddocks on the Same Farm, Same Year", yaxis_title="Paddock minus farm-year mean (kg DM/ha)")
    rel.update_layout(height=460, hovermode="x", margin=dict(l=0, r=0, t=50, b=0), xaxis=dict(title="Sward age (years since sowing)", type="category"),
                      hoverlabel=dict(bgcolor="white", font_size=14, font_color="black"))
    return rel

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
    for col, colour, side in [("detail", BROWN, "middle left"), ("topic", TEAL, "top center"), ("article", LIGHT_TEAL, "middle right")]:
        points = [(name, xy) for (c, name), xy in place.items() if c == col]
        fig.add_trace(go.Scatter(x=[xy[0] for _, xy in points], y=[xy[1] for _, xy in points], text=[name for name, _ in points], textposition=side,
                                 mode="markers+text", marker=dict(size=13, color=colour), hoverinfo="text"))
    fig.update_layout(showlegend=False, height=height, margin=dict(l=0, r=0, t=10, b=0), dragmode=False, plot_bgcolor="rgba(0,0,0,0)")
    fig.update_xaxes(visible=False, range=[-0.7, 2.7])
    fig.update_yaxes(visible=False, range=[-0.03, 1.05])
    return fig
