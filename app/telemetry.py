"""Plots of the saved simulation, with one-to-one mappings to replay values."""

import plotly.graph_objects as go

PANEL = "#12232b"
INK = "#e9f2f2"
MUTED = "#a2b6be"
GRID = "#2a424d"
MEASURED = "#6eddcc"
BASELINE = "#a4b8c3"
INTERVENTION = "#f8b56e"
LIMIT = "#ee8a81"

PLOT_CONFIG = {"displaylogo": False, "scrollZoom": False, "responsive": True}


def _frame(figure, height):
    figure.update_layout(
        height=height, paper_bgcolor=PANEL, plot_bgcolor=PANEL,
        font={"family": "IBM Plex Sans, sans-serif", "size": 13, "color": INK},
        margin={"l": 12, "r": 23, "t": 48, "b": 18},
        legend={"orientation": "h", "x": 0, "y": 1.02, "xanchor": "left", "yanchor": "bottom"},
        hoverlabel={"bgcolor": "#0a171e", "font_color": INK},
        transition={"duration": 260, "easing": "cubic-out"},
    )
    return figure


def temperature_chart(minutes, curves, *, observed=False):
    """Observed or forecast inlet temperatures with the simulator failure threshold."""
    figure = go.Figure()
    for label, values, color in curves:
        figure.add_trace(go.Scatter(
            x=list(minutes), y=list(values), name=label, mode="lines",
            line={"color": color, "width": 2.5},
            hovertemplate="%{y:.2f} °C<extra>%{fullData.name}</extra>",
        ))
    figure.add_trace(go.Scatter(
        x=[minutes[0], minutes[-1]], y=[32, 32], name="Failure threshold", mode="lines",
        line={"color": LIMIT, "width": 1.5, "dash": "dash"},
        hovertemplate="32 °C<extra>Failure threshold</extra>",
    ))
    _frame(figure, 255 if observed else 295)
    figure.update_layout(hovermode="x unified")
    figure.update_xaxes(title="Minutes relative to decision" if observed else "Minutes after decision",
                        gridcolor=GRID, tickfont_color=MUTED, zeroline=False, automargin=True)
    figure.update_yaxes(title="Rack inlet (°C)", gridcolor=GRID, tickfont_color=MUTED, automargin=True)
    return figure


def model_risk_chart(rows, *, spatial):
    """Pair each model's recorded no-change and intervention risk."""
    figure = go.Figure()
    names = [row["World"] for row in rows]
    indices = list(range(1, len(rows) + 1))
    weights = [row["Weight"] for row in rows]
    baseline = [row["No-change risk"] for row in rows]
    intervention = [row["Your-change risk"] for row in rows]
    for name, index, before, after in zip(names, indices, baseline, intervention):
        common = {"mode": "lines", "line": {"color": GRID, "width": 3},
                  "hoverinfo": "skip", "showlegend": False}
        if spatial:
            figure.add_trace(go.Scatter3d(x=[index, index], y=[0, 1], z=[before, after], **common))
        else:
            figure.add_trace(go.Scatter(x=[before, after], y=[name, name], **common))

    for phase, label, values, color in (
        (0, "No change", baseline, BASELINE),
        (1, "Your change", intervention, INTERVENTION),
    ):
        common = {"name": label, "mode": "markers", "text": names, "customdata": weights,
                  "marker": {"color": color, "size": 8}}
        if spatial:
            figure.add_trace(go.Scatter3d(
                x=indices, y=[phase] * len(rows), z=values, **common,
                hovertemplate="%{text}<br>Risk %{z:.1%}<br>Model weight %{customdata:.1%}<extra>%{fullData.name}</extra>",
            ))
        else:
            figure.add_trace(go.Scatter(
                x=values, y=names, **common,
                hovertemplate="%{text}<br>Risk %{x:.1%}<br>Model weight %{customdata:.1%}<extra>%{fullData.name}</extra>",
            ))
    _frame(figure, 390 if spatial else min(470, max(255, len(rows) * 33 + 105)))
    if spatial:
        axis = {"gridcolor": GRID, "showbackground": False, "zerolinecolor": GRID}
        figure.update_layout(scene={
            "xaxis": {**axis, "title": "Model", "tickvals": indices},
            "yaxis": {**axis, "title": "", "tickvals": [0, 1], "ticktext": ["No change", "Your change"]},
            "zaxis": {**axis, "title": "Predicted risk", "tickformat": ".0%", "range": [0, 1]},
            "dragmode": "orbit", "camera": {"eye": {"x": 1.45, "y": -1.55, "z": 0.85}},
        })
    else:
        figure.update_xaxes(title="Predicted failure risk", tickformat=".0%", range=[-0.025, 1.025],
                            gridcolor=GRID, zeroline=False, automargin=True)
        figure.update_yaxes(autorange="reversed", tickfont_color=MUTED, automargin=True)
    return figure
