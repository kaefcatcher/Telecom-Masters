import pandas as pd
import numpy as np
from scipy.optimize import curve_fit
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.metrics import r2_score

df = pd.read_excel("tcp-ports.xlsx")
df_sorted = df.sort_values("Flows", ascending=False).reset_index(drop=True)
df_sorted["Rank"] = np.arange(1, len(df_sorted) + 1)


def zipf_law(rank, alpha, C):
    return C / (rank**alpha)


popt_nonlog, _ = curve_fit(
    zipf_law,
    df_sorted["Rank"],
    df_sorted["Flows"],
    p0=[1.0, df_sorted["Flows"].iloc[0]],
    bounds=([0, 0], [5, np.inf]),
)
alpha_nonlog, C_nonlog = popt_nonlog
r2_nonlog = r2_score(df_sorted["Flows"], zipf_law(df_sorted["Rank"], *popt_nonlog))

log_ranks = np.log(df_sorted["Rank"])
log_flows = np.log(df_sorted["Flows"])


def linear_fit(x, a, b):
    return a * x + b


popt_log, _ = curve_fit(linear_fit, log_ranks, log_flows)
alpha_log = -popt_log[0]
C_log = np.exp(popt_log[1])
r2_log = r2_score(log_flows, linear_fit(log_ranks, *popt_log))


def piecewise_cross(rank):
    """Находим точку пересечения двух моделей"""
    flows_nonlog = zipf_law(rank, alpha_nonlog, C_nonlog)
    flows_log = zipf_law(rank, alpha_log, C_log)
    return np.abs(flows_nonlog - flows_log)


cross_rank = df_sorted["Rank"][np.argmin(piecewise_cross(df_sorted["Rank"]))]
piecewise_values = [
    (
        zipf_law(r, alpha_nonlog, C_nonlog)
        if r <= cross_rank
        else zipf_law(r, alpha_log, C_log)
    )
    for r in df_sorted["Rank"]
]

fig = make_subplots(
    rows=2,
    cols=2,
    subplot_titles=(
        "Нелогарифмированные данные (Zipf fit)",
        "Логарифмированные данные (линейная аппроксимация)",
        "Кусочно-заданная аппроксимация",
        "",
    ),
)

fig.add_trace(
    go.Scatter(
        x=df_sorted["Rank"],
        y=df_sorted["Flows"],
        mode="markers",
        name="Данные",
        marker=dict(color="blue"),
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=df_sorted["Rank"],
        y=zipf_law(df_sorted["Rank"], alpha_nonlog, C_nonlog),
        mode="lines",
        name=f"Zipf α={alpha_nonlog:.3f}, R²={r2_nonlog:.3f}",
        line=dict(color="red"),
    ),
    row=1,
    col=1,
)

fig.add_trace(
    go.Scatter(
        x=log_ranks,
        y=log_flows,
        mode="markers",
        name="Лог-данные",
        marker=dict(color="blue"),
    ),
    row=1,
    col=2,
)
fig.add_trace(
    go.Scatter(
        x=log_ranks,
        y=linear_fit(log_ranks, *popt_log),
        mode="lines",
        name=f"Fit α={alpha_log:.3f}, R²={r2_log:.3f}",
        line=dict(color="red"),
    ),
    row=1,
    col=2,
)

fig.add_trace(
    go.Scatter(
        x=df_sorted["Rank"],
        y=df_sorted["Flows"],
        mode="markers",
        name="Данные",
        marker=dict(color="blue"),
    ),
    row=2,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=df_sorted["Rank"],
        y=piecewise_values,
        mode="lines",
        name=f"Кусочная модель (граница={cross_rank})",
        line=dict(color="green", dash="dash"),
    ),
    row=2,
    col=1,
)
fig.update_xaxes(title_text="Ранг", type="log", row=1, col=1)
fig.update_yaxes(title_text="Потоки", type="log", row=1, col=1)
fig.update_xaxes(title_text="ln(Ранг)", row=1, col=2)
fig.update_yaxes(title_text="ln(Потоки)", row=1, col=2)
fig.update_xaxes(title_text="Ранг", type="log", row=2, col=1)
fig.update_yaxes(title_text="Потоки", type="log", row=2, col=1)

fig.update_layout(
    height=1200,
    width=1600,
    legend=dict(orientation="h", y=-0.2),
    title="Анализ распределения потоков (Zipf)",
)

fig.show()

print(f"α (нелогарифмированные): {alpha_nonlog:.3f}, R²={r2_nonlog:.3f}")
print(f"α (логарифмированные): {alpha_log:.3f}, R²={r2_log:.3f}")
print(f"Граница кусочной аппроксимации: Rank={cross_rank}")
