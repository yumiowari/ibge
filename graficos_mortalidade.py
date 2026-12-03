from functools import lru_cache
from pathlib import Path
import re

import pandas as pd
import plotly.graph_objects as go

ARQUIVO_PADRAO = Path(__file__).parent / "Taxa de mortalidade infantil.csv"


@lru_cache(maxsize=4)
def carregar_dados_mortalidade(caminho_csv: str | Path = ARQUIVO_PADRAO) -> pd.DataFrame:
    df = pd.read_csv(
        caminho_csv,
        encoding="utf-8-sig",
        na_values=["-", "...", "X", "..", ""],
    )
    df.columns = [str(col).strip() for col in df.columns]

    # Filtra apenas a Taxa de mortalidade infantil
    df = df[df["Nome"].astype(str).str.strip() == "Taxa de mortalidade infantil"].copy()

    # Seleciona as colunas de anos (2006 a 2025)
    cols_anos = [c for c in df.columns if re.fullmatch(r"(19|20)\d{2}", c)]

    df_long = df.melt(
        id_vars=["Localidade"],
        value_vars=cols_anos,
        var_name="Ano",
        value_name="Taxa",
    )

    df_long = df_long.rename(columns={"Localidade": "Cidade"})
    df_long["Cidade"] = df_long["Cidade"].astype(str).str.strip()
    df_long["Ano"] = df_long["Ano"].astype(str).str.strip()
    df_long["Taxa"] = pd.to_numeric(df_long["Taxa"], errors="coerce")

    return df_long.dropna(subset=["Cidade", "Ano", "Taxa"]).sort_values(["Cidade", "Ano"])


def listar_cidades(caminho_csv: str | Path = ARQUIVO_PADRAO) -> list[str]:
    df = carregar_dados_mortalidade(caminho_csv)
    return sorted(df["Cidade"].unique().tolist())


def infant_mortality_per_city(
    city: str,
    caminho_csv: str | Path = ARQUIVO_PADRAO,
    final_year: int | None = None,
) -> go.Figure | None:
    df = carregar_dados_mortalidade(caminho_csv)
    df_cidade = df[df["Cidade"].str.lower() == city.strip().lower()].copy()

    if df_cidade.empty:
        return None

    df_cidade["_ano_int"] = df_cidade["Ano"].astype(int)
    if final_year is not None:
        df_cidade = df_cidade[df_cidade["_ano_int"] <= int(final_year)]

    df_cidade = df_cidade.sort_values("_ano_int")
    if df_cidade.empty:
        return None

    city_name = df_cidade["Cidade"].iloc[0]
    years = df_cidade["_ano_int"].tolist()
    rates = df_cidade["Taxa"].tolist()
    start_year, end_year = years[0], years[-1]
    max_rate = max(rates)

    # Variação em pontos por mil (‰) evita divisão por zero em anos com taxa 0,00‰
    delta_labels = []
    for i, rate in enumerate(rates):
        if i == 0:
            delta_labels.append("")
        else:
            diff = rate - rates[i - 1]
            prev_yr = years[i - 1]
            delta_labels.append(f" ({diff:+.2f}‰ vs. {prev_yr})".replace(".", ","))

    # Destaca o(s) ponto(s) de pico apenas quando há taxa maior que zero
    marker_colors = [
        "#CE1446" if (max_rate > 0 and r == max_rate) else "#E17572"
        for r in rates
    ]
    marker_sizes = [
        10 if (max_rate > 0 and r == max_rate) else 7
        for r in rates
    ]
    peak_texts = [
        f"<b>{r:.2f}‰</b>".replace(".", ",") if (max_rate > 0 and r == max_rate) else ""
        for r in rates
    ]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=years,
            y=rates,
            mode="lines+markers+text",
            name="Taxa de Mortalidade Infantil",
            line=dict(color="#E17572", width=2.5),
            marker=dict(color=marker_colors, size=marker_sizes),
            text=peak_texts,
            textposition="top center",
            textfont=dict(color="#CE1446", size=11),
            customdata=delta_labels,
            hovertemplate="<b>%{y:,.2f}‰</b>%{customdata}<extra></extra>",
        )
    )

    y_top = max_rate * 1.18 if max_rate > 0 else 1

    fig.update_layout(
        title=dict(
            text=f"Taxa de Mortalidade Infantil — {city_name} ({start_year}–{end_year})",
            font=dict(size=16),
        ),
        template="plotly_white",
        hovermode="x unified",
        separators=",.",
        showlegend=False,
        xaxis=dict(
            title="Ano",
            tickformat="d",
            dtick=1 if (end_year - start_year) <= 20 else None,
            rangeslider=dict(visible=len(years) > 6, thickness=0.08),
        ),
        yaxis=dict(
            title="Óbitos por mil nascidos vivos (‰)",
            tickformat=",.2f",
            range=[0, y_top],
            gridcolor="rgba(0,0,0,0.08)",
        ),
        margin=dict(l=65, r=20, t=70, b=40),
        height=480,
    )

    return fig