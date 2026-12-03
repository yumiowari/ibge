from functools import lru_cache
from pathlib import Path
import re

import pandas as pd
import plotly.graph_objects as go

ARQUIVO_SAUDE = Path(__file__).parent / "Serviços de saúde.csv"


@lru_cache(maxsize=4)
def carregar_dados_sus(caminho_csv: str | Path = ARQUIVO_SAUDE) -> pd.DataFrame:
    df = pd.read_csv(
        caminho_csv,
        encoding="utf-8-sig",
        na_values=["-", "...", "X", "..", ""],
    )
    df.columns = [str(col).strip() for col in df.columns]

    # Filtra exclusivamente a posição 1.4.4 (SUS - estabelecimentos)
    df = df[df["Posição"].astype(str).str.strip() == "1.4.4"].copy()

    cols_anos = [c for c in df.columns if re.fullmatch(r"(19|20)\d{2}", c)]

    df_long = df.melt(
        id_vars=["Localidade"],
        value_vars=cols_anos,
        var_name="Ano",
        value_name="Quantidade",
    )

    df_long = df_long.rename(columns={"Localidade": "Cidade"})
    df_long["Cidade"] = df_long["Cidade"].astype(str).str.strip()
    df_long["Ano"] = df_long["Ano"].astype(str).str.strip()
    df_long["Quantidade"] = pd.to_numeric(df_long["Quantidade"], errors="coerce")

    return df_long.dropna(subset=["Cidade", "Ano", "Quantidade"]).sort_values(["Cidade", "Ano"])


def listar_cidades_sus(caminho_csv: str | Path = ARQUIVO_SAUDE) -> list[str]:
    df = carregar_dados_sus(caminho_csv)
    return sorted(df["Cidade"].unique().tolist())


def sus_establishments_per_city(
    city: str,
    caminho_csv: str | Path = ARQUIVO_SAUDE,
    final_year: int | None = None,
) -> go.Figure | None:
    df = carregar_dados_sus(caminho_csv)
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
    years = df_cidade["Ano"].tolist()
    counts = df_cidade["Quantidade"].astype(int).tolist()
    max_count = max(counts)

    colors = [
        "#CE1446" if (max_count > 0 and c == max_count) else "#E17572"
        for c in counts
    ]
    bar_labels = [f"{c:,}".replace(",", ".") for c in counts]

    delta_labels = []
    for i, count in enumerate(counts):
        if i == 0:
            delta_labels.append("")
        else:
            diff = count - counts[i - 1]
            prev_yr = years[i - 1]
            if diff == 0:
                delta_labels.append(f" (sem variação vs. {prev_yr})")
            else:
                delta_labels.append(f" ({diff:+d} vs. {prev_yr})")

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=years,
            y=counts,
            width=0.45,
            marker_color=colors,
            text=bar_labels,
            textposition="outside",
            textfont=dict(size=12, color="#222222"),
            cliponaxis=False,
            customdata=delta_labels,
            hovertemplate="<b>%{y:,.0f}</b> estabelecimentos%{customdata}<extra></extra>",
        )
    )

    y_top = max_count * 1.18 if max_count > 0 else 1

    fig.update_layout(
        title=dict(
            text=f"Estabelecimentos de Saúde do SUS — {city_name}",
            font=dict(size=16),
        ),
        template="plotly_white",
        hovermode="x unified",
        separators=",.",
        showlegend=False,
        xaxis=dict(
            title="Ano",
            type="category",
        ),
        yaxis=dict(
            title="Estabelecimentos SUS",
            tickformat=",d",
            range=[0, y_top],
            gridcolor="rgba(0,0,0,0.08)",
        ),
        margin=dict(l=65, r=20, t=70, b=40),
        height=460,
    )

    return fig