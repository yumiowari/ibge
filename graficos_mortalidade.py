from functools import lru_cache
from pathlib import Path
import re
import matplotlib.pyplot as plt
import pandas as pd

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


def infant_mortality_per_city(city: str, caminho_csv: str | Path = ARQUIVO_PADRAO):
    df = carregar_dados_mortalidade(caminho_csv)
    df_cidade = df[df["Cidade"].str.lower() == city.strip().lower()].sort_values("Ano")

    if df_cidade.empty:
        raise ValueError(f"Cidade '{city}' não encontrada na base de dados.")

    years = df_cidade["Ano"].tolist()
    rates = df_cidade["Taxa"].tolist()
    max_rate = max(rates)
    min_rate = min(rates)

    fig, axis = plt.subplots(figsize=(10, 5), dpi=300)  # 3000x1500 px

    # Linha principal com marcadores
    axis.plot(
        years,
        rates,
        color="#E17572",
        linewidth=2.2,
        marker="o",
        markersize=6,
        zorder=2,
    )

    # Destaca o(s) ponto(s) com a maior taxa de mortalidade infantil
    max_years = [y for y, r in zip(years, rates) if r == max_rate]
    max_rates = [r for r in rates if r == max_rate]
    axis.scatter(max_years, max_rates, color="#CE1446", s=55, zorder=3)

    axis.set_ylabel("Taxa de Mortalidade Infantil (‰)")
    axis.set_title(f"Taxa de Mortalidade Infantil — {df_cidade['Cidade'].iloc[0]}", pad=14)

    # Remove os rótulos do eixo vertical e as linhas de borda
    axis.set_yticks([])
    for spine in ["top", "left", "right"]:
        axis.spines[spine].set_visible(False)

    # Insere rótulos de dados acima de cada ponto (vírgula decimal)
    for year, rate in zip(years, rates):
        is_max = rate == max_rate
        axis.annotate(
            f"{rate:.2f}".replace(".", ","),
            xy=(year, rate),
            xytext=(0, 7),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
            fontweight="bold",
            color="#CE1446" if is_max else "#222222",
        )

    # Ajusta margens para os rótulos não cortarem nas extremidades
    topo_y = max_rate * 1.15 if max_rate > 0 else 1
    axis.set_ylim(max(0, min_rate * 0.8), topo_y)
    axis.margins(x=0.04)

    # Rotaciona os rótulos do eixo horizontal em 30º
    axis.tick_params(axis="x", rotation=30)
    fig.tight_layout()

    return fig