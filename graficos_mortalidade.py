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

    # Filtra apenas a Taxa de mortalidade infantil (ignora Nascidos vivos, Óbitos e rodapé)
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

    fig, axis = plt.subplots(figsize=(10, 5), dpi=300)  # 3000x1500 px

    # Destaca a barra com a maior taxa de mortalidade infantil
    colors = ["#CE1446" if rate == max(rates) else "#E17572" for rate in rates]

    bars = axis.bar(years, rates, color=colors, width=2 / 3)

    axis.set_ylabel("Taxa de Mortalidade Infantil (‰)")
    axis.set_title(f"Taxa de Mortalidade Infantil — {df_cidade['Cidade'].iloc[0]}", pad=12)

    # Remove os rótulos do eixo vertical
    axis.set_yticks([])

    # Remove as linhas de borda do gráfico
    for spine in ["top", "left", "right"]:
        axis.spines[spine].set_visible(False)

    # Insere rótulos de dados sobre as barras (compatível com qualquer versão do Matplotlib)
    rotulos = [f"{r:.1f}".replace(".", ",") for r in rates]
    axis.bar_label(
        bars,
        labels=rotulos,
        padding=2,
        fontsize=8,
        fontweight="bold",
    )

    # Aumenta o limite vertical em 10% para dar espaço aos rótulos de dados
    axis.set_ylim(0, max(rates) * 1.1)

    # Rotaciona os rótulos do eixo horizontal em 30º
    axis.tick_params(axis="x", rotation=30)
    fig.tight_layout()

    return fig