from functools import lru_cache
from pathlib import Path
import re
import matplotlib.pyplot as plt
import pandas as pd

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


def sus_establishments_per_city(city: str, caminho_csv: str | Path = ARQUIVO_SAUDE):
    df = carregar_dados_sus(caminho_csv)
    df_cidade = df[df["Cidade"].str.lower() == city.strip().lower()].sort_values("Ano")

    if df_cidade.empty:
        raise ValueError(f"Cidade '{city}' não encontrada na base de dados.")

    years = df_cidade["Ano"].tolist()
    counts = df_cidade["Quantidade"].astype(int).tolist()

    fig, axis = plt.subplots(figsize=(10, 5), dpi=300)  # 3000x1500 px

    # Destaca a barra com a maior quantidade de estabelecimentos do SUS
    colors = ["#CE1446" if count == max(counts) else "#E17572" for count in counts]

    bars = axis.bar(years, counts, color=colors, width=0.45)

    axis.set_ylabel("Estabelecimentos SUS")
    axis.set_title(f"Estabelecimentos de Saúde do SUS — {df_cidade['Cidade'].iloc[0]}", pad=12)

    # Remove os rótulos do eixo vertical
    axis.set_yticks([])

    # Remove as linhas de borda do gráfico
    for spine in ["top", "left", "right"]:
        axis.spines[spine].set_visible(False)

    # Insere rótulos inteiros sobre as barras
    rotulos = [str(c) for c in counts]
    axis.bar_label(
        bars,
        labels=rotulos,
        padding=3,
        fontsize=9,
        fontweight="bold",
    )

    # Aumenta o limite vertical em 15% para dar espaço aos rótulos de dados
    topo = max(counts) if max(counts) > 0 else 1
    axis.set_ylim(0, topo * 1.15)

    # Rotaciona os rótulos do eixo horizontal em 30º
    axis.tick_params(axis="x", rotation=30)
    fig.tight_layout()

    return fig