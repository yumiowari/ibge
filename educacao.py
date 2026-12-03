"""Gráficos de educação municipal de MG.
Execute: python -m streamlit run educacao.py
Dependências: python -m pip install pandas plotly streamlit
Coloque os três CSVs na mesma pasta deste arquivo.
"""
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go


def ler_indicador(nome_arquivo, nome_coluna, pasta):
    tabela = pd.read_csv(
        Path(pasta) / nome_arquivo,
        encoding="utf-8-sig",
        skipinitialspace=True,
        na_values=["-"],
    )

    # Cada arquivo possui duas colunas: município e indicador.
    tabela.columns = ["municipio", nome_coluna]
    tabela["municipio"] = tabela["municipio"].astype(str).str.strip()
    tabela[nome_coluna] = pd.to_numeric(tabela[nome_coluna], errors="coerce")

    return tabela


def carregar_dados(pasta=None):
    """Lê e une os indicadores, preservando valores ausentes."""
    pasta = Path(pasta) if pasta is not None else Path(__file__).resolve().parent

    escolarizacao = ler_indicador("anos_esc.csv", "escolarizacao", pasta)
    ideb_iniciais = ler_indicador("IDEB_INICIAIS.csv", "ideb_iniciais", pasta)
    ideb_finais = ler_indicador("IDEB_FINAIS.csv", "ideb_finais", pasta)

    dados = (
        escolarizacao.merge(
            ideb_iniciais,
            on="municipio",
            how="outer",
            validate="one_to_one",
        )
        .merge(
            ideb_finais,
            on="municipio",
            how="outer",
            validate="one_to_one",
        )
        .sort_values("municipio")
        .reset_index(drop=True)
    )

    return dados


def grafico_comparacao_ideb(
    dados: pd.DataFrame,
    municipios_escolhidos: list[str],
    municipio_destaque: str | None = None,
    titulo: str | None = None,
) -> go.Figure | None:
    """Retorna barras agrupadas dos IDEBs na ordem informada, destacando o município selecionado."""
    if not municipios_escolhidos:
        return None

    ordem = list(dict.fromkeys(municipios_escolhidos))
    comparacao = dados.loc[dados["municipio"].isin(ordem)].copy()
    comparacao = comparacao.dropna(subset=["ideb_iniciais", "ideb_finais"], how="all")

    if comparacao.empty:
        return None

    comparacao["_ordem"] = comparacao["municipio"].map({m: i for i, m in enumerate(ordem)})
    comparacao = comparacao.sort_values("_ordem")

    cidades = comparacao["municipio"].tolist()
    vals_ini = comparacao["ideb_iniciais"].tolist()
    vals_fin = comparacao["ideb_finais"].tolist()

    text_ini = [f"{v:.1f}".replace(".", ",") if pd.notna(v) else "" for v in vals_ini]
    text_fin = [f"{v:.1f}".replace(".", ",") if pd.notna(v) else "" for v in vals_fin]

    destaque_key = municipio_destaque.strip().lower() if municipio_destaque else None
    destaque_idx = next(
        (i for i, c in enumerate(cidades) if destaque_key and c.strip().lower() == destaque_key),
        None,
    )
    labels_cidades = [
        f"<b>{c}</b>" if i == destaque_idx else c
        for i, c in enumerate(cidades)
    ]

    horizontal = len(cidades) > 6
    chart_title = titulo or "IDEB da Rede Pública — Municípios Selecionados"

    fig = go.Figure()

    if horizontal:
        fig.add_trace(
            go.Bar(
                name="Anos iniciais",
                y=labels_cidades,
                x=vals_ini,
                orientation="h",
                marker_color="#2563EB",
                text=text_ini,
                textposition="outside",
                cliponaxis=False,
                hovertemplate="<b>%{x:,.1f}</b><extra>Anos iniciais</extra>",
            )
        )
        fig.add_trace(
            go.Bar(
                name="Anos finais",
                y=labels_cidades,
                x=vals_fin,
                orientation="h",
                marker_color="#F59E0B",
                text=text_fin,
                textposition="outside",
                cliponaxis=False,
                hovertemplate="<b>%{x:,.1f}</b><extra>Anos finais</extra>",
            )
        )

        shapes = []
        if destaque_idx is not None:
            shapes.append(
                dict(
                    type="rect",
                    xref="paper",
                    x0=0,
                    x1=1,
                    yref="y",
                    y0=destaque_idx - 0.48,
                    y1=destaque_idx + 0.48,
                    fillcolor="rgba(239, 68, 68, 0.08)",
                    line_width=0,
                    layer="below",
                )
            )

        fig.update_layout(
            title=dict(text=chart_title, font=dict(size=16)),
            template="plotly_white",
            barmode="group",
            bargap=0.22,
            bargroupgap=0.08,
            hovermode="y unified",
            separators=",.",
            shapes=shapes,
            xaxis=dict(
                title="IDEB",
                range=[0, 10.8],
                dtick=2,
                gridcolor="rgba(0,0,0,0.08)",
            ),
            yaxis=dict(
                title="",
                type="category",
                categoryorder="array",
                categoryarray=labels_cidades,
                autorange="reversed",
                automargin=True,
            ),
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="right",
                x=1,
                title_text="",
            ),
            margin=dict(l=20, r=35, t=80, b=45),
            height=max(460, len(cidades) * 38 + 120),
        )
    else:
        fig.add_trace(
            go.Bar(
                name="Anos iniciais",
                x=labels_cidades,
                y=vals_ini,
                marker_color="#2563EB",
                text=text_ini,
                textposition="outside",
                cliponaxis=False,
                hovertemplate="<b>%{y:,.1f}</b><extra>Anos iniciais</extra>",
            )
        )
        fig.add_trace(
            go.Bar(
                name="Anos finais",
                x=labels_cidades,
                y=vals_fin,
                marker_color="#F59E0B",
                text=text_fin,
                textposition="outside",
                cliponaxis=False,
                hovertemplate="<b>%{y:,.1f}</b><extra>Anos finais</extra>",
            )
        )

        shapes = []
        if destaque_idx is not None:
            shapes.append(
                dict(
                    type="rect",
                    xref="x",
                    x0=destaque_idx - 0.48,
                    x1=destaque_idx + 0.48,
                    yref="paper",
                    y0=0,
                    y1=1,
                    fillcolor="rgba(239, 68, 68, 0.08)",
                    line_width=0,
                    layer="below",
                )
            )

        fig.update_layout(
            title=dict(text=chart_title, font=dict(size=16)),
            template="plotly_white",
            barmode="group",
            hovermode="x unified",
            separators=",.",
            shapes=shapes,
            xaxis=dict(
                title="Município",
                type="category",
                categoryorder="array",
                categoryarray=labels_cidades,
            ),
            yaxis=dict(
                title="IDEB",
                range=[0, 10.8],
                dtick=2,
                gridcolor="rgba(0,0,0,0.08)",
            ),
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="right",
                x=1,
                title_text="",
            ),
            margin=dict(l=60, r=20, t=80, b=40),
            height=460,
        )

    return fig

def grafico_ranking_escolarizacao(
    dados: pd.DataFrame,
    quantidade: int = 20,
    maiores: bool = False,
    municipio_destaque: str | None = None,
) -> go.Figure | None:
    """Retorna ranking de escolarização (6 a 14 anos) com cálculo exato de posições e empates."""
    if quantidade < 1:
        raise ValueError("A quantidade deve ser positiva.")

    base_ranking = dados.dropna(subset=["escolarizacao"]).copy()
    if base_ranking.empty:
        return None

    # Posição oficial em MG (1º = maior taxa) e posição no critério escolhido
    base_ranking["rank_mg"] = (
        base_ranking["escolarizacao"]
        .rank(method="min", ascending=False)
        .astype(int)
    )
    base_ranking["posicao"] = (
        base_ranking["escolarizacao"]
        .rank(method="min", ascending=not maiores)
        .astype(int)
    )

    # Inclui todos os municípios empatados na posição limite
    ranking = base_ranking.loc[base_ranking["posicao"] <= quantidade].copy()

    # No Plotly horizontal, o último item do eixo Y aparece no topo:
    # maiores=True  -> maior valor no topo; empates em A–Z de cima para baixo
    # maiores=False -> menor valor no topo; empates em A–Z de cima para baixo
    ranking = ranking.sort_values(
        by=["escolarizacao", "municipio"],
        ascending=[maiores, False],
    )

    destaque_key = municipio_destaque.strip().lower() if municipio_destaque else None
    ranking["_city_key"] = ranking["municipio"].str.strip().str.lower()

    y_labels = [
        f"{pos}º — {mun}"
        for pos, mun in zip(ranking["posicao"], ranking["municipio"])
    ]
    x_values = ranking["escolarizacao"].tolist()
    bar_texts = [f"{v:.2f}%".replace(".", ",") for v in x_values]
    bar_colors = [
        "#EF4444" if (destaque_key and key == destaque_key) else "#0891B2"
        for key in ranking["_city_key"]
    ]
    customdata = list(
        zip(
            ranking["municipio"].tolist(),
            ranking["rank_mg"].tolist(),
            ranking["posicao"].tolist(),
        )
    )

    hover_tpl = (
        "<b>%{customdata[0]}</b><br>"
        "Ranking em MG: %{customdata[1]}º<br>"
        "Escolarização: %{x:,.2f}%<extra></extra>"
        if maiores
        else "<b>%{customdata[0]}</b><br>"
        "Posição (menores taxas): %{customdata[2]}º<br>"
        "Ranking geral em MG: %{customdata[1]}º<br>"
        "Escolarização: %{x:,.2f}%<extra></extra>"
    )

    tipo_titulo = "maiores" if maiores else "menores"
    sufixo_empate = (
        f" (exibindo {len(ranking)} com empates)"
        if len(ranking) > quantidade
        else ""
    )
    titulo = f"{quantidade} {tipo_titulo} taxas de escolarização — MG{sufixo_empate}"

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=x_values,
            y=y_labels,
            orientation="h",
            marker_color=bar_colors,
            text=bar_texts,
            textposition="outside",
            cliponaxis=False,
            customdata=customdata,
            hovertemplate=hover_tpl,
        )
    )

    # Se o município selecionado estiver fora do recorte, adiciona linha vertical de referência
    if destaque_key and destaque_key not in set(ranking["_city_key"]):
        base_destaque = base_ranking.loc[
            base_ranking["municipio"].str.strip().str.lower() == destaque_key
        ]
        if not base_destaque.empty:
            row = base_destaque.iloc[0]
            val_ref = float(row["escolarizacao"])
            val_fmt = f"{val_ref:.2f}%".replace(".", ",")
            fig.add_vline(
                x=val_ref,
                line_dash="dash",
                line_color="#EF4444",
                line_width=1.8,
                annotation_text=f"{row['municipio']}: {val_fmt} ({int(row['rank_mg'])}º em MG)",
                annotation_position="top",
                annotation_font=dict(color="#EF4444", size=11),
            )

    max_x = max(100.0, float(ranking["escolarizacao"].max()))
    chart_height = max(440, len(ranking) * 28 + 120)

    fig.update_layout(
        title=dict(text=titulo, font=dict(size=16)),
        template="plotly_white",
        separators=",.",
        showlegend=False,
        xaxis=dict(
            title="Escolarização de 6 a 14 anos (%)",
            range=[0, max_x * 1.12],
            dtick=20,
            ticksuffix="%",
            gridcolor="rgba(0,0,0,0.08)",
        ),
        yaxis=dict(
            title="",
            categoryorder="array",
            categoryarray=y_labels,
            automargin=True,
        ),
        margin=dict(l=20, r=40, t=80, b=45),
        height=chart_height,
    )

    return fig


def grafico_dispersao_ideb(
    dados: pd.DataFrame,
    municipio_destaque: str | None = None,
) -> go.Figure | None:
    """Retorna dispersão dos IDEBs com medianas estaduais e destaque opcional do município."""
    base_dispersao = dados.dropna(subset=["ideb_iniciais", "ideb_finais"]).copy()
    if base_dispersao.empty:
        return None

    med_ini = float(base_dispersao["ideb_iniciais"].median())
    med_fin = float(base_dispersao["ideb_finais"].median())

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=base_dispersao["ideb_iniciais"],
            y=base_dispersao["ideb_finais"],
            mode="markers",
            name="Municípios de MG",
            text=base_dispersao["municipio"],
            marker=dict(size=7, color="#7C3AED", opacity=0.55),
            hovertemplate=(
                "<b>%{text}</b><br>"
                "IDEB — anos iniciais: %{x:,.1f}<br>"
                "IDEB — anos finais: %{y:,.1f}<extra></extra>"
            ),
        )
    )

    fig.add_vline(
        x=med_ini,
        line_dash="dot",
        line_color="#94A3B8",
        annotation_text=f"Mediana MG: {med_ini:.1f}".replace(".", ","),
        annotation_position="top right",
        annotation_font=dict(size=11, color="#64748B"),
    )
    fig.add_hline(
        y=med_fin,
        line_dash="dot",
        line_color="#94A3B8",
        annotation_text=f"Mediana MG: {med_fin:.1f}".replace(".", ","),
        annotation_position="bottom right",
        annotation_font=dict(size=11, color="#64748B"),
    )

    if municipio_destaque:
        destaque_key = municipio_destaque.strip().lower()
        city_disp = base_dispersao.loc[
            base_dispersao["municipio"].str.strip().str.lower() == destaque_key
        ]
        if not city_disp.empty:
            fig.add_trace(
                go.Scatter(
                    x=city_disp["ideb_iniciais"],
                    y=city_disp["ideb_finais"],
                    mode="markers+text",
                    name=city_disp["municipio"].iloc[0],
                    text=city_disp["municipio"],
                    textposition="top center",
                    textfont=dict(color="#EF4444", size=12),
                    marker=dict(
                        size=13,
                        color="#EF4444",
                        line=dict(width=2, color="white"),
                    ),
                    hovertemplate=(
                        "<b>%{text}</b><br>"
                        "IDEB — anos iniciais: %{x:,.1f}<br>"
                        "IDEB — anos finais: %{y:,.1f}<extra></extra>"
                    ),
                )
            )

    fig.update_layout(
        title=dict(
            text="Relação entre IDEB dos Anos Iniciais e Finais — MG",
            font=dict(size=16),
        ),
        template="plotly_white",
        separators=",.",
        xaxis=dict(
            title="IDEB — anos iniciais",
            range=[0, 10.3],
            dtick=2,
            gridcolor="rgba(0,0,0,0.08)",
        ),
        yaxis=dict(
            title="IDEB — anos finais",
            range=[0, 10.3],
            dtick=2,
            gridcolor="rgba(0,0,0,0.08)",
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
        ),
        margin=dict(l=60, r=20, t=80, b=45),
        height=500,
    )

    return fig


def main():
    """Interface Streamlit; as funções acima podem ser importadas separadamente."""
    import streamlit as st

    st.set_page_config(page_title="Educação municipal — MG", layout="wide")
    st.title("Educação nos municípios de Minas Gerais")
    st.caption("Fonte: IBGE Cidades. Confirme os anos em Notas & Fontes; os CSVs não informam os períodos.")
    try:
        dados = carregar_dados()
    except (OSError, ValueError, pd.errors.ParserError) as erro:
        st.error(f"Não foi possível carregar os CSVs: {erro}")
        st.stop()

    st.subheader("Comparação do IDEB")
    municipios = st.multiselect(
        "Municípios",
        dados["municipio"].tolist(),
        default=[
            m for m in ["Itajubá", "Belo Horizonte", "Pouso Alegre"]
            if m in dados["municipio"].values
        ],
    )
    fig_comp = grafico_comparacao_ideb(dados, municipios)
    if fig_comp is not None:
        st.plotly_chart(fig_comp, width="stretch", config={"displaylogo": False})
    else:
        st.info("Selecione pelo menos um município com dados de IDEB.")

    st.subheader("Ranking de escolarização")
    max_slider = min(50, int(dados["escolarizacao"].notna().sum()))
    quantidade = st.slider("Quantidade de municípios", 1, max_slider, min(20, max_slider))
    maiores = st.radio("Exibir", ["Maiores taxas", "Menores taxas"]) == "Maiores taxas"
    fig_rank = grafico_ranking_escolarizacao(dados, quantidade, maiores)
    if fig_rank is not None:
        st.plotly_chart(fig_rank, width="stretch", config={"displaylogo": False})
    st.caption("Empates na posição limite são incluídos automaticamente com a mesma colocação.")

    st.subheader("Relação entre os IDEBs")
    fig_disp = grafico_dispersao_ideb(dados)
    if fig_disp is not None:
        st.plotly_chart(fig_disp, width="stretch", config={"displaylogo": False})
    st.caption("Cada ponto é um município; os indicadores não acompanham uma mesma turma.")

    with st.expander("Dados e valores ausentes"):
        st.dataframe(dados)
        st.dataframe(dados.isna().sum().rename("Ausentes").to_frame())


if __name__ == "__main__":
    main()