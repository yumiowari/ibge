"""Gráficos de educação municipal de MG.
Execute: python -m streamlit run educacao.py
Dependências: python -m pip install pandas plotly streamlit
Coloque os três CSVs na mesma pasta deste arquivo.
"""
from pathlib import Path
import pandas as pd
import plotly.express as px

def ler_indicador(nome_arquivo, nome_coluna, pasta):
    tabela = pd.read_csv(
        Path(pasta) / nome_arquivo,
        encoding="utf-8-sig",
        skipinitialspace=True,
        na_values=["-"],
    )

    # Cada arquivo possui duas colunas: município e indicador.
    tabela.columns = ["municipio", nome_coluna]

    tabela["municipio"] = tabela["municipio"].str.strip()

    tabela[nome_coluna] = pd.to_numeric(
        tabela[nome_coluna],
        errors="coerce",
    )

    return tabela


def carregar_dados(pasta=None):
    """Lê e une os indicadores, preservando valores ausentes."""
    pasta = Path(pasta) if pasta is not None else Path(__file__).resolve().parent
    escolarizacao = ler_indicador(
        "anos_esc.csv",
        "escolarizacao",
        pasta,
    )

    ideb_iniciais = ler_indicador(
        "IDEB_INICIAIS.csv",
        "ideb_iniciais",
        pasta,
    )

    ideb_finais = ler_indicador(
        "IDEB_FINAIS.csv",
        "ideb_finais",
        pasta,
    )

    dados = (
        escolarizacao
        .merge(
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

def grafico_comparacao_ideb(dados, municipios_escolhidos):
    """Retorna barras agrupadas dos IDEBs das cidades selecionadas."""
    comparacao = dados.loc[
        dados["municipio"].isin(municipios_escolhidos)
    ].copy()

    # Transforma as duas colunas de IDEB em uma coluna de etapa
    # e outra de nota, para criar as barras agrupadas.
    comparacao_longa = comparacao.melt(
        id_vars="municipio",
        value_vars=["ideb_iniciais", "ideb_finais"],
        var_name="etapa",
        value_name="ideb",
    )

    comparacao_longa["etapa"] = comparacao_longa["etapa"].replace({
        "ideb_iniciais": "Anos iniciais",
        "ideb_finais": "Anos finais",
    })

    fig_comparacao = px.bar(
        comparacao_longa.dropna(subset=["ideb"]),
        x="municipio",
        y="ideb",
        color="etapa",
        barmode="group",
        text_auto=".1f",
        title="IDEB da rede pública — municípios selecionados",
        labels={
            "municipio": "Município",
            "ideb": "IDEB",
            "etapa": "Etapa de ensino",
        },
        color_discrete_map={
            "Anos iniciais": "#2563EB",
            "Anos finais": "#F59E0B",
        },
    )

    fig_comparacao.update_yaxes(range=[0, 10])
    fig_comparacao.update_layout(template="plotly_white")

    return fig_comparacao

def grafico_ranking_escolarizacao(dados, quantidade=20, maiores=True):
    """Retorna ranking de escolarização; empates são limitados à quantidade."""
    if quantidade < 1:
        raise ValueError("A quantidade deve ser positiva.")
    base_ranking = dados.dropna(subset=["escolarizacao"])

    if maiores:
        ranking = base_ranking.nlargest(quantidade, "escolarizacao")
        titulo = f"{quantidade} maiores taxas de escolarização — MG"
    else:
        ranking = base_ranking.nsmallest(quantidade, "escolarizacao")
        titulo = f"{quantidade} menores taxas de escolarização — MG"

    ranking = ranking.sort_values("escolarizacao")

    fig_ranking = px.bar(
        ranking,
        x="escolarizacao",
        y="municipio",
        orientation="h",
        text_auto=".2f",
        title=titulo,
        labels={
            "escolarizacao": "Escolarização de 6 a 14 anos (%)",
            "municipio": "Município",
        },
    )

    fig_ranking.update_traces(
        marker_color="#0891B2",
        hovertemplate="%{y}<br>Escolarização: %{x:.2f}%<extra></extra>",
    )

    fig_ranking.update_layout(
        template="plotly_white",
        height=650,
    )

    fig_ranking.update_xaxes(range=[0, 100])

    return fig_ranking

def grafico_dispersao_ideb(dados):
    """Retorna dispersão dos IDEBs, excluindo pares incompletos."""
    base_dispersao = dados.dropna(
        subset=["ideb_iniciais", "ideb_finais"]
    )

    fig_dispersao = px.scatter(
        base_dispersao,
        x="ideb_iniciais",
        y="ideb_finais",
        hover_name="municipio",
        title="IDEB dos anos iniciais e finais — municípios de MG",
        labels={
            "ideb_iniciais": "IDEB — anos iniciais",
            "ideb_finais": "IDEB — anos finais",
        },
        opacity=0.65,
    )

    fig_dispersao.update_traces(
        marker={
            "size": 8,
            "color": "#7C3AED",
        }
    )

    fig_dispersao.update_layout(template="plotly_white")

    fig_dispersao.update_xaxes(range=[0, 10])
    fig_dispersao.update_yaxes(range=[0, 10])

    return fig_dispersao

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
        "Municípios", dados["municipio"].tolist(),
        default=[m for m in ["Itajubá", "Belo Horizonte", "Pouso Alegre"]
                 if m in dados["municipio"].values],
    )
    if municipios:
        st.plotly_chart(grafico_comparacao_ideb(dados, municipios))
    else:
        st.info("Selecione pelo menos um município.")

    st.subheader("Ranking de escolarização")
    quantidade = st.slider("Quantidade de municípios", 1, len(dados), min(20, len(dados)))
    maiores = st.radio("Exibir", ["Maiores taxas", "Menores taxas"]) == "Maiores taxas"
    st.plotly_chart(grafico_ranking_escolarizacao(dados, quantidade, maiores))
    st.caption("Municípios empatados podem ficar fora do limite selecionado.")

    st.subheader("Relação entre os IDEBs")
    st.plotly_chart(grafico_dispersao_ideb(dados))
    st.caption("Cada ponto é um município; os indicadores não acompanham uma mesma turma.")
    with st.expander("Dados e valores ausentes"):
        st.dataframe(dados)
        st.dataframe(dados.isna().sum().rename("Ausentes").to_frame())


if __name__ == "__main__":
    main()
