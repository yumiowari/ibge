from pathlib import Path
import pandas as pd
import streamlit as st
from io import BytesIO
import matplotlib.pyplot as plt

from population import Population
from economy import (
    PANORAMA_CSV,
    PIB_CSV,
    plot_pib_per_capita,
    update_local_cache,
)

# ---------------------------------------------------------------------------
# Configuração da página (layout centralizado)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Panorama Municipal — Minas Gerais",
    page_icon="📊",
    layout="centered",
)


# ---------------------------------------------------------------------------
# Formatação brasileira
# ---------------------------------------------------------------------------
def fmt_brl(value) -> str:
    if pd.isna(value):
        return "N/D"
    return f"R$ {float(value):,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")


def fmt_int(value) -> str:
    if pd.isna(value):
        return "N/D"
    return f"{int(round(float(value))):,}".replace(",", ".")


def fmt_decimal(value, decimals: int = 1, suffix: str = "") -> str:
    if pd.isna(value):
        return "N/D"
    formatted = f"{float(value):,.{decimals}f}".replace(",", "X").replace(".", ",").replace("X", ".")
    return f"{formatted}{suffix}"


def fmt_year(value) -> str:
    if pd.isna(value):
        return "—"
    return str(int(float(value)))


def fmt_rank(rank_mg, total_mg: int, rank_region, total_region: int, region_name: str) -> str:
    mg_str = f"{int(rank_mg)}º/{total_mg} em MG" if pd.notna(rank_mg) else "N/D em MG"
    reg_str = (
        f"{int(rank_region)}º/{total_region} em {region_name}"
        if pd.notna(rank_region)
        else "N/D na região"
    )
    return f"🏆 {mg_str}  •  📍 {reg_str}"


# ---------------------------------------------------------------------------
# Carga de dados e cache
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner="Carregando dados municipais...")
def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    panorama_path = Path(PANORAMA_CSV)
    pib_path = Path(PIB_CSV)

    if panorama_path.exists() and pib_path.exists():
        df_panorama = pd.read_csv(panorama_path, dtype={"cod_ibge_7": str, "cod_ibge_6": str})
        df_pib = pd.read_csv(pib_path, dtype={"cod_ibge_6": str})
        return df_panorama, df_pib

    return update_local_cache()

@st.cache_resource(show_spinner="Carregando dados populacionais...")
def get_population_service() -> Population:
    return Population()


pop = get_population_service()

@st.cache_data(show_spinner="Carregando dados economicos...")
def get_pib_chart_png(
    _df_pib: pd.DataFrame,
    municipality: str,
    include_mg_median: bool,
    include_region_median: bool,
) -> bytes | None:
    return plot_pib_per_capita(
        _df_pib,
        municipality=municipality,
        include_mg_median=include_mg_median,
        include_region_median=include_region_median,
        output_base_path=None,  # não grava arquivo em disco
    )


def render_indicator_card(
    title: str,
    formatted_value: str,
    year_val,
    rank_mg=None,
    total_mg: int = 0,
    rank_region=None,
    total_region: int = 0,
    region_name: str = "",
    help_text: str | None = None,
    show_rank: bool = True,
) -> None:
    with st.container(border=True):
        st.metric(
            label=f"{title} ({fmt_year(year_val)})",
            value=formatted_value,
            help=help_text,
        )
        if show_rank:
            st.caption(fmt_rank(rank_mg, total_mg, rank_region, total_region, region_name))

# ---------------------------------------------------------------------------
# Barra lateral (opções do gráfico e atualização da API)
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Configurações")
    show_region_median = st.checkbox("Mostrar mediana da Região Imediata", value=True)
    show_mg_median = st.checkbox("Mostrar mediana de Minas Gerais", value=True)

    st.divider()
    if st.button("🔄 Atualizar dados da API do IBGE", use_container_width=True):
        with st.spinner("Consultando API do IBGE (pode levar alguns segundos)..."):
            update_local_cache()
        load_data.clear()
        get_pib_chart_png.clear()
        get_population_service.clear()
        st.success("Dados atualizados!")
        st.rerun()

# ---------------------------------------------------------------------------
# Cabeçalho e seletor pesquisável de municípios e anos
# ---------------------------------------------------------------------------
df_panorama, df_pib = load_data()

st.title("Panorama Municipal — Minas Gerais")
st.caption("Dados oficiais via API de Pesquisas e Localidades do IBGE")

municipalities = sorted(df_panorama["municipality"].dropna().unique().tolist())
default_index = municipalities.index("Itajubá") if "Itajubá" in municipalities else 0

col_city, col_year = st.columns([3, 1])

with col_city:
    selected_city = st.selectbox(
        label="Buscar município",
        options=municipalities,
        index=default_index,
        placeholder="Digite o nome da cidade...",
    )

with col_year:
    year = st.selectbox(
        label="Ano",
        options=list(range(2026, 1969, -1)),
        index=0,  # 2026
    )

# Extrai a linha do município selecionado e contagens para o ranking
row = df_panorama.loc[df_panorama["municipality"] == selected_city].iloc[0]
region_name = row.get("immediate_region") or "Região Imediata"

total_mg = df_panorama["cod_ibge_6"].nunique()
total_region = df_panorama.loc[
    df_panorama["immediate_region"] == region_name, "cod_ibge_6"
].nunique()

st.markdown(
    f"### {selected_city}  \n"
    f"**Região Geográfica Imediata:** {region_name} ({total_region} municípios) · "
    f"**Código IBGE:** `{row['cod_ibge_7']}`"
)

st.divider()

# ---------------------------------------------------------------------------
# Aba expansível: População
# ---------------------------------------------------------------------------
pop_val = pop.get_population(selected_city, year)
pop_rank_mg = pop.get_state_rank_population(selected_city, year)
pop_rank_reg = pop.get_local_rank_population(selected_city, year)

density_val = pop.get_density(selected_city, year)
density_rank_mg = pop.get_state_rank_density(selected_city, year)
density_rank_reg = pop.get_local_rank_density(selected_city, year)

indigenous_val = pop.get_indigenous(selected_city, 2022)
quilombola_val = pop.get_quilombola(selected_city, 2022)

populacao_header = (
    f"👥 **População** — População total ({fmt_year(year)}): "
    f"**{fmt_int(pop_val)}**  |  "
    f"{int(pop_rank_mg)}º em MG · {int(pop_rank_reg)}º na região"
    if pd.notna(pop_rank_mg) and pd.notna(pop_rank_reg)
    else f"👥 **População** — População total ({fmt_year(year)}): **{fmt_int(pop_val)}**"
)

with st.expander(populacao_header, expanded=False):
    col1, col2 = st.columns(2)

    with col1:
        render_indicator_card(
            title="População total",
            formatted_value=fmt_int(pop_val),
            year_val=year,
            rank_mg=pop_rank_mg,
            total_mg=total_mg,
            rank_region=pop_rank_reg,
            total_region=total_region,
            region_name=region_name,
            help_text="População residente total do município no ano selecionado (IBGE).",
        )

        render_indicator_card(
            title="População indígena",
            formatted_value=fmt_int(indigenous_val),
            year_val=2022,
            help_text="População autodeclarada indígena residente no município (Censo Demográfico 2022/IBGE).",
            show_rank=False,
        )

    with col2:
        render_indicator_card(
            title="Densidade demográfica",
            formatted_value=fmt_decimal(density_val, 2, " hab/km²"),
            year_val=year,
            rank_mg=density_rank_mg,
            total_mg=total_mg,
            rank_region=density_rank_reg,
            total_region=total_region,
            region_name=region_name,
            help_text="Habitantes por quilômetro quadrado (população dividida pela área territorial).",
        )

        render_indicator_card(
            title="População quilombola",
            formatted_value=fmt_int(quilombola_val),
            year_val=2022,
            help_text="População autodeclarada quilombola residente no município (Censo Demográfico 2022/IBGE).",
            show_rank=False,
        )

    st.divider()

    col_plot, col_span = st.columns([2, 1])

    with col_plot:
        plot_type = st.selectbox(
            label="Selecione o gráfico",
            options=["População", "Densidade Demográfica", "Pirâmide Etária"],
            index=0,
        )

    num_years = 10
    with col_span:
        if plot_type != "Pirâmide Etária":
            span_options = list(range(1, 57))
            num_years = st.selectbox(
                label="Período (anos)",
                options=span_options,
                index=span_options.index(10),
                format_func=lambda n: f"{n} ano" if n == 1 else f"{n} anos",
            )

    if plot_type == "População":
        fig = pop.line_plot(
            variable="population",
            municipality=selected_city,
            initial_year=year - num_years,
            final_year=year,
        )
        file_name = f"populacao_{selected_city}_{year - num_years}_{year}.png"
    elif plot_type == "Densidade Demográfica":
        fig = pop.line_plot(
            variable="density",
            municipality=selected_city,
            initial_year=year - num_years,
            final_year=year,
        )
        file_name = f"densidade_{selected_city}_{year - num_years}_{year}.png"
    else:
        fig = pop.age_pyramid(municipality=selected_city)
        file_name = f"piramide_etaria_{selected_city}.png"

    if fig is not None:
        buf = BytesIO()
        fig.savefig(buf, format="png", bbox_inches="tight", dpi=150)
        plt.close(fig)
        png_data = buf.getvalue()

        st.image(png_data, use_container_width=True)
        st.download_button(
            label="⬇️ Baixar gráfico (PNG)",
            data=png_data,
            file_name=file_name,
            mime="image/png",
            key="download_pop_chart",
        )
    else:
        st.info(f"Gráfico indisponível para {selected_city}.")

# ---------------------------------------------------------------------------
# Menu principal com abas expansíveis (accordion)
# ---------------------------------------------------------------------------
pib_val = row.get("pib_per_capita")
pib_year = row.get("pib_per_capita_year")
pib_rank_mg = row.get("pib_per_capita_rank_mg")
pib_rank_reg = row.get("pib_per_capita_rank_region")

# Título da aba exibe o eixo + dado principal (PIB per capita do último ano)
economia_header = (
    f"💰 **Economia** — PIB per capita ({fmt_year(pib_year)}): "
    f"**{fmt_brl(pib_val)}**  |  "
    f"{int(pib_rank_mg)}º em MG · {int(pib_rank_reg)}º na região"
    if pd.notna(pib_rank_mg) and pd.notna(pib_rank_reg)
    else f"💰 **Economia** — PIB per capita ({fmt_year(pib_year)}): **{fmt_brl(pib_val)}**"
)

with st.expander(economia_header, expanded=False):
    # Grade de indicadores com ranking
    col1, col2 = st.columns(2)

    with col1:
        render_indicator_card(
            title="PIB per capita",
            formatted_value=fmt_brl(pib_val),
            year_val=pib_year,
            rank_mg=pib_rank_mg,
            total_mg=total_mg,
            rank_region=pib_rank_reg,
            total_region=total_region,
            region_name=region_name,
            help_text="Produto Interno Bruto dividido pela população residente (valores nominais).",
        )

        render_indicator_card(
            title="Pessoal ocupado formal",
            formatted_value=fmt_int(row.get("pessoal_ocupado_formal")),
            year_val=row.get("pessoal_ocupado_formal_year"),
            rank_mg=row.get("pessoal_ocupado_formal_rank_mg"),
            total_mg=total_mg,
            rank_region=row.get("pessoal_ocupado_formal_rank_region"),
            total_region=total_region,
            region_name=region_name,
            help_text="Total de pessoas ocupadas em empresas e organizações formais (CEMPRE/IBGE).",
        )

    with col2:
        render_indicator_card(
            title="Salário médio mensal",
            formatted_value=fmt_decimal(row.get("salario_medio_mensal_sm"), 1, " SM"),
            year_val=row.get("salario_medio_mensal_sm_year"),
            rank_mg=row.get("salario_medio_mensal_sm_rank_mg"),
            total_mg=total_mg,
            rank_region=row.get("salario_medio_mensal_sm_rank_region"),
            total_region=total_region,
            region_name=region_name,
            help_text="Salário médio mensal dos trabalhadores formais em salários mínimos.",
        )

        render_indicator_card(
            title="Pop. com rendimento até 1/2 SM",
            formatted_value=fmt_decimal(row.get("perc_pop_rendimento_ate_meio_sm"), 1, "%"),
            year_val=row.get("perc_pop_rendimento_ate_meio_sm_year"),
            rank_mg=row.get("perc_pop_rendimento_ate_meio_sm_rank_mg"),
            total_mg=total_mg,
            rank_region=row.get("perc_pop_rendimento_ate_meio_sm_rank_region"),
            total_region=total_region,
            region_name=region_name,
            help_text="Percentual da população com rendimento nominal mensal per capita de até 1/2 salário mínimo.",
        )

    # Exibe IDHM automaticamente caso a API retorne a coluna com dados válidos
    if "idhm" in df_panorama.columns and pd.notna(row.get("idhm")):
        render_indicator_card(
            title="IDHM",
            formatted_value=fmt_decimal(row.get("idhm"), 3),
            year_val=row.get("idhm_year"),
            rank_mg=row.get("idhm_rank_mg"),
            total_mg=total_mg,
            rank_region=row.get("idhm_rank_region"),
            total_region=total_region,
            region_name=region_name,
            help_text="Índice de Desenvolvimento Humano Municipal.",
        )

    st.divider()

    # Gráfico PNG do histórico do PIB per capita
    st.subheader("Histórico do PIB per capita")
    png_bytes = get_pib_chart_png(
        df_pib,
        municipality=selected_city,
        include_mg_median=show_mg_median,
        include_region_median=show_region_median,
    )

    if png_bytes:
        st.image(png_bytes, use_container_width=True)
        st.download_button(
            label="⬇️ Baixar gráfico (PNG)",
            data=png_bytes,
            file_name=f"pib_per_capita_{selected_city}.png",
            mime="image/png",
        )
    else:
        st.info(f"Série histórica do PIB per capita indisponível para {selected_city}.")


# ---------------------------------------------------------------------------
# Exemplo de escalabilidade para futuras áreas:
# Basta descomentar e conectar os novos módulos (saude.py, educacao.py, etc.)
# ---------------------------------------------------------------------------
# with st.expander("🏥 **Saúde** — Mortalidade infantil: ...", expanded=False):
#     st.write("Indicadores de saúde aqui...")