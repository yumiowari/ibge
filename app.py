from io import BytesIO
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
import requests
from textwrap import dedent

import economy as eco
from economy import PANORAMA_CSV, PIB_CSV
import educacao as edu
import graficos_mortalidade as gm
import graficos_sus as gs
from population import Population

from utils import compute_zoom_viewbox, load_mg_svg, extract_mg_bboxes, render_zoomed_svg

# ---------------------------------------------------------------------------
# Configuração da página (layout centralizado)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Panorama Municipal",
    page_icon=":material/show_chart:",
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
    return f":material/emoji_events: {mg_str}  •  :material/location_on: {reg_str}"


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
        if "year" in df_panorama.columns:
            return df_panorama, df_pib

    return eco.update_local_cache()


@st.cache_data(show_spinner="Carregando dados de saúde...")
def load_health_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    def _prepare(loader) -> pd.DataFrame:
        try:
            df = loader().copy()
        except FileNotFoundError:
            return pd.DataFrame(columns=["Cidade", "Ano", "city_key", "ano_int"])
        df["city_key"] = df["Cidade"].astype(str).str.strip().str.lower()
        df["ano_int"] = pd.to_numeric(df["Ano"], errors="coerce")
        return df.dropna(subset=["ano_int"]).assign(ano_int=lambda d: d["ano_int"].astype(int))

    return _prepare(gm.carregar_dados_mortalidade), _prepare(gs.carregar_dados_sus)


@st.cache_data(show_spinner="Carregando dados de educação...")
def load_education_data() -> pd.DataFrame:
    empty_cols = ["municipio", "escolarizacao", "ideb_iniciais", "ideb_finais", "city_key"]
    try:
        df = edu.carregar_dados().copy()
    except (OSError, ValueError, pd.errors.ParserError):
        return pd.DataFrame(columns=empty_cols)

    df["city_key"] = df["municipio"].astype(str).str.strip().str.lower()
    return df


@st.cache_resource(show_spinner="Carregando dados populacionais...")
def get_population_service() -> Population:
    return Population()


pop = get_population_service()


@st.cache_data(show_spinner="Carregando dados econômicos...")
def get_pib_chart_png(
    _df_pib: pd.DataFrame,
    municipality: str,
    final_year: int,
    period_years: int | None,
    include_mg_median: bool,
    include_region_median: bool,
) -> bytes | None:
    return eco.plot_pib_per_capita(
        _df_pib,
        municipality=municipality,
        final_year=final_year,
        period_years=period_years,
        include_mg_median=include_mg_median,
        include_region_median=include_region_median,
        output_base_path=None,  # não grava arquivo em disco
    )


@st.cache_data(show_spinner="Gerando gráfico de saúde...")
def get_health_chart_png(chart_kind: str, municipality: str) -> bytes | None:
    try:
        if chart_kind == "mortalidade":
            fig = gm.infant_mortality_per_city(municipality)
        else:
            fig = gs.sus_establishments_per_city(municipality)
    except (FileNotFoundError, ValueError):
        return None

    buf = BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=150)
    plt.close(fig)
    return buf.getvalue()


def get_health_indicator_snapshot(
    df_metric: pd.DataFrame,
    value_col: str,
    municipality: str,
    year: int,
    region_map: dict[str, str],
    region_name: str,
    ascending: bool = False,
) -> dict:
    empty = {
        "value": None,
        "year": None,
        "rank_mg": None,
        "total_mg": 0,
        "rank_region": None,
        "total_region": 0,
    }
    if df_metric.empty or value_col not in df_metric.columns:
        return empty

    city_key = municipality.strip().lower()
    city_df = df_metric[
        (df_metric["city_key"] == city_key) & (df_metric["ano_int"] <= year)
    ]
    if city_df.empty:
        return empty

    latest_row = city_df.sort_values("ano_int").iloc[-1]
    ref_year = int(latest_row["ano_int"])
    val = float(latest_row[value_col])

    # Filtra o mesmo ano de referência apenas para municípios de MG presentes no panorama
    year_df = (
        df_metric[
            (df_metric["ano_int"] == ref_year)
            & (df_metric["city_key"].isin(region_map))
        ]
        .drop_duplicates(subset=["city_key"], keep="last")
        .copy()
    )

    if year_df.empty:
        return {
            "value": val,
            "year": ref_year,
            "rank_mg": None,
            "total_mg": 0,
            "rank_region": None,
            "total_region": 0,
        }

    year_df["rank_mg"] = year_df[value_col].rank(ascending=ascending, method="min")
    mg_match = year_df.loc[year_df["city_key"] == city_key, "rank_mg"]
    rank_mg = int(mg_match.iloc[0]) if not mg_match.empty else None
    total_mg_valid = int(year_df["city_key"].nunique())

    year_df["immediate_region"] = year_df["city_key"].map(region_map)
    reg_df = year_df[year_df["immediate_region"] == region_name].copy()
    if not reg_df.empty:
        reg_df["rank_region"] = reg_df[value_col].rank(ascending=ascending, method="min")
        reg_match = reg_df.loc[reg_df["city_key"] == city_key, "rank_region"]
        rank_region = int(reg_match.iloc[0]) if not reg_match.empty else None
        total_region_valid = int(reg_df["city_key"].nunique())
    else:
        rank_region = None
        total_region_valid = 0

    return {
        "value": val,
        "year": ref_year,
        "rank_mg": rank_mg,
        "total_mg": total_mg_valid,
        "rank_region": rank_region,
        "total_region": total_region_valid,
    }


def get_education_indicator_snapshot(
    df_edu: pd.DataFrame,
    value_col: str,
    municipality: str,
    region_map: dict[str, str],
    region_name: str,
    ascending: bool = False,
) -> dict:
    empty = {
        "value": None,
        "rank_mg": None,
        "total_mg": 0,
        "rank_region": None,
        "total_region": 0,
    }
    if df_edu.empty or value_col not in df_edu.columns:
        return empty

    city_key = municipality.strip().lower()
    valid_df = (
        df_edu[df_edu["city_key"].isin(region_map)]
        .dropna(subset=[value_col])
        .drop_duplicates(subset=["city_key"], keep="last")
        .copy()
    )
    city_match = valid_df.loc[valid_df["city_key"] == city_key]
    if city_match.empty:
        return empty

    val = float(city_match[value_col].iloc[0])

    valid_df["rank_mg"] = valid_df[value_col].rank(ascending=ascending, method="min")
    rank_mg = int(valid_df.loc[valid_df["city_key"] == city_key, "rank_mg"].iloc[0])
    total_mg_valid = int(valid_df["city_key"].nunique())

    valid_df["immediate_region"] = valid_df["city_key"].map(region_map)
    reg_df = valid_df[valid_df["immediate_region"] == region_name].copy()
    if not reg_df.empty:
        reg_df["rank_region"] = reg_df[value_col].rank(ascending=ascending, method="min")
        reg_match = reg_df.loc[reg_df["city_key"] == city_key, "rank_region"]
        rank_region = int(reg_match.iloc[0]) if not reg_match.empty else None
        total_region_valid = int(reg_df["city_key"].nunique())
    else:
        rank_region = None
        total_region_valid = 0

    return {
        "value": val,
        "rank_mg": rank_mg,
        "total_mg": total_mg_valid,
        "rank_region": rank_region,
        "total_region": total_region_valid,
    }


def render_indicator_card(
    title: str,
    formatted_value: str,
    year_val=None,
    rank_mg=None,
    total_mg: int = 0,
    rank_region=None,
    total_region: int = 0,
    region_name: str = "",
    help_text: str | None = None,
    show_rank: bool = True,
    show_year: bool = True,
) -> None:
    label = f"{title} ({fmt_year(year_val)})" if show_year else title
    with st.container(border=True):
        st.metric(
            label=label,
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
    if st.button("Atualizar dados do IBGE", icon=":material/sync:", use_container_width=True):
        with st.spinner("Consultando API do IBGE..."):
            eco.update_local_cache()
            pop.update_local_cache()
        load_data.clear()
        load_health_data.clear()
        load_education_data.clear()
        get_pib_chart_png.clear()
        get_health_chart_png.clear()
        get_population_service.clear()
        gm.carregar_dados_mortalidade.cache_clear()
        gs.carregar_dados_sus.cache_clear()
        st.success("Dados atualizados!")
        st.rerun()

# ---------------------------------------------------------------------------
# Cabeçalho e seletor pesquisável de municípios e anos
# ---------------------------------------------------------------------------
df_panorama, df_pib = load_data()
df_mortalidade, df_sus = load_health_data()
df_edu = load_education_data()

st.header("Panorama Municipal")
st.subheader("Um Recorte de Minas Gerais")
st.caption("Dados oficiais do IBGE [:material/open_in_new:](https://cidades.ibge.gov.br/brasil/mg/itajuba/panorama).")

municipalities = sorted(df_panorama["municipality"].dropna().unique().tolist())
default_index = municipalities.index("Itajubá") if "Itajubá" in municipalities else 0

col_city, col_year = st.columns([3, 1])

with col_city:
    selected_city = st.selectbox(
        label="Selecionar Município",
        options=municipalities,
        index=default_index,
        placeholder="Digite o nome da cidade...",
    )

with col_year:
    year = st.selectbox(
        label="Ano de Referência",
        options=list(range(2026, 1969, -1)),
        index=0,  # 2026
    )

# Extrai metadados do município selecionado e contagens para o ranking
row = df_panorama.loc[df_panorama["municipality"] == selected_city].iloc[0]
region_name = row.get("immediate_region") or "Região Imediata"

total_mg = df_panorama["cod_ibge_6"].nunique()
total_region = df_panorama.loc[
    df_panorama["immediate_region"] == region_name, "cod_ibge_6"
].nunique()

# Mapa município (normalizado) -> Região Geográfica Imediata para rankings auxiliares
region_map = (
    df_panorama.dropna(subset=["municipality"])
    .drop_duplicates(subset=["municipality"])
    .assign(city_key=lambda d: d["municipality"].astype(str).str.strip().str.lower())
    .set_index("city_key")["immediate_region"]
    .to_dict()
)

cod_ibge = str(int(row["cod_ibge_7"]))

region_codes = (
    df_panorama.loc[df_panorama["immediate_region"] == region_name, "cod_ibge_7"]
    .dropna()
    .astype(int)
    .astype(str)
    .tolist()
)
region_rule = (
    ", ".join(f'path[id="{c}"]' for c in region_codes)
    + " { fill: #FCA5A5 !important; }"
    if region_codes
    else ""
)

cod_ibge = str(int(row["cod_ibge_7"]))

region_codes = (
    df_panorama.loc[df_panorama["immediate_region"] == region_name, "cod_ibge_7"]
    .dropna()
    .astype(int)
    .astype(str)
    .tolist()
)
region_rule = (
    ", ".join(f'path[id="{c}"]' for c in region_codes)
    + " { fill: #FCA5A5 !important; }"
    if region_codes
    else ""
)

st.markdown(
    f"### {selected_city}\n\n"
    f"**Região Geográfica Imediata:** {region_name} ({total_region} municípios)\n\n"
    f"**Código IBGE:** `{cod_ibge}`"
)

try:
    mg_svg = load_mg_svg()
    mg_bboxes = extract_mg_bboxes(mg_svg)

    # Foca na Região Imediata mantendo os municípios vizinhos de MG visíveis ao redor
    zoom_vb = compute_zoom_viewbox(
        mg_bboxes,
        target_codes=region_codes or [cod_ibge],
        padding=0.45,
        aspect_ratio=1.8,
    )

    css_mg = f"""
        path {{
            fill: #E5E7EB !important;
            stroke: #FFFFFF !important;
            stroke-width: 0.9px !important;
            vector-effect: non-scaling-stroke;
        }}
        {region_rule}
        path[id="{cod_ibge}"] {{
            fill: #DC2626 !important;
            stroke: #7F1D1D !important;
            stroke-width: 1.8px !important;
            vector-effect: non-scaling-stroke;
        }}
    """
    render_zoomed_svg(mg_svg, css_mg, viewbox=zoom_vb, max_width=720)
except requests.RequestException:
    st.caption("Mapa de MG indisponível no momento.")

st.divider()

# ---------------------------------------------------------------------------
# Menu principal com abas expansíveis (accordion)
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# População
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
    f"**População** — População total ({fmt_year(year)}): "
    f"**{fmt_int(pop_val)}** — "
    f"{int(pop_rank_mg)}º em MG — {int(pop_rank_reg)}º na região"
    if pd.notna(pop_rank_mg) and pd.notna(pop_rank_reg)
    else f"**População** — População total ({fmt_year(year)}): **{fmt_int(pop_val)}**"
)

with st.expander(populacao_header, expanded=False, icon=":material/groups:"):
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
            formatted_value=fmt_decimal(density_val, 2, " hab./km²"),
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
            label="Selecione o Gráfico",
            options=["População", "Densidade Demográfica", "Pirâmide Etária"],
            index=0,
            key="pop_plot_type",
        )

    num_years = 10
    with col_span:
        if plot_type != "Pirâmide Etária":
            span_options = list(range(1, 57))
            num_years = st.selectbox(
                label="Período (anos)",
                options=span_options,
                index=span_options.index(10),
                format_func=lambda n: "Último ano" if n == 1 else f"Últimos {n} anos",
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
            label="Baixar Gráfico (PNG)",
            icon=":material/download:",
            data=png_data,
            file_name=file_name,
            mime="image/png",
            key="download_pop_chart",
        )
    else:
        st.info(f"Gráfico indisponível para {selected_city}.")

# ---------------------------------------------------------------------------
# Economia
# ---------------------------------------------------------------------------
eco_data = eco.get_municipality_economy_snapshot(
    df_panorama,
    municipality=selected_city,
    year=year,
    exact_year=False,  # troque para True se quiser exibir N/D quando não houver pesquisa no ano exato
)

pib_val = eco_data.get("pib_per_capita")
pib_year = eco_data.get("pib_per_capita_year")
pib_rank_mg = eco_data.get("pib_per_capita_rank_mg")
pib_rank_reg = eco_data.get("pib_per_capita_rank_region")

# Título da aba exibe o eixo + dado principal (PIB per capita até o ano selecionado)
economia_header = (
    f"**Economia** — PIB per capita ({fmt_year(pib_year)}): "
    f"**{fmt_brl(pib_val)}** — "
    f"{int(pib_rank_mg)}º em MG — {int(pib_rank_reg)}º na região"
    if pd.notna(pib_rank_mg) and pd.notna(pib_rank_reg)
    else f"**Economia** — PIB per capita ({fmt_year(pib_year)}): **{fmt_brl(pib_val)}**"
)

with st.expander(economia_header, expanded=False, icon=":material/payments:"):
    st.caption(
        f"Exibindo os dados oficiais mais recentes disponíveis até **{year}**. \n\n"
        "O ano de referência de cada indicador aparece entre parênteses."
    )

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
            formatted_value=fmt_int(eco_data.get("pessoal_ocupado_formal")),
            year_val=eco_data.get("pessoal_ocupado_formal_year"),
            rank_mg=eco_data.get("pessoal_ocupado_formal_rank_mg"),
            total_mg=total_mg,
            rank_region=eco_data.get("pessoal_ocupado_formal_rank_region"),
            total_region=total_region,
            region_name=region_name,
            help_text="Total de pessoas ocupadas em empresas e organizações formais (CEMPRE/IBGE).",
        )

    with col2:
        render_indicator_card(
            title="Salário médio mensal",
            formatted_value=fmt_decimal(eco_data.get("salario_medio_mensal_sm"), 1, " SM"),
            year_val=eco_data.get("salario_medio_mensal_sm_year"),
            rank_mg=eco_data.get("salario_medio_mensal_sm_rank_mg"),
            total_mg=total_mg,
            rank_region=eco_data.get("salario_medio_mensal_sm_rank_region"),
            total_region=total_region,
            region_name=region_name,
            help_text="Salário médio mensal dos trabalhadores formais em salários mínimos (SM).",
        )

        render_indicator_card(
            title="Rendimento até meio salário mínimo",
            formatted_value=fmt_decimal(eco_data.get("perc_pop_rendimento_ate_meio_sm"), 1, "%"),
            year_val=eco_data.get("perc_pop_rendimento_ate_meio_sm_year"),
            rank_mg=eco_data.get("perc_pop_rendimento_ate_meio_sm_rank_mg"),
            total_mg=total_mg,
            rank_region=eco_data.get("perc_pop_rendimento_ate_meio_sm_rank_region"),
            total_region=total_region,
            region_name=region_name,
            help_text="Percentual da população com rendimento nominal mensal per capita de até meio salário mínimo.",
        )

    # Exibe IDHM automaticamente caso exista dado válido até o ano selecionado
    if pd.notna(eco_data.get("idhm")):
        render_indicator_card(
            title="IDHM",
            formatted_value=fmt_decimal(eco_data.get("idhm"), 3),
            year_val=eco_data.get("idhm_year"),
            rank_mg=eco_data.get("idhm_rank_mg"),
            total_mg=total_mg,
            rank_region=eco_data.get("idhm_rank_region"),
            total_region=total_region,
            region_name=region_name,
            help_text="Índice de Desenvolvimento Humano Municipal.",
        )

    st.divider()

    # Gráfico PNG do histórico do PIB per capita com seletor de todos os anos disponíveis
    city_pib_years = df_pib.loc[
        (df_pib["municipality"] == selected_city) & (df_pib["year"] <= year),
        "year",
    ].dropna()

    col_buffer, col_period = st.columns([2, 1])

    selected_period_years = None
    if not city_pib_years.empty:
        min_pib_year = int(city_pib_years.min())
        max_pib_year = int(city_pib_years.max())
        max_span = max(1, max_pib_year - min_pib_year)
        period_options = list(range(1, max_span + 1))

        if (
            "economy_pib_period" in st.session_state
            and st.session_state["economy_pib_period"] not in period_options
        ):
            del st.session_state["economy_pib_period"]

        default_period_idx = (
            period_options.index(10)
            if 10 in period_options
            else len(period_options) - 1
        )

        with col_period:
            selected_period_years = st.selectbox(
                label="Período (anos)",
                options=period_options,
                index=default_period_idx,
                format_func=lambda n: "Último ano" if n == 1 else f"Últimos {n} anos",
                key="economy_pib_period",
            )

        png_bytes = get_pib_chart_png(
            df_pib,
            municipality=selected_city,
            final_year=year,
            period_years=selected_period_years,
            include_mg_median=show_mg_median,
            include_region_median=show_region_median,
        )
    else:
        png_bytes = None

    if png_bytes:
        st.image(png_bytes, use_container_width=True)
        st.download_button(
            label="Baixar Gráfico (PNG)",
            icon=":material/download:",
            data=png_bytes,
            file_name=f"pib_per_capita_{selected_city}_{year}_ultimos_{selected_period_years}_anos.png",
            mime="image/png",
            key="download_pib_chart",
        )
    else:
        st.info(
            f"Série histórica do PIB per capita indisponível para {selected_city} até {year}."
        )

# ---------------------------------------------------------------------------
# Saúde
# ---------------------------------------------------------------------------
mort_snap = get_health_indicator_snapshot(
    df_mortalidade,
    value_col="Taxa",
    municipality=selected_city,
    year=year,
    region_map=region_map,
    region_name=region_name,
    ascending=False,  # padrão IBGE Cidades (1º = maior taxa); mude para True para 1º = menor taxa
)

sus_snap = get_health_indicator_snapshot(
    df_sus,
    value_col="Quantidade",
    municipality=selected_city,
    year=year,
    region_map=region_map,
    region_name=region_name,
    ascending=False,
)

mort_val = mort_snap["value"]
mort_year = mort_snap["year"]
mort_rank_mg = mort_snap["rank_mg"]
mort_rank_reg = mort_snap["rank_region"]

saude_header = (
    f"**Saúde** — Mortalidade infantil ({fmt_year(mort_year)}): "
    f"**{fmt_decimal(mort_val, 2, '‰')}** — "
    f"{int(mort_rank_mg)}º em MG — {int(mort_rank_reg)}º na região"
    if pd.notna(mort_rank_mg) and pd.notna(mort_rank_reg)
    else f"**Saúde** — Mortalidade infantil ({fmt_year(mort_year)}): **{fmt_decimal(mort_val, 2, '‰')}**"
)

with st.expander(saude_header, expanded=False, icon=":material/health_and_safety:"):
    st.caption(
        f"Exibindo os dados oficiais mais recentes disponíveis até **{year}**. \n\n"
        "O ano de referência de cada indicador aparece entre parênteses."
    )

    col1, col2 = st.columns(2)

    with col1:
        render_indicator_card(
            title="Taxa de mortalidade infantil",
            formatted_value=fmt_decimal(mort_val, 2, "‰"),
            year_val=mort_year,
            rank_mg=mort_rank_mg,
            total_mg=mort_snap["total_mg"],
            rank_region=mort_rank_reg,
            total_region=mort_snap["total_region"],
            region_name=region_name,
            help_text=(
                "Óbitos de menores de 1 ano por mil nascidos vivos (IBGE). "
                "Ranking ordenado da maior para a menor taxa, conforme padrão do IBGE Cidades."
            ),
        )

    with col2:
        render_indicator_card(
            title="Estabelecimentos de Saúde do SUS",
            formatted_value=fmt_int(sus_snap["value"]),
            year_val=sus_snap["year"],
            rank_mg=sus_snap["rank_mg"],
            total_mg=sus_snap["total_mg"],
            rank_region=sus_snap["rank_region"],
            total_region=sus_snap["total_region"],
            region_name=region_name,
            help_text="Quantidade de estabelecimentos de saúde vinculados ao Sistema Único de Saúde (IBGE).",
        )

    st.divider()

    health_plot_type = st.selectbox(
        label="Selecione o Gráfico",
        options=[
            "Taxa de Mortalidade Infantil",
            "Estabelecimentos de Saúde do SUS",
        ],
        index=0,
        key="health_plot_type",
    )

    if health_plot_type == "Taxa de Mortalidade Infantil":
        health_png = get_health_chart_png("mortalidade", selected_city)
        health_file_name = f"mortalidade_infantil_{selected_city}.png"
    else:
        health_png = get_health_chart_png("sus", selected_city)
        health_file_name = f"estabelecimentos_sus_{selected_city}.png"

    if health_png is not None:
        st.image(health_png, use_container_width=True)
        st.download_button(
            label="Baixar Gráfico (PNG)",
            icon=":material/download:",
            data=health_png,
            file_name=health_file_name,
            mime="image/png",
            key="download_health_chart",
        )
    else:
        st.info(f"Gráfico de {health_plot_type.lower()} indisponível para {selected_city}.")

# ---------------------------------------------------------------------------
# Educação
# ---------------------------------------------------------------------------
esc_snap = get_education_indicator_snapshot(
    df_edu,
    value_col="escolarizacao",
    municipality=selected_city,
    region_map=region_map,
    region_name=region_name,
    ascending=False,
)

ideb_ini_snap = get_education_indicator_snapshot(
    df_edu,
    value_col="ideb_iniciais",
    municipality=selected_city,
    region_map=region_map,
    region_name=region_name,
    ascending=False,
)

ideb_fin_snap = get_education_indicator_snapshot(
    df_edu,
    value_col="ideb_finais",
    municipality=selected_city,
    region_map=region_map,
    region_name=region_name,
    ascending=False,
)

esc_val = esc_snap["value"]
esc_rank_mg = esc_snap["rank_mg"]
esc_rank_reg = esc_snap["rank_region"]

educacao_header = (
    f"**Educação** — Escolarização (6 a 14 anos): "
    f"**{fmt_decimal(esc_val, 2, '%')}** — "
    f"{int(esc_rank_mg)}º em MG — {int(esc_rank_reg)}º na região"
    if pd.notna(esc_rank_mg) and pd.notna(esc_rank_reg)
    else f"**Educação** — Escolarização (6 a 14 anos): **{fmt_decimal(esc_val, 2, '%')}**"
)

with st.expander(educacao_header, expanded=False, icon=":material/school:"):
    st.caption(
        "Fonte: IBGE Cidades. Os arquivos CSV de educação não informam o ano de referência, "
        "portanto estes indicadores não variam conforme o ano selecionado acima."
    )

    render_indicator_card(
        title="Taxa de escolarização de 6 a 14 anos",
        formatted_value=fmt_decimal(esc_val, 2, "%"),
        rank_mg=esc_rank_mg,
        total_mg=esc_snap["total_mg"],
        rank_region=esc_rank_reg,
        total_region=esc_snap["total_region"],
        region_name=region_name,
        help_text="Percentual da população de 6 a 14 anos que frequenta a escola (IBGE).",
        show_year=False,
    )

    col1, col2 = st.columns(2)

    with col1:
        render_indicator_card(
            title="IDEB — Anos iniciais",
            formatted_value=fmt_decimal(ideb_ini_snap["value"], 1),
            rank_mg=ideb_ini_snap["rank_mg"],
            total_mg=ideb_ini_snap["total_mg"],
            rank_region=ideb_ini_snap["rank_region"],
            total_region=ideb_ini_snap["total_region"],
            region_name=region_name,
            help_text="Índice de Desenvolvimento da Educação Básica — anos iniciais do ensino fundamental (rede pública).",
            show_year=False,
        )

    with col2:
        render_indicator_card(
            title="IDEB — Anos finais",
            formatted_value=fmt_decimal(ideb_fin_snap["value"], 1),
            rank_mg=ideb_fin_snap["rank_mg"],
            total_mg=ideb_fin_snap["total_mg"],
            rank_region=ideb_fin_snap["rank_region"],
            total_region=ideb_fin_snap["total_region"],
            region_name=region_name,
            help_text="Índice de Desenvolvimento da Educação Básica — anos finais do ensino fundamental (rede pública).",
            show_year=False,
        )

    st.divider()

    if df_edu.empty:
        st.info(
            "Dados de educação indisponíveis. Verifique se `anos_esc.csv`, "
            "`IDEB_INICIAIS.csv` e `IDEB_FINAIS.csv` estão na pasta de `educacao.py`."
        )
    else:
        edu_plot_type = st.selectbox(
            label="Selecione o Gráfico",
            options=[
                "Comparação do IDEB",
                "Ranking de Escolarização",
                "Relação entre os IDEBs",
            ],
            index=0,
            key="edu_plot_type",
        )

        if edu_plot_type == "Comparação do IDEB":
            edu_cities = df_edu["municipio"].dropna().tolist()
            city_key = selected_city.strip().lower()
            matched_city = df_edu.loc[df_edu["city_key"] == city_key, "municipio"]

            default_cities: list[str] = []
            if not matched_city.empty:
                default_cities.append(matched_city.iloc[0])
            for ref_city in ["Belo Horizonte", "Pouso Alegre", "Itajubá"]:
                if ref_city in edu_cities and ref_city not in default_cities and len(default_cities) < 3:
                    default_cities.append(ref_city)

            municipios_escolhidos = st.multiselect(
                label="Municípios para comparar",
                options=edu_cities,
                default=default_cities,
                key=f"edu_ideb_cities_{selected_city}",
            )

            if not municipios_escolhidos:
                st.info("Selecione pelo menos um município para comparar.")
            else:
                sub_ideb = df_edu.loc[df_edu["municipio"].isin(municipios_escolhidos)]
                if sub_ideb[["ideb_iniciais", "ideb_finais"]].notna().any().any():
                    fig_edu = edu.grafico_comparacao_ideb(df_edu, municipios_escolhidos)
                    st.plotly_chart(fig_edu, use_container_width=True)
                else:
                    st.info("Dados de IDEB indisponíveis para os municípios selecionados.")

        elif edu_plot_type == "Ranking de Escolarização":
            max_valid = int(df_edu["escolarizacao"].notna().sum())
            if max_valid == 0:
                st.info("Dados de escolarização indisponíveis.")
            else:
                col_qty, col_order = st.columns([2, 1])
                with col_qty:
                    if max_valid > 1:
                        quantidade = st.slider(
                            label="Quantidade de municípios",
                            min_value=1,
                            max_value=max_valid,
                            value=min(20, max_valid),
                            key="edu_rank_qty",
                        )
                    else:
                        quantidade = 1
                with col_order:
                    maiores = (
                        st.radio(
                            label="Exibir",
                            options=["Maiores taxas", "Menores taxas"],
                            key="edu_rank_order",
                        )
                        == "Maiores taxas"
                    )

                fig_edu = edu.grafico_ranking_escolarizacao(df_edu, quantidade, maiores)
                st.plotly_chart(fig_edu, use_container_width=True)
                st.caption("Municípios empatados podem ficar fora do limite selecionado.")

        else:
            base_disp = df_edu.dropna(subset=["ideb_iniciais", "ideb_finais"])
            if base_disp.empty:
                st.info("Dados insuficientes para gerar a dispersão dos IDEBs.")
            else:
                fig_edu = edu.grafico_dispersao_ideb(df_edu)

                # Destaca o município selecionado sobre os demais pontos de MG
                city_disp = base_disp.loc[base_disp["city_key"] == selected_city.strip().lower()]
                if not city_disp.empty:
                    fig_edu.add_scatter(
                        x=city_disp["ideb_iniciais"],
                        y=city_disp["ideb_finais"],
                        mode="markers",
                        name=selected_city,
                        text=city_disp["municipio"],
                        hovertemplate=(
                            "<b>%{text}</b><br>"
                            "IDEB — anos iniciais: %{x:.1f}<br>"
                            "IDEB — anos finais: %{y:.1f}<extra></extra>"
                        ),
                        marker={"size": 12, "color": "#EF4444", "line": {"width": 2, "color": "white"}},
                    )

                st.plotly_chart(fig_edu, use_container_width=True)
                st.caption("Cada ponto é um município; os indicadores não acompanham uma mesma turma.")

# ---------------------------------------------------------------------------
# About
# ---------------------------------------------------------------------------

with st.expander("Sobre o Projeto", expanded=False):
    st.markdown(
        dedent(
            """
            Este painel foi desenvolvido na disciplina **PCO114 – Visualização de Informação** da Universidade Federal de Itajubá (UNIFEI), como parte da **Atividade 5 (Visualização Exploratória e Storytelling)**.

            * **Equipe:** Gustavo Renó Corrêa (2026100425), Julia Barcellos Paiva (2022010393), Rafael Renó Corrêa (2026100372) e Vítor Ramos de Carvalho (2026100336)
            * **Solução original:** [IBGE Cidades](https://cidades.ibge.gov.br/)

            ---

            ### Análise Crítica da Solução Original

            O portal IBGE Cidades atende gestores públicos que utilizam dados censitários e indicadores socioeconômicos para planejar e avaliar políticas públicas — recorte que, neste redesign, foi direcionado especificamente aos **gestores públicos municipais**.

            Visualmente, o painel original aplica bem princípios de Gestalt e hierarquia visual: proximidade e região comum organizam os indicadores à esquerda e separam o mapa à direita, a continuidade orienta as escalas de ranking, o contraste em laranja destaca a posição do município e a tipografia valoriza os números principais. Contudo, a análise de usabilidade e de tarefas revelou três oportunidades centrais de melhoria:

            1. **Foco intermunicipal pouco relevante:** o mapa estadual que compara todos os municípios ocupa espaço prioritário, mas traz pouco valor prático para decisões internas do gestor local.
            2. **Ausência de comparação histórica e atrito na navegação:** o painel não permite acompanhar a evolução dos indicadores em relação a anos anteriores — informação essencial para avaliar políticas públicas — e impõe atrito excessivo para alternar entre municípios.
            3. **Storytelling pouco explorado:** falta uma condução *Drill-Down* mais clara para levar o usuário de um panorama sintético ao detalhamento temático sob demanda.

            ---

            ### Decisões de Redesign

            Com base nesse diagnóstico, a nova versão preserva o caráter exploratório da ferramenta e reorganiza a experiência em torno das decisões do gestor municipal:

            * **Séries temporais no lugar do mapa:** o mapa comparativo foi substituído por gráficos de linha, barras agrupadas e pirâmide etária distribuídos em seis eixos temáticos (*População, Economia, Educação, Trabalho e Renda, Saúde e Meio Ambiente*), priorizando a trajetória histórica do próprio município.
            * **Interatividade sem atrito:** seletores fixos de **Estado** e **Município** no topo do painel permitem alternar rapidamente a localidade sem perder o contexto visual.
            * **Percepção visual e design limpo:** mantiveram-se os agrupamentos por proximidade e região comum em cartões e painéis. Os gráficos seguem o princípio de maximização da razão dados-tinta, eliminando grades desnecessárias e elementos redundantes para facilitar a leitura.

            ---

            ### Storytelling e Exploração de Dados

            A estrutura de storytelling adota a metodologia **Drill-Down** (*visão geral primeiro, detalhes sob demanda*). No topo, quatro cartões executivos (*População, PIB per Capita, Salário Médio* e *Escolarização*) mostram uma estatística principal sobre o tema. A partir desse panorama, o usuário escolhe livremente qual dimensão aprofundar nas abas temáticas, contando ainda com notas contextuais (como em *Educação* e *Saúde*) que esclarecem as métricas e orientam a investigação sem restringi-la a uma narrativa única.
            """
        )
    )