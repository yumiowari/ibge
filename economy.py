import time
import pandas as pd
import plotly.graph_objects as go
import requests

INDICATORS = {
    "29765": "salario_medio_mensal_sm",
    "29763": "pessoal_ocupado_formal",
    "60037": "perc_pop_rendimento_ate_meio_sm",
    "47001": "pib_per_capita",
    "30255": "idhm",
}

IBGE_LOCALIDADES = "https://servicodados.ibge.gov.br/api/v1/localidades"
IBGE_PESQUISAS = "https://servicodados.ibge.gov.br/api/v1/pesquisas"

PIB_PER_CAPITA_ID = "47001"
PANORAMA_CSV = "panorama_economia.csv"
PIB_CSV = "pib_per_capita.csv"


def retrieve_municipalities() -> pd.DataFrame:
    url = f"{IBGE_LOCALIDADES}/estados/31/municipios"
    res = requests.get(url, timeout=30)
    res.raise_for_status()

    reg = []
    for m in res.json():
        cod_7 = str(m["id"])
        region = m.get("regiao-imediata") or {}
        reg.append(
            {
                "cod_ibge_7": cod_7,
                "cod_ibge_6": cod_7[:6],
                "municipality": m["nome"],
                "immediate_region": region.get("nome"),
            }
        )
    return pd.DataFrame(reg)


def parse_ibge_value(v):
    if v is None:
        return None
    text = str(v).strip()
    try:
        return float(text.replace(",", "."))
    except ValueError:
        return None


def fetch_indicators_batch(
    codes_6: list[str], ids_indicators: list[str], batch_size: int = 80
) -> tuple[pd.DataFrame, pd.DataFrame]:
    ids_str = "|".join(ids_indicators)
    lines = []
    pib_lines = []

    for i in range(0, len(codes_6), batch_size):
        batch = codes_6[i : i + batch_size]
        batch_str = "|".join(batch)
        url = f"{IBGE_PESQUISAS}/indicadores/{ids_str}/resultados/{batch_str}"

        res = requests.get(url, timeout=60)
        res.raise_for_status()
        data = res.json()

        for ind_block in data:
            ind_id = str(ind_block["id"])
            col_name = INDICATORS.get(ind_id, f"ind_{ind_id}")

            for item in ind_block.get("res", []):
                cod_6 = str(item["localidade"])
                series = item.get("res", {})
                if not isinstance(series, dict):
                    continue

                # Armazena toda a série histórica de todos os indicadores
                for year_str, raw_val in series.items():
                    val = parse_ibge_value(raw_val)
                    if val is not None and str(year_str).isdigit():
                        year_int = int(year_str)
                        lines.append(
                            {
                                "cod_ibge_6": cod_6,
                                "year": year_int,
                                "indicator": col_name,
                                "value": val,
                            }
                        )

                        if ind_id == PIB_PER_CAPITA_ID:
                            pib_lines.append(
                                {
                                    "cod_ibge_6": cod_6,
                                    "year": year_int,
                                    "pib_per_capita": val,
                                }
                            )

        time.sleep(0.1)  # pausa (.1s) para evitar DoS

    return pd.DataFrame(lines), pd.DataFrame(pib_lines)


def bootstrap_panorama() -> tuple[pd.DataFrame, pd.DataFrame]:
    df_mun = retrieve_municipalities()
    df_all, df_pib = fetch_indicators_batch(
        codes_6=df_mun["cod_ibge_6"].tolist(),
        ids_indicators=list(INDICATORS.keys()),
    )

    df_values = (
        df_all.pivot_table(
            index=["cod_ibge_6", "year"],
            columns="indicator",
            values="value",
            aggfunc="first",
        )
        .reset_index()
    )
    df_values.columns.name = None

    df_panel = (
        df_mun.merge(df_values, on="cod_ibge_6", how="left")
        .sort_values(["municipality", "year"])
        .reset_index(drop=True)
    )

    df_pib = (
        df_pib.merge(
            df_mun[["cod_ibge_6", "municipality", "immediate_region"]],
            on="cod_ibge_6",
            how="left",
        )
        .sort_values(["municipality", "year"])
        .reset_index(drop=True)
    )

    # Calcula o ranking do município separado por ano
    ASCENDING_INDICATORS = {"perc_pop_rendimento_ate_meio_sm"}

    for col in INDICATORS.values():
        if col in df_panel.columns:
            asc = col in ASCENDING_INDICATORS
            df_panel[f"{col}_rank_mg"] = (
                df_panel.groupby("year")[col]
                .rank(ascending=asc, method="min")
                .astype("Int64")
            )
            df_panel[f"{col}_rank_region"] = (
                df_panel.groupby(["year", "immediate_region"])[col]
                .rank(ascending=asc, method="min")
                .astype("Int64")
            )

    return df_panel, df_pib


def get_municipality_economy_snapshot(
    df_panorama: pd.DataFrame,
    municipality: str,
    year: int,
    exact_year: bool = False,
) -> dict:
    """
    Retorna os indicadores econômicos e rankings de um município para o ano selecionado.
    Quando exact_year=False (padrão), usa o ano mais recente disponível <= year para cada indicador.
    """
    df_city = df_panorama[df_panorama["municipality"] == municipality]
    snapshot: dict = {}

    for col in INDICATORS.values():
        if col not in df_city.columns:
            snapshot[col] = None
            snapshot[f"{col}_year"] = None
            snapshot[f"{col}_rank_mg"] = None
            snapshot[f"{col}_rank_region"] = None
            continue

        if exact_year:
            df_ind = df_city[(df_city["year"] == year) & df_city[col].notna()]
        else:
            df_ind = (
                df_city[(df_city["year"] <= year) & df_city[col].notna()]
                .sort_values("year", ascending=False)
            )

        if not df_ind.empty:
            ref = df_ind.iloc[0]
            snapshot[col] = ref[col]
            snapshot[f"{col}_year"] = int(ref["year"])
            snapshot[f"{col}_rank_mg"] = ref.get(f"{col}_rank_mg")
            snapshot[f"{col}_rank_region"] = ref.get(f"{col}_rank_region")
        else:
            snapshot[col] = None
            snapshot[f"{col}_year"] = None
            snapshot[f"{col}_rank_mg"] = None
            snapshot[f"{col}_rank_region"] = None

    return snapshot

def plot_pib_per_capita(
    df_pib: pd.DataFrame,
    municipality: str,
    final_year: int | None = None,
    period_years: int | None = None,
    include_mg_median: bool = True,
    include_region_median: bool = True,
    output_base_path: str | None = "pib_per_capita",
) -> go.Figure | None:
    df_filtered = df_pib.copy()

    # Limita ao teto selecionado no cabeçalho
    if final_year is not None:
        df_filtered = df_filtered[df_filtered["year"] <= final_year]

    subset = df_filtered[df_filtered["municipality"] == municipality].sort_values("year")
    if subset.empty:
        return None

    # Ancora a janela de período no último ano com dado disponível <= final_year
    effective_final_year = int(subset["year"].max())
    if period_years is not None:
        initial_year = effective_final_year - period_years
        df_filtered = df_filtered[df_filtered["year"] >= initial_year]
        subset = df_filtered[df_filtered["municipality"] == municipality].sort_values("year")
        if subset.empty:
            return None

    start_year = int(subset["year"].min())
    end_year = int(subset["year"].max())

    # Garante que as curvas de mediana cubram exatamente o mesmo intervalo do município
    df_filtered = df_filtered[
        (df_filtered["year"] >= start_year) & (df_filtered["year"] <= end_year)
    ]

    # Calcula a variação percentual ano a ano para exibir no hover
    yoy = subset["pib_per_capita"].pct_change() * 100
    yoy_labels = [
        f" ({val:+.1f}% vs. ano ant.)".replace(".", ",") if pd.notna(val) else ""
        for val in yoy
    ]

    fig = go.Figure()

    # 1) Curva do município
    fig.add_trace(
        go.Scatter(
            x=subset["year"],
            y=subset["pib_per_capita"],
            mode="lines+markers",
            name=municipality,
            line=dict(color="#1f77b4", width=2.5),
            marker=dict(size=7),
            customdata=yoy_labels,
            hovertemplate="R$ %{y:,.2f}%{customdata}<extra></extra>",
        )
    )

    # 2) Curva da mediana da Região Geográfica Imediata
    region_name = subset["immediate_region"].iloc[0]
    if include_region_median and pd.notna(region_name):
        df_region = df_filtered[df_filtered["immediate_region"] == region_name]
        n_region_mun = df_region["cod_ibge_6"].nunique()
        region_median = (
            df_region.groupby("year")["pib_per_capita"]
            .median()
            .reset_index()
        )
        fig.add_trace(
            go.Scatter(
                x=region_median["year"],
                y=region_median["pib_per_capita"],
                mode="lines",
                name=f"Mediana Região {region_name} ({n_region_mun} municípios)",
                line=dict(color="#ff7f0e", width=2, dash="dashdot"),
                hovertemplate="R$ %{y:,.2f}<extra></extra>",
            )
        )

    # 3) Curva da mediana de MG
    if include_mg_median:
        n_municipalities = df_filtered["cod_ibge_6"].nunique()
        mg_median = (
            df_filtered.groupby("year")["pib_per_capita"]
            .median()
            .reset_index()
        )
        fig.add_trace(
            go.Scatter(
                x=mg_median["year"],
                y=mg_median["pib_per_capita"],
                mode="lines",
                name=f"Mediana MG ({n_municipalities} municípios)",
                line=dict(color="#7f7f7f", width=2, dash="dash"),
                hovertemplate="R$ %{y:,.2f}<extra></extra>",
            )
        )

    fig.update_layout(
        title=dict(
            text=f"Evolução Histórica do PIB per capita — {municipality} ({start_year}–{end_year})",
            font=dict(size=16),
        ),
        template="plotly_white",
        hovermode="x unified",
        separators=",.",  # Padrão brasileiro: vírgula decimal, ponto de milhar
        xaxis=dict(
            title="Ano",
            tickformat="d",  # Mantém anos inteiros mesmo com zoom
            dtick=1 if (end_year - start_year) <= 15 else None,
            rangeslider=dict(visible=True, thickness=0.08),
        ),
        yaxis=dict(
            title="PIB per capita (R$)",
            tickprefix="R$ ",
            tickformat=",.0f",
            gridcolor="rgba(0,0,0,0.08)",
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
        ),
        margin=dict(l=60, r=20, t=90, b=40),
        height=520,
    )

    # Salva HTML interativo em disco se um caminho base for informado
    if output_base_path:
        output_path = f"{output_base_path}_{municipality}_{start_year}_{end_year}.html"
        fig.write_html(output_path, include_plotlyjs="cdn")
        print(f"Gráfico interativo salvo em: {output_path}")

    return fig

def update_local_cache() -> tuple[pd.DataFrame, pd.DataFrame]:
    panorama, pib = bootstrap_panorama()
    panorama.to_csv(PANORAMA_CSV, index=False, encoding="utf-8-sig")
    pib.to_csv(PIB_CSV, index=False, encoding="utf-8-sig")
    return panorama, pib


if __name__ == "__main__":
    panorama, pib = update_local_cache()

    with pd.ExcelWriter("panorama_mg_trabalho_economia.xlsx", engine="openpyxl") as writer:
        panorama.to_excel(writer, sheet_name="Panorama", index=False)
        pib.to_excel(writer, sheet_name="PIB_per_capita", index=False)

    print(get_municipality_economy_snapshot(panorama, "Itajubá", year=2026))

    plot_pib_per_capita(
        pib,
        municipality="Itajubá",
        final_year=2026,
        period_years=10,
        include_mg_median=True,
        include_region_median=True,
    )