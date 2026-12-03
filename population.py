import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import requests
import sidrapy as sd
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

POPULATION_CACHE_FILE = Path("population_cache.pkl")


class Population:
    """Fetches and structures annual population, demographic density, Indigenous, Quilombola,
    and age-sex distribution data for municipalities in Minas Gerais,
    prioritizing Census data over population estimates when available."""

    AGE_GROUPS = [
        "0 a 4", "5 a 9", "10 a 14", "15 a 19", "20 a 24",
        "25 a 29", "30 a 34", "35 a 39", "40 a 44", "45 a 49",
        "50 a 54", "55 a 59", "60 a 64", "65 a 69", "70 a 74",
        "75 a 79", "80 a 84", "85 a 89", "90 a 94", "95 a 99",
        "100 ou mais",
    ]

    def __init__(
        self,
        cache_path: str | Path = POPULATION_CACHE_FILE,
        force_refresh: bool = False,
    ):
        self.cache_path = Path(cache_path)
        if not force_refresh and self._load_cache():
            return
        self.update_local_cache()

    def _load_cache(self) -> bool:
        """Loads cached tables from disk if available and valid."""
        if not self.cache_path.exists():
            return False

        try:
            with self.cache_path.open("rb") as f:
                cached = pickle.load(f)

            self.population_table = cached["population_table"]
            self.area_series = cached["area_series"]
            self.indigenous_table = cached["indigenous_table"]
            self.quilombola_table = cached["quilombola_table"]
            self.age_sex_table = cached["age_sex_table"]
            self._rgi_by_municipality = cached["rgi_by_municipality"]
            return True
        except Exception:
            return False

    def _save_cache(self) -> None:
        """Persists structured tables to disk atomically."""
        payload = {
            "population_table": self.population_table,
            "area_series": self.area_series,
            "indigenous_table": self.indigenous_table,
            "quilombola_table": self.quilombola_table,
            "age_sex_table": self.age_sex_table,
            "rgi_by_municipality": self._rgi_by_municipality,
        }
        tmp_path = self.cache_path.with_suffix(self.cache_path.suffix + ".tmp")
        with tmp_path.open("wb") as f:
            pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
        tmp_path.replace(self.cache_path)

    def update_local_cache(self) -> None:
        """Fetches fresh demographic data from SIDRA/IBGE and saves it to disk."""
        self._init_population()
        self._init_area()
        self._init_indigenous()
        self._init_quilombola()
        self._init_age_sex()
        self._init_rgi()
        self._save_cache()

    def _init_population(self):
        # 1. Total Resident Population (Estimates + Censuses)
        # Fetch population estimates (Table 6579, Variable 9324: Resident population estimated)
        df_estimates = self._fetch_sidra_data(
            table_code="6579", variable="9324", value_col="population"
        )

        # Fetch historical Census data 1970-2010 (Table 200, Variable 93: Resident population)
        df_census_hist = self._fetch_sidra_data(
            table_code="200", variable="93", value_col="population"
        )

        # Fetch 2022 Census data (Table 4714, Variable 93: Resident population)
        df_census_2022 = self._fetch_sidra_data(
            table_code="4714", variable="93", value_col="population"
        )

        # Combine census tables
        df_census = pd.concat(
            [df_census_hist, df_census_2022], ignore_index=True
        )
        df_census = df_census.drop_duplicates(
            subset=["year", "municipality"], keep="last"
        )

        # Merge estimates and census, prioritizing census values over estimates
        combined_df = pd.concat([df_estimates, df_census], ignore_index=True)
        combined_df = combined_df.drop_duplicates(
            subset=["year", "municipality"], keep="last"
        )

        # Pivot table: years as rows (index), municipalities as columns
        self.population_table = combined_df.pivot(
            index="year", columns="municipality", values="population"
        ).sort_index()

    def _init_area(self):
        # 2. Territorial Area (2022 Census - Table 4714, Variable 6318: Territorial area in km²)
        df_area = self._fetch_sidra_data(
            table_code="4714",
            variable="6318",
            value_col="area",
            is_float=True,
        )
        self.area_series = df_area.set_index("municipality")["area"]

    def _init_indigenous(self):
        # 3. Total Indigenous Population (inside and outside delimited lands)
        # 2022 Census - Table 9718, Variable 350 (matches IBGE Cidades)
        df_indigenous = self._fetch_sidra_data(
            table_code="9718", variable="350", value_col="indigenous"
        )
        self.indigenous_table = df_indigenous.pivot(
            index="year", columns="municipality", values="indigenous"
        ).sort_index()

    def _init_quilombola(self):
        # 4. Total Quilombola Population (inside and outside delimited territories)
        # 2022 Census - Table 9726, Variable 7083 (matches IBGE Cidades)
        df_quilombola = self._fetch_sidra_data(
            table_code="9726", variable="7083", value_col="quilombola"
        )
        self.quilombola_table = df_quilombola.pivot(
            index="year", columns="municipality", values="quilombola"
        ).sort_index()

    def _init_age_sex(self):
        # 5. Age and Sex Distribution (2022 Census - Table 9514, Variable 93)
        # Note: D1=Territory, D2=Period, D3=Variable, D4=Class 2 (Sex), D5=Class 287 (Age)
        df_age_meta = self._fetch_sidra_data(
            table_code="9514",
            variable="93",
            classifications={"2": "4", "287": "all"},
            value_col="count",
            extra_cols={"D5C": "age_code", "D5N": "age_group"},
            territorial_level="3",
            ibge_territorial_code="31",
        )
        df_age_meta["age_group"] = (
            df_age_meta["age_group"]
            .str.replace(" anos", "", regex=False)
            .str.strip()
        )
        valid_age_codes = (
            df_age_meta.loc[
                df_age_meta["age_group"].isin(self.AGE_GROUPS), "age_code"
            ]
            .drop_duplicates()
            .tolist()
        )
        age_codes_str = ",".join(valid_age_codes)

        # Fetch only the 21 five-year age groups for MG municipalities (853 * 2 * 21 = 35,826 cells)
        df_age_sex = self._fetch_sidra_data(
            table_code="9514",
            variable="93",
            classifications={"2": "4,5", "287": age_codes_str},
            value_col="count",
            extra_cols={"D4N": "sex", "D5N": "age_group"},
        )

        # Normalize age labels ('0 a 4 anos' -> '0 a 4', '100 anos ou mais' -> '100 ou mais')
        df_age_sex["age_group"] = (
            df_age_sex["age_group"]
            .str.replace(" anos", "", regex=False)
            .str.strip()
        )

        # Standardize sex column names
        df_age_sex["sex"] = df_age_sex["sex"].map(
            {"Homens": "male", "Mulheres": "female"}
        )

        # Pivot to MultiIndex (year, municipality, age_group) with columns ['male', 'female']
        self.age_sex_table = (
            df_age_sex.pivot(
                index=["year", "municipality", "age_group"],
                columns="sex",
                values="count",
            )
            .reindex(columns=["male", "female"])
            .sort_index()
        )

    def _init_rgi(self):
        # 6. Cache for Immediate Geographic Regions in Minas Gerais
        self._rgi_by_municipality: dict[str, list[str]] = {}
        self._fetch_rgi()

    def _fetch_rgi(self):
        url = "https://servicodados.ibge.gov.br/api/v1/localidades/estados/31/municipios"
        response = requests.get(url, timeout=30)
        response.raise_for_status()

        rgi_groups: dict[int, list[str]] = {}
        for item in response.json():
            rgi_id = item["regiao-imediata"]["id"]
            mun_name = item["nome"]
            rgi_groups.setdefault(rgi_id, []).append(mun_name)

        self._rgi_by_municipality = {}
        for members in rgi_groups.values():
            for member in members:
                self._rgi_by_municipality[member] = members

    def _fetch_sidra_data(
        self,
        table_code: str,
        variable: str,
        classifications: dict | None = None,
        value_col: str = "population",
        is_float: bool = False,
        extra_cols: dict[str, str] | None = None,
        territorial_level: str = "6",
        ibge_territorial_code: str = "in n3 31",
    ) -> pd.DataFrame:
        """Internal helper method to query SIDRA API."""

        raw_data = sd.get_table(
            table_code=table_code,
            territorial_level=territorial_level,
            ibge_territorial_code=ibge_territorial_code,
            variable=variable,
            period="all",
            classifications=classifications,
            header="n",
        )

        df = pd.DataFrame(raw_data)

        # Standardize column names and data types
        # D1N: Territory name | D2C: Year code | V: Metric value
        rename_map = {"D1N": "municipality", "D2C": "year", "V": value_col}
        if extra_cols:
            rename_map.update(extra_cols)

        df = df.rename(columns=rename_map)

        # Clean municipality name (removes ' - MG' suffix)
        df["municipality"] = df["municipality"].str.replace(
            " - MG", "", regex=False
        )

        # Convert year and metric value to numeric
        df["year"] = pd.to_numeric(df["year"], errors="coerce").astype("Int64")

        numeric_series = pd.to_numeric(df[value_col], errors="coerce")
        if is_float:
            df[value_col] = numeric_series.astype("Float64")
        else:
            df[value_col] = numeric_series.astype("Int64")

        output_cols = ["year", "municipality"]
        if extra_cols:
            output_cols.extend(extra_cols.values())
        output_cols.append(value_col)

        return df[output_cols].dropna(subset=["year"])

    def _get_metric_value(
        self,
        table: pd.DataFrame,
        municipality: str,
        year: int,
        is_float: bool = False,
    ) -> int | float | None:
        """Internal helper to safely retrieve a metric from a pivoted DataFrame."""
        if municipality not in self.population_table.columns:
            raise ValueError(
                f"Municipality '{municipality}' not found in Minas Gerais."
            )
        if municipality not in table.columns or year not in table.index:
            return None

        value = table.at[year, municipality]
        if pd.isna(value):
            return None

        return float(value) if is_float else int(value)

    def get_municipalities(self, prefix: str) -> list[str] | None:
        """Returns a list of all municipalities starting with the string prefix, ignores capitalization."""

        prefix = prefix.lower()
        matches = [
            municipality
            for municipality in self.population_table.columns
            if municipality.lower().startswith(prefix)
        ]
        return matches if matches else None

    def _get_rgi_municipalities(self, municipality: str) -> list[str]:
        """Returns the list of municipalities belonging to the same Immediate Geographic Region."""
        if municipality not in self.population_table.columns:
            raise ValueError(
                f"Municipality '{municipality}' not found in Minas Gerais."
            )

        if not self._rgi_by_municipality:
            self._fetch_rgi()

        if municipality not in self._rgi_by_municipality:
            raise ValueError(
                f"Immediate Geographic Region not found for '{municipality}'."
            )

        return self._rgi_by_municipality[municipality]

    @staticmethod
    def _compute_rank(series: pd.Series, municipality: str) -> int | None:
        """Computes the 1-based descending rank of a municipality within a numeric Series."""
        valid_series = series.dropna()
        if municipality not in valid_series.index:
            return None

        ranks = valid_series.rank(ascending=False, method="min").astype(int)
        return int(ranks.at[municipality])

    def get_population(self, municipality: str, year: int) -> int | None:
        """Returns the total population of a municipality in a given year, or None if unavailable."""
        return self._get_metric_value(
            self.population_table, municipality, year, is_float=False
        )

    def get_state_rank_population(
        self, municipality: str, year: int
    ) -> int | None:
        """Returns the municipality's population rank within Minas Gerais (1 = highest),
        or None if unavailable."""
        if municipality not in self.population_table.columns:
            raise ValueError(
                f"Municipality '{municipality}' not found in Minas Gerais."
            )
        if year not in self.population_table.index:
            return None

        state_series = self.population_table.loc[year]
        return self._compute_rank(state_series, municipality)

    def get_local_rank_population(
        self, municipality: str, year: int
    ) -> int | None:
        """Returns the municipality's population rank within its Immediate Geographic Region (1 = highest),
        or None if unavailable."""
        rgi_municipalities = self._get_rgi_municipalities(municipality)
        if year not in self.population_table.index:
            return None

        local_series = self.population_table.loc[year, rgi_municipalities]
        return self._compute_rank(local_series, municipality)

    def get_density(
        self, municipality: str, year: int
    ) -> float | None:
        """Returns the demographic density (inhabitants/km²) of a municipality in a given year,
        calculated by dividing population by territorial area, or None if unavailable."""
        population = self.get_population(municipality, year)
        if population is None or municipality not in self.area_series.index:
            return None

        area = self.area_series.at[municipality]
        if pd.isna(area) or area == 0:
            return None

        return round(float(population / area), 2)

    def get_state_rank_density(
        self, municipality: str, year: int
    ) -> int | None:
        """Returns the municipality's demographic density rank within Minas Gerais (1 = highest),
        or None if unavailable."""
        if municipality not in self.population_table.columns:
            raise ValueError(
                f"Municipality '{municipality}' not found in Minas Gerais."
            )

        if self.get_density(municipality, year) is None:
            return None

        state_densities = pd.Series(
            {
                m: self.get_density(m, year)
                for m in self.population_table.columns
            },
            dtype="float64",
        )
        return self._compute_rank(state_densities, municipality)

    def get_local_rank_density(
        self, municipality: str, year: int
    ) -> int | None:
        """Returns the municipality's demographic density rank within its Immediate Geographic Region (1 = highest),
        or None if unavailable."""
        rgi_municipalities = self._get_rgi_municipalities(municipality)

        if self.get_density(municipality, year) is None:
            return None

        local_densities = pd.Series(
            {m: self.get_density(m, year) for m in rgi_municipalities},
            dtype="float64",
        )
        return self._compute_rank(local_densities, municipality)

    def get_indigenous(
        self, municipality: str, year: int = 2022
    ) -> int | None:
        """Returns the Indigenous population of a municipality in a given year, or None if unavailable."""
        return self._get_metric_value(
            self.indigenous_table, municipality, year, is_float=False
        )

    def get_quilombola(
        self, municipality: str, year: int = 2022
    ) -> int | None:
        """Returns the Quilombola population of a municipality in a given year, or None if unavailable."""
        return self._get_metric_value(
            self.quilombola_table, municipality, year, is_float=False
        )

    def get_age_pyramid(
        self,
        municipality: str,
        year: int = 2022,
        as_percentage: bool = False,
    ) -> pd.DataFrame | None:
        """Returns a DataFrame indexed by the 21 ordered age groups ('0 a 4' to '100 ou mais')
        with columns ['male', 'female'] for a given municipality and year, or None if unavailable."""
        if municipality not in self.population_table.columns:
            raise ValueError(
                f"Municipality '{municipality}' not found in Minas Gerais."
            )

        if (year, municipality) not in self.age_sex_table.index:
            return None

        # Extract municipality slice and enforce exact pyramid order from '0 a 4' to '100 ou mais'
        # Missing/zero cells (returned as '-' by SIDRA in small municipalities) are filled with 0
        df_pyramid = (
            self.age_sex_table.loc[(year, municipality)]
            .reindex(self.AGE_GROUPS)
            .fillna(0)
            .astype(int)
        )

        if as_percentage:
            total = df_pyramid.values.sum()
            if total == 0:
                return None
            df_pyramid = (df_pyramid / total * 100).round(2)

        return df_pyramid

    def line_plot(
        self,
        variable: str,
        municipality: str,
        initial_year: int,
        final_year: int,
    ) -> Figure:
        """Plots the evolution of a demographic variable for a municipality over a year range.

        Args:
            variable: Metric name ('population' or 'density').
            municipality: Name of the municipality in Minas Gerais.
            initial_year: Start year of the interval (inclusive).
            final_year: End year of the interval (inclusive).

        Returns:
            matplotlib.figure.Figure: The generated line chart figure.
        """
        if initial_year > final_year:
            raise ValueError(
                f"initial_year ({initial_year}) cannot be greater than final_year ({final_year})."
            )

        variable_map = {
            "population": (
                self.get_population,
                "População",
                "Habitantes",
            ),
            "density": (
                self.get_density,
                "Densidade Demográfica",
                "Habitantes / km²",
            ),
        }

        var_key = variable.lower().strip()
        if var_key not in variable_map:
            valid_options = ", ".join(f"'{k}'" for k in variable_map)
            raise ValueError(
                f"Invalid variable '{variable}'. Choose from: {valid_options}."
            )

        getter_func, title_label, y_label = variable_map[var_key]

        # Extract values using the existing getter methods
        years = []
        values = []
        for year in range(initial_year, final_year + 1):
            value = getter_func(municipality=municipality, year=year)
            if value is not None:
                years.append(year)
                values.append(value)

        if not values:
            raise ValueError(
                f"No '{var_key}' data available for {municipality} between {initial_year} and {final_year}."
            )

        # Build the line chart
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(years, values, marker="o", linewidth=2)

        ax.set_title(
            f"{title_label} de {municipality} - MG ({initial_year}–{final_year})",
            fontsize=13,
            pad=12,
        )
        ax.set_xlabel("Ano", fontsize=11)
        ax.set_ylabel(y_label, fontsize=11)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(True, linestyle="--", alpha=0.5)

        fig.tight_layout()
        return fig

    def age_pyramid(
        self,
        municipality: str,
        year: str | int = 2022,
        as_percentage: bool = True,
    ) -> Figure:
        """Plots a demographic age pyramid for a municipality in a given year.

        Args:
            municipality: Name of the municipality in Minas Gerais.
            year: Census year (e.g., '2022' or 2022).
            as_percentage: If True, plots percentages of total population; otherwise plots raw counts.

        Returns:
            matplotlib.figure.Figure: The generated age pyramid figure.
        """
        try:
            year_int = int(year)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid year '{year}'. Expected a numeric year.") from exc

        df_pyramid = self.get_age_pyramid(
            municipality=municipality,
            year=year_int,
            as_percentage=as_percentage,
        )

        if df_pyramid is None:
            raise ValueError(
                f"No age pyramid data available for {municipality} in {year_int}."
            )

        age_labels = df_pyramid.index.tolist()
        y_pos = range(len(age_labels))
        male_vals = -df_pyramid["male"].values
        female_vals = df_pyramid["female"].values

        fig, ax = plt.subplots(figsize=(10, 6.5))

        # Subtle alternating horizontal row bands (IBGE style)
        for i in y_pos:
            if i % 2 == 0:
                ax.axhspan(i - 0.5, i + 0.5, color="#f5f6f8", zorder=0)

        # Horizontal bars: men to the left (negative), women to the right (positive)
        ax.barh(
            y_pos,
            male_vals,
            height=0.68,
            color="#74c6b5",
            label="HOMENS",
            zorder=3,
        )
        ax.barh(
            y_pos,
            female_vals,
            height=0.68,
            color="#1b7898",
            label="MULHERES",
            zorder=3,
        )

        # Center vertical divider line
        ax.axvline(0, color="#666666", linewidth=0.8, zorder=4)

        # Symmetric X-axis limits and positive tick labels on both sides
        max_val = max(df_pyramid["male"].max(), df_pyramid["female"].max())
        x_limit = max_val * 1.15 if max_val > 0 else 1
        ax.set_xlim(-x_limit, x_limit)

        xticks = ax.get_xticks()
        if as_percentage:
            ax.set_xticklabels([f"{abs(x):.1f}%" for x in xticks], fontsize=9, color="#444444")
        else:
            ax.set_xticklabels([f"{int(abs(x)):,}".replace(",", ".") for x in xticks], fontsize=9, color="#444444")

        # Y-axis formatting ('0 a 4' at bottom up to '100 ou mais' at top)
        ax.set_ylim(-0.6, len(age_labels) - 0.4)
        ax.set_yticks(list(y_pos))
        ax.set_yticklabels(age_labels, fontsize=9.5, color="#222222")
        ax.tick_params(axis="y", length=0, pad=8)
        ax.tick_params(axis="x", length=3, color="#cccccc")

        # Clean spines
        for spine in ["top", "right", "left"]:
            ax.spines[spine].set_visible(False)
        ax.spines["bottom"].set_color("#cccccc")

        # Title and bottom legend
        ax.set_title(
            f"Pirâmide Etária - {municipality} (MG) - {year_int}",
            loc="left",
            fontsize=13,
            fontweight="bold",
            color="#111111",
            pad=14,
        )
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.06),
            ncol=2,
            frameon=False,
            fontsize=9.5,
        )

        fig.tight_layout()
        return fig


if __name__ == "__main__":
    population = Population()

    print("Municípios começando com Ita:", end=" ")
    print(population.get_municipalities(prefix="Ita"))
    print("População Itajubá (2022): " + str(population.get_population(municipality="Itajubá", year=2022)))
    print("Rank Estadual (2022): " + str(population.get_state_rank_population(municipality="Itajubá", year=2022)))
    print("Rank Regional (2022): " + str(population.get_local_rank_population(municipality="Itajubá", year=2022)))
    print("Densidade Itajubá (2022): " + str(population.get_density(municipality="Itajubá", year=2022)))
    print("Rank Estadual (2022): " + str(population.get_state_rank_density(municipality="Itajubá", year=2022)))
    print("Rank Regional (2022): " + str(population.get_local_rank_density(municipality="Itajubá", year=2022)))
    print("População Indigena (2022): " + str(population.get_indigenous(municipality="Itajubá", year=2022)))
    print("População Quilombola (2022):" + str(population.get_quilombola(municipality="Itajubá", year=2022)))

    fig1 = population.line_plot(variable="population", municipality="Itajubá", initial_year=2002, final_year=2022)
    fig2 = population.line_plot(variable="density", municipality="Itajubá", initial_year=2002, final_year=2022)
    fig3 = population.age_pyramid(municipality="Itajubá", year=2022)

    plt.show()