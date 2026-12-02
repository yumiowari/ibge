import sidrapy as sd
import pandas as pd

class Population:
    """Fetches and structures annual population, demographic density, Indigenous, and Quilombola population data for municipalities in Minas Gerais,
    prioritizing Census data over population estimates when available."""

    def __init__(self):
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

        # 2. Territorial Area (2022 Census - Table 4714, Variable 6318: Territorial area in km²)
        df_area = self._fetch_sidra_data(
            table_code="4714",
            variable="6318",
            value_col="area",
            is_float=True,
        )
        self.area_series = df_area.set_index("municipality")["area"]

        # 3. Total Indigenous Population (inside and outside delimited lands)
        # 2022 Census - Table 9718, Variable 350 (matches IBGE Cidades)
        df_indigenous = self._fetch_sidra_data(
            table_code="9718", variable="350", value_col="indigenous"
        )
        self.indigenous_table = df_indigenous.pivot(
            index="year", columns="municipality", values="indigenous"
        ).sort_index()

        # 4. Total Quilombola Population (inside and outside delimited territories)
        # 2022 Census - Table 9726, Variable 7083 (matches IBGE Cidades)
        df_quilombola = self._fetch_sidra_data(
            table_code="9726", variable="7083", value_col="quilombola"
        )
        self.quilombola_table = df_quilombola.pivot(
            index="year", columns="municipality", values="quilombola"
        ).sort_index()

    def _fetch_sidra_data(
        self,
        table_code: str,
        variable: str,
        classifications: dict = None,
        value_col: str = "population",
        is_float: bool = False,
    ) -> pd.DataFrame:
        """Internal helper method to query SIDRA API specifically for municipalities in Minas Gerais."""

        raw_data = sd.get_table(
            table_code=table_code,
            territorial_level="6",  # Municipality level (N6)
            ibge_territorial_code="in n3 31",  # Filter inside UF 31 (Minas Gerais)
            variable=variable,
            period="all",
            classifications=classifications,
            header="n",
        )

        df = pd.DataFrame(raw_data)

        # Standardize column names and data types
        # D1N: Municipality name | D2C: Year code | V: Metric value
        df = df.rename(
            columns={"D1N": "municipality", "D2C": "year", "V": value_col}
        )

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

        return df[["year", "municipality", value_col]].dropna(subset=["year"])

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

    def get_population(self, municipality: str, year: int) -> int | None:
        """Returns the total population of a municipality in a given year, or None if unavailable."""
        return self._get_metric_value(
            self.population_table, municipality, year, is_float=False
        )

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

population = Population()

print(population.get_municipalities(prefix="ita"))

print("===== Belo Horizonte =====\n")
print("year | population | density | indigenous | quilombola")
for year in range(1970, 2027):
    print(
        str(year) + " | " + 
        str(population.get_population(municipality="Belo Horizonte", year=year)) + " | " + 
        str(population.get_density(municipality="Belo Horizonte", year=year)) + " | " +
        str(population.get_indigenous(municipality="Belo Horizonte", year=year)) + " | " +
        str(population.get_quilombola(municipality="Belo Horizonte", year=year)))

print("===== Itajubá =====\n")
print("year | population | density | indigenous | quilombola")
for year in range(1970, 2027):
    print(
        str(year) + " | " + 
        str(population.get_population(municipality="Itajubá", year=year)) + " | " + 
        str(population.get_density(municipality="Itajubá", year=year)) + " | " +
        str(population.get_indigenous(municipality="Itajubá", year=year)) + " | " +
        str(population.get_quilombola(municipality="Itajubá", year=year)))
