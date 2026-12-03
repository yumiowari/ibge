import plotly.graph_objects as go
import plotly.io as pio

# Paleta semântica quente em tonalidades pastéis
COLORS = {
    "primary": "#E07A5F",          # Terracota pastel / coral suave (série principal)
    "secondary": "#F2A65A",        # Pêssego / damasco pastel (segunda série comparativa)
    "tertiary": "#D49A6A",         # Caramelo / areia quente suave (terceira série / rankings)
    "accent": "#E5989B",           # Rosa queimado / salmão pastel (dispersões / extras)
    "highlight": "#9F1239",        # Vinho/carmim marcante para o município selecionado
    "highlight_stroke": "#4C0519",
    "highlight_bg": "rgba(159, 18, 57, 0.08)",
    "map_base": "#F3EFEA",         # Pedra/marfim pastel bem suave (demais municípios)
    "map_region": "rgba(251, 146, 60, 0.22)",  # Pêssego pastel translúcido (região imediata)
    "surface_soft": "#FAF7F4",     # Fundo pastel suave da moldura do mapa
    "neutral": "#6B6560",          # Textos secundários / medianas
    "reference": "#B8B0A8",        # Linhas de referência / médias
    "grid": "rgba(28, 25, 23, 0.07)",
}

# Sequência quente pastel para múltiplas séries
COLORWAY = [
    COLORS["primary"],     # #E07A5F (Coral / terracota pastel)
    COLORS["secondary"],   # #F2A65A (Damasco / pêssego pastel)
    COLORS["tertiary"],    # #D49A6A (Caramelo pastel)
    COLORS["accent"],      # #E5989B (Salmão / rosa pastel)
    "#F4C095",             # Pêssego claro
    "#C97B63",             # Canela pastel
]

PLOTLY_TEMPLATE_NAME = "plotly_white+mg_dashboard"

PLOTLY_CONFIG = {
    "displaylogo": False,
}


def configure_plotly_theme() -> None:
    """Registra e ativa o template padrão para todos os gráficos Plotly."""
    app_template = go.layout.Template(
        layout=go.Layout(
            colorway=COLORWAY,
            separators=",.",
            font=dict(family="Inter, sans-serif", size=12, color="#292524"),
            title=dict(font=dict(size=16, color="#1C1917")),
            xaxis=dict(showgrid=False, zerolinecolor=COLORS["grid"]),
            yaxis=dict(showgrid=False, zerolinecolor=COLORS["grid"]),
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="right",
                x=1,
                title_text="",
            ),
            hoverlabel=dict(bgcolor="white", font_size=12),
        )
    )

    pio.templates["mg_dashboard"] = app_template
    pio.templates.default = PLOTLY_TEMPLATE_NAME


def apply_app_theme(fig: go.Figure, recolor: bool = False) -> go.Figure:
    """Aplica o tema global a qualquer figura Plotly, sem mutar objetos em cache."""
    if "mg_dashboard" not in pio.templates:
        configure_plotly_theme()

    styled = go.Figure(fig)
    styled.update_layout(
        template=PLOTLY_TEMPLATE_NAME,
        separators=",.",
    )
    styled.update_xaxes(showgrid=False, zerolinecolor=COLORS["grid"])
    styled.update_yaxes(showgrid=False, zerolinecolor=COLORS["grid"])

    if recolor:
        series_idx = 0
        for trace in styled.data:
            marker = getattr(trace, "marker", None)
            marker_color = getattr(marker, "color", None) if marker is not None else None

            # Preserva cores individuais por barra/ponto (ex.: destaque de um município)
            if isinstance(marker_color, (list, tuple)) or hasattr(marker_color, "__array__"):
                continue

            nome = (trace.name or "").lower()
            is_ref = any(k in nome for k in ("média", "media", "mediana", "mg", "região", "regiao", "referência", "referencia"))

            if is_ref:
                color = COLORS["reference"]
            else:
                color = COLORWAY[series_idx % len(COLORWAY)]
                series_idx += 1

            if trace.type in ("scatter", "scattergl"):
                line_updates = {"color": color}
                if getattr(trace, "line", None) is not None and getattr(trace.line, "dash", None):
                    line_updates["dash"] = trace.line.dash
                trace.update(line=line_updates, marker=dict(color=color))
            elif trace.type == "bar":
                marker_updates = {"color": color}
                if marker is not None and getattr(marker, "line", None) is not None:
                    marker_updates["line"] = dict(color=color)
                trace.update(marker=marker_updates)

    return styled

def build_map_css(
    selected_code: str,
    region_codes: list[str] | tuple[str, ...] = (),
) -> str:
    """Gera o CSS do mapa SVG de MG com tons quentes pastéis."""
    other_codes = [c for c in region_codes if c and c != selected_code]
    region_selector = ", ".join(f'path[id="{c}"]' for c in other_codes)

    rules = [
        f"""
        path {{
            fill: {COLORS["map_base"]} !important;
            stroke: #FFFFFF !important;
            stroke-width: 0.9px !important;
            vector-effect: non-scaling-stroke;
        }}
        """
    ]
    if region_selector:
        rules.append(
            f"""
            {region_selector} {{
                fill: {COLORS["map_region"]} !important;
                stroke: #FFFFFF !important;
                stroke-width: 1.0px !important;
                vector-effect: non-scaling-stroke;
            }}
            """
        )
    if selected_code:
        rules.append(
            f"""
            path[id="{selected_code}"] {{
                fill: {COLORS["highlight"]} !important;
                stroke: {COLORS["highlight_stroke"]} !important;
                stroke-width: 1.8px !important;
                vector-effect: non-scaling-stroke;
            }}
            """
        )

    return "\n".join(rules)