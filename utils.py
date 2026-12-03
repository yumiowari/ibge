import base64
import math
import re
import xml.etree.ElementTree as ET
import requests
import streamlit as st

Matrix = tuple[float, float, float, float, float, float]
IDENTITY: Matrix = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)


@st.cache_data(ttl="7d", show_spinner=False)
def load_mg_svg() -> str:
    """Baixa uma única vez a malha de MG dividida por municípios (SVG)."""
    url = (
        "https://servicodados.ibge.gov.br/api/v3/malhas/estados/31"
        "?intrarregiao=municipio&qualidade=intermediaria"
    )
    resp = requests.get(url, timeout=15)
    resp.raise_for_status()
    return resp.text


def _mat_mul(m1: Matrix, m2: Matrix) -> Matrix:
    a1, b1, c1, d1, e1, f1 = m1
    a2, b2, c2, d2, e2, f2 = m2
    return (
        a1 * a2 + c1 * b2,
        b1 * a2 + d1 * b2,
        a1 * c2 + c1 * d2,
        b1 * c2 + d1 * d2,
        a1 * e2 + c1 * f2 + e1,
        b1 * e2 + d1 * f2 + f1,
    )


def _apply_matrix(m: Matrix, x: float, y: float) -> tuple[float, float]:
    a, b, c, d, e, f = m
    return a * x + c * y + e, b * x + d * y + f


def _parse_transform(transform_str: str | None) -> Matrix:
    if not transform_str:
        return IDENTITY

    mat = IDENTITY
    for name, args_str in re.findall(r"([a-zA-Z]+)\s*\(([^)]*)\)", transform_str):
        vals = [
            float(v)
            for v in re.findall(r"[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?", args_str)
        ]
        t = IDENTITY
        if name == "matrix" and len(vals) == 6:
            t = (vals[0], vals[1], vals[2], vals[3], vals[4], vals[5])
        elif name == "translate" and len(vals) >= 1:
            t = (1.0, 0.0, 0.0, 1.0, vals[0], vals[1] if len(vals) >= 2 else 0.0)
        elif name == "scale" and len(vals) >= 1:
            sx = vals[0]
            sy = vals[1] if len(vals) >= 2 else sx
            t = (sx, 0.0, 0.0, sy, 0.0, 0.0)
        elif name == "rotate" and len(vals) >= 1:
            rad = math.radians(vals[0])
            cos_a, sin_a = math.cos(rad), math.sin(rad)
            rot = (cos_a, sin_a, -sin_a, cos_a, 0.0, 0.0)
            if len(vals) == 3:
                cx, cy = vals[1], vals[2]
                t = _mat_mul(
                    (1.0, 0.0, 0.0, 1.0, cx, cy),
                    _mat_mul(rot, (1.0, 0.0, 0.0, 1.0, -cx, -cy)),
                )
            else:
                t = rot
        elif name == "skewX" and len(vals) >= 1:
            t = (1.0, 0.0, math.tan(math.radians(vals[0])), 1.0, 0.0, 0.0)
        elif name == "skewY" and len(vals) >= 1:
            t = (1.0, math.tan(math.radians(vals[0])), 0.0, 1.0, 0.0, 0.0)

        mat = _mat_mul(mat, t)
    return mat


def _path_bbox(d: str, mat: Matrix) -> tuple[float, float, float, float] | None:
    """Calcula (min_x, min_y, max_x, max_y) de um <path> já no espaço do viewBox."""
    tokens = re.findall(
        r"[MmLlHhVvCcSsQqTtAaZz]|[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?",
        d,
    )
    if not tokens:
        return None

    xs: list[float] = []
    ys: list[float] = []
    x = y = start_x = start_y = 0.0
    cmd = None
    i = 0
    n = len(tokens)

    def _add(px: float, py: float) -> None:
        tx, ty = _apply_matrix(mat, px, py)
        xs.append(tx)
        ys.append(ty)

    while i < n:
        tok = tokens[i]
        if tok.isalpha():
            cmd = tok
            i += 1
            if cmd in ("Z", "z"):
                x, y = start_x, start_y
            continue

        if cmd in ("M", "m") and i + 1 < n:
            nx, ny = float(tokens[i]), float(tokens[i + 1])
            i += 2
            x, y = (x + nx, y + ny) if cmd == "m" else (nx, ny)
            start_x, start_y = x, y
            _add(x, y)
            cmd = "l" if cmd == "m" else "L"
        elif cmd in ("L", "l", "T", "t") and i + 1 < n:
            nx, ny = float(tokens[i]), float(tokens[i + 1])
            i += 2
            x, y = (x + nx, y + ny) if cmd.islower() else (nx, ny)
            _add(x, y)
        elif cmd in ("H", "h"):
            nx = float(tokens[i])
            i += 1
            x = x + nx if cmd == "h" else nx
            _add(x, y)
        elif cmd in ("V", "v"):
            ny = float(tokens[i])
            i += 1
            y = y + ny if cmd == "v" else ny
            _add(x, y)
        elif cmd in ("C", "c") and i + 5 < n:
            vals = [float(tokens[i + k]) for k in range(6)]
            i += 6
            if cmd == "c":
                for k in (0, 2, 4):
                    _add(x + vals[k], y + vals[k + 1])
                x, y = x + vals[4], y + vals[5]
            else:
                for k in (0, 2, 4):
                    _add(vals[k], vals[k + 1])
                x, y = vals[4], vals[5]
        elif cmd in ("S", "s", "Q", "q") and i + 3 < n:
            vals = [float(tokens[i + k]) for k in range(4)]
            i += 4
            if cmd.islower():
                for k in (0, 2):
                    _add(x + vals[k], y + vals[k + 1])
                x, y = x + vals[2], y + vals[3]
            else:
                for k in (0, 2):
                    _add(vals[k], vals[k + 1])
                x, y = vals[2], vals[3]
        elif cmd in ("A", "a") and i + 6 < n:
            nx, ny = float(tokens[i + 5]), float(tokens[i + 6])
            i += 7
            x, y = (x + nx, y + ny) if cmd == "a" else (nx, ny)
            _add(x, y)
        else:
            i += 1

    return (min(xs), min(ys), max(xs), max(ys)) if xs else None


@st.cache_data(ttl="7d", show_spinner=False)
def extract_mg_bboxes(svg: str) -> dict[str, tuple[float, float, float, float]]:
    """Extrai o bounding box de cada município já aplicando os transforms do SVG."""
    root = ET.fromstring(svg)
    bboxes: dict[str, tuple[float, float, float, float]] = {}

    def _walk(elem: ET.Element, parent_mat: Matrix, is_root: bool = False) -> None:
        mat = (
            parent_mat
            if is_root
            else _mat_mul(parent_mat, _parse_transform(elem.attrib.get("transform")))
        )

        if elem.tag.endswith("path"):
            cod = elem.attrib.get("id")
            d = elem.attrib.get("d")
            if cod and d:
                bbox = _path_bbox(d, mat)
                if bbox:
                    if cod in bboxes:
                        ox0, oy0, ox1, oy1 = bboxes[cod]
                        bboxes[cod] = (
                            min(ox0, bbox[0]),
                            min(oy0, bbox[1]),
                            max(ox1, bbox[2]),
                            max(oy1, bbox[3]),
                        )
                    else:
                        bboxes[cod] = bbox

        for child in elem:
            _walk(child, mat, is_root=False)

    _walk(root, IDENTITY, is_root=True)
    return bboxes


def compute_zoom_viewbox(
    bboxes: dict[str, tuple[float, float, float, float]],
    target_codes: list[str],
    padding: float = 0.45,
    aspect_ratio: float = 1.8,
) -> tuple[float, float, float, float] | None:
    """Define o viewBox com zoom na região alvo preservando municípios vizinhos."""
    boxes = [bboxes[c] for c in target_codes if c in bboxes]
    if not boxes:
        return None

    min_x = min(b[0] for b in boxes)
    min_y = min(b[1] for b in boxes)
    max_x = max(b[2] for b in boxes)
    max_y = max(b[3] for b in boxes)

    w = max(max_x - min_x, 1e-6)
    h = max(max_y - min_y, 1e-6)
    cx = (min_x + max_x) / 2
    cy = (min_y + max_y) / 2

    pad = max(w, h) * padding
    vw = w + 2 * pad
    vh = h + 2 * pad

    if vw / vh < aspect_ratio:
        vw = vh * aspect_ratio
    else:
        vh = vw / aspect_ratio

    return cx - vw / 2, cy - vh / 2, vw, vh


def render_zoomed_svg(
    svg: str,
    css: str,
    viewbox: tuple[float, float, float, float] | None = None,
    max_width: int = 720,
) -> None:
    """Aplica viewBox de zoom + CSS e renderiza o mapa em moldura isolada."""
    style_tag = f"<style>{css}</style>"

    def _rewrite_open_tag(match: re.Match) -> str:
        tag = match.group(1)
        if viewbox is not None:
            vx, vy, vw, vh = viewbox
            render_w = 900
            render_h = max(1, round(render_w * (vh / vw)))
            tag = re.sub(
                r"""\s+(?:viewBox|width|height|preserveAspectRatio)=(?:"[^"]*"|'[^']*')""",
                "",
                tag,
                flags=re.IGNORECASE,
            )
            tag = tag[:-1] + (
                f' viewBox="{vx:.6f} {vy:.6f} {vw:.6f} {vh:.6f}"'
                f' width="{render_w}" height="{render_h}"'
                f' preserveAspectRatio="xMidYMid meet">'
            )
        return tag

    styled_svg = re.sub(r"(<svg\b[^>]*>)", _rewrite_open_tag, svg, count=1)
    styled_svg = re.sub(r"</svg>\s*$", f"{style_tag}</svg>", styled_svg, count=1)
    b64 = base64.b64encode(styled_svg.encode("utf-8")).decode("utf-8")

    st.markdown(
        f'<img src="data:image/svg+xml;base64,{b64}" '
        f'style="width: 100%; max-width: {max_width}px; height: auto; display: block; '
        f'margin: 14px 0 4px 0; border-radius: 10px; border: 1px solid #E5E7EB; '
        f'background: #F8FAFC;" />',
        unsafe_allow_html=True,
    )