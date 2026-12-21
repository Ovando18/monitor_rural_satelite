"""Fiscaliza Rural MS — Painel de triagem de indícios de obras em área rural (MS).

Execução: streamlit run app.py
"""
from __future__ import annotations

import io
import json
import tempfile
from datetime import date, datetime, timedelta
from pathlib import Path

import folium
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

from PIL import Image
from scipy import ndimage

from src.geo import reverse_geocode
from src.highres import (
    ANALYSIS_HALF_M,
    ATTRIBUTION,
    annotate,
    crop_detection,
    detect_changes,
    fmt_version,
    label_image,
    mosaic,
    pick_before_after,
    versions_at,
)
from src.ndvi import NDVIParams, class_map, classify_change, colorize_ndvi, dominant_class
from src.pdf_report import build_pdf_report
from src.stac_cbers import (
    difference_map,
    fetch_sentinel_bands,
    fetch_sentinel_chip,
    four_month_dates,
    generate_chip_and_mask,
    generate_ndvi_chip,
    search_cbers4a_inpe,
    search_sentinel_stac,
)

# --------------------------------------------------------------------------- #
# Identidade visual MS
# --------------------------------------------------------------------------- #
MS_BLUE, MS_GREEN, MS_GOLD, MS_BG = "#004B87", "#007A33", "#F2A900", "#F4F6F9"
PRIO_COLOR = {"P1 Alta": "#C62828", "P2 Média": MS_GOLD, "P3 Baixa": MS_GREEN}

st.set_page_config(page_title="Fiscaliza Rural MS", page_icon="🛰️", layout="wide")
# Horário de emissão fixo por sessão: mantém os arquivos exportados idênticos entre
# reexecuções (o clique em download reexecuta o script e trocaria o arquivo no meio).
EMITIDO = st.session_state.setdefault("emitido_em", datetime.now().replace(second=0, microsecond=0))
st.markdown(
    f"""
    <style>
      .stApp {{ background:{MS_BG}; }}
      section[data-testid="stSidebar"] {{ background:{MS_BLUE}; }}
      section[data-testid="stSidebar"] * {{ color:#fff !important; }}
      section[data-testid="stSidebar"] [data-baseweb="select"] * ,
      section[data-testid="stSidebar"] input {{ color:#1b1b1b !important; }}
      .ms-header {{ background:linear-gradient(90deg,{MS_BLUE} 0%,{MS_BLUE} 70%,{MS_GREEN} 100%);
                    color:#fff; padding:18px 24px; border-radius:10px;
                    border-bottom:5px solid {MS_GOLD}; margin-bottom:14px; }}
      .ms-header h1 {{ color:#fff; margin:0; font-size:1.7rem; }}
      .ms-header p {{ margin:4px 0 0 0; opacity:.9; }}
      div[data-testid="stMetric"] {{ background:#fff; border-left:6px solid {MS_GREEN};
                    border-radius:8px; padding:10px 14px; box-shadow:0 1px 3px rgba(0,0,0,.08); }}
      .ms-card {{ background:#fff; border-radius:8px; padding:14px 18px;
                  border-top:4px solid {MS_BLUE}; box-shadow:0 1px 3px rgba(0,0,0,.08); }}
      .ms-badge {{ display:inline-block; padding:3px 10px; border-radius:12px; color:#fff;
                   font-weight:700; font-size:.85rem; }}
      .stDownloadButton button {{ background:{MS_BLUE}; color:#fff; border:none; }}
      .stDownloadButton button:hover {{ background:{MS_GREEN}; color:#fff; }}
    </style>
    """,
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------------- #
# Base de municípios / alvos rurais (cache local, determinística)
# --------------------------------------------------------------------------- #
MUNICIPIOS_MS = {
    # município: (lat sede, lon sede, rodovia de acesso, CEP rural)
    "Campo Grande": (-20.4697, -54.6201, "BR-163", "79100-000"),
    "Dourados": (-22.2231, -54.8120, "MS-156", "79800-000"),
    "Três Lagoas": (-20.7849, -51.7007, "BR-262", "79600-000"),
    "Corumbá": (-19.0089, -57.6511, "BR-262", "79300-000"),
    "Ponta Porã": (-22.5361, -55.7256, "MS-164", "79900-000"),
    "Naviraí": (-23.0618, -54.1990, "BR-163", "79950-000"),
    "Nova Andradina": (-22.2332, -53.3437, "MS-134", "79750-000"),
    "Aquidauana": (-20.4666, -55.7868, "MS-450", "79200-000"),
    "Sidrolândia": (-20.9302, -54.9692, "MS-162", "79170-000"),
    "Maracaju": (-21.6105, -55.1695, "MS-162", "79150-000"),
    "Chapadão do Sul": (-18.7908, -52.6263, "MS-306", "79560-000"),
    "Costa Rica": (-18.5432, -53.1287, "MS-306", "79550-000"),
    "São Gabriel do Oeste": (-19.3950, -54.5507, "BR-163", "79490-000"),
    "Coxim": (-18.5065, -54.7600, "BR-163", "79400-000"),
    "Bonito": (-21.1261, -56.4836, "MS-178", "79290-000"),
    "Rio Brilhante": (-21.8033, -54.5427, "BR-163", "79130-000"),
}
FAZENDAS = ["Santa Fé", "Boa Vista", "São João", "Três Irmãos", "Esperança", "Primavera",
            "Ipê Amarelo", "Pantaneira", "Bela Vista", "Santa Clara", "Rio Verde", "Aroeira",
            "Cachoeira", "Água Limpa", "Bom Retiro", "Paraíso", "Estância Guavira", "Sete Lagoas"]
TIPOS = ["Galpão/armazém", "Barracão agroindustrial", "Terraplenagem", "Edificação residencial",
         "Silo/secador", "Abertura de área/pátio"]
SITES_PER_MUN = 3
PIXEL_M = 10.0  # resolução nominal Sentinel-2 (m)
CHIP = 220


@st.cache_data(show_spinner=False)
def build_sites() -> pd.DataFrame:
    rng = np.random.default_rng(2026)
    rows = []
    for mi, (mun, (lat0, lon0, rod, cep)) in enumerate(MUNICIPIOS_MS.items()):
        for k in range(SITES_PER_MUN):
            ang = rng.uniform(0, 2 * np.pi)
            dist_km = rng.uniform(14, 38)  # fora do perímetro urbano
            lat = lat0 + (dist_km / 111.32) * np.sin(ang)
            lon = lon0 + (dist_km / (111.32 * np.cos(np.radians(lat0)))) * np.cos(ang)
            faz = FAZENDAS[int(rng.integers(len(FAZENDAS)))]
            km = int(rng.integers(5, 95))
            estr = int(rng.integers(2, 18))
            intensity = float(np.clip(rng.beta(1.3, 2.2), 0, 1))
            if rng.random() < 0.22:
                intensity = 0.0  # sem obra
            rows.append({
                "id": f"MS-{mi + 1:02d}{k + 1:02d}",
                "municipio": mun,
                "propriedade": f"Fazenda {faz}",
                "endereco": (f"Rodovia {rod}, km {km} + Estrada Vicinal {estr} km, Fazenda {faz}, "
                             f"Zona Rural, {mun} - MS, CEP {cep}"),
                "lat": round(float(lat), 6),
                "lon": round(float(lon), 6),
                "tipo_indicio": TIPOS[int(rng.integers(len(TIPOS)))],
                "app_proxima": bool(rng.random() < 0.3),
                "seed": int(rng.integers(1, 10_000_000)),
                "intensity": round(intensity, 3),
            })
    return pd.DataFrame(rows)


def score_site(chips: list[np.ndarray], app_proxima: bool,
               ndvi_stack: list[np.ndarray] | None = None,
               params: NDVIParams | None = None,
               ndbi_pair: tuple[np.ndarray, np.ndarray] | None = None) -> dict:
    """Score 0-100: alteração (55) + área (25) + progressão (10) + APP (10).

    Com filtro NDVI ativo, a "alteração" considerada é só a classe OBRA
    (colheita, plantio e rebrota são descontados).
    """
    _, d_total = difference_map(chips[0], chips[-1])
    out = {"delta_pct": d_total, "obra_pct": np.nan, "colheita_pct": np.nan,
           "rebrota_pct": np.nan, "classe_ndvi": "Filtro NDVI desligado"}
    if ndvi_stack is not None and params is not None:
        nb = ndbi_pair or (None, None)
        cls = classify_change(ndvi_stack, params, nb[0], nb[1])
        alt = cls["obra_pct"]
        steps = [classify_change(ndvi_stack, params, upto=i)["obra_pct"] for i in range(1, 4)]
        out.update(obra_pct=cls["obra_pct"], colheita_pct=cls["colheita_pct"],
                   rebrota_pct=cls["rebrota_pct"], classe_ndvi=dominant_class(cls))
    else:
        alt = d_total
        steps = [difference_map(chips[0], chips[i])[1] for i in range(1, 4)]
    area_ha = alt / 100.0 * (CHIP * PIXEL_M) ** 2 / 10_000.0
    # Com NDVI, a métrica é só obra (manchas de poucos ha); sem NDVI, a alteração RGB
    # inclui safra e precisa de escala maior para não saturar.
    ref_pct, ref_ha = (2.0, 6.0) if ndvi_stack is not None and params is not None else (12.0, 25.0)
    s_alt = min(alt / ref_pct, 1.0) * 55
    s_area = min(area_ha / ref_ha, 1.0) * 25
    s_prog = 10.0 if (steps[0] <= steps[1] + 0.3 and steps[1] <= steps[2] + 0.3 and steps[2] > 0.5) else 0.0
    s_app = 10.0 if (app_proxima and alt > 0.5) else 0.0
    score = round(s_alt + s_area + s_prog + s_app, 1)
    prio = "P1 Alta" if score >= 70 else ("P2 Média" if score >= 40 else "P3 Baixa")
    out.update(area_alterada_ha=round(area_ha, 2), score=score, prioridade=prio)
    return out


@st.cache_data(show_spinner=False)
def simulated_chips(seed: int, intensity: float) -> list[np.ndarray]:
    return [generate_chip_and_mask(seed, i, intensity, CHIP)[0] for i in range(4)]


@st.cache_data(show_spinner=False)
def simulated_ndvi(seed: int, intensity: float) -> list[np.ndarray]:
    return [generate_ndvi_chip(seed, i, intensity, CHIP) for i in range(4)]


@st.cache_data(show_spinner="Calculando ranking de prioridades…")
def rank_sites(months: int, end_iso: str, ndvi_cfg: tuple | None) -> pd.DataFrame:
    df = build_sites().copy()
    dates = four_month_dates(date.fromisoformat(end_iso), months)
    params = NDVIParams(*ndvi_cfg) if ndvi_cfg else None
    metrics = [score_site(simulated_chips(r.seed, r.intensity), r.app_proxima,
                          simulated_ndvi(r.seed, r.intensity) if params else None, params)
               for r in df.itertuples()]
    df = pd.concat([df, pd.DataFrame(metrics)], axis=1)
    for i, d in enumerate(dates):
        df[f"data_cena_{i + 1}"] = d.isoformat()
    df["google_maps"] = df.apply(lambda r: f"https://www.google.com/maps?q={r.lat:.6f},{r.lon:.6f}", axis=1)
    df["fonte"] = "Simulado/Cache"
    df["cobertura_ha"] = np.nan
    return df.sort_values("score", ascending=False).reset_index(drop=True)


@st.cache_data(show_spinner="Consultando STAC (Sentinel-2 / CBERS-4A)…", ttl=3600)
def stac_bundle(lat: float, lon: float, start_iso: str, end_iso: str, targets: tuple[str, ...]):
    s2_items, s2_note = search_sentinel_stac(lat, lon, start_iso, end_iso)
    cb_items, cb_note = search_cbers4a_inpe(lat, lon, start_iso, end_iso)
    chips, dates, bands, used = [], [], [], set()
    for t in targets:
        td = date.fromisoformat(t)
        # tenta as cenas em ordem de proximidade da data-alvo (pula recortes vazios/nodata)
        cands = sorted((it for it in s2_items if it["id"] not in used),
                       key=lambda it: abs((date.fromisoformat(it["datetime"][:10]) - td).days))
        for it in cands[:8]:
            arr = fetch_sentinel_chip(it["id"], lat, lon, CHIP)
            if arr is not None:
                used.add(it["id"])
                chips.append(arr)
                dates.append(it["datetime"][:10])
                bands.append(fetch_sentinel_bands(it["id"], lat, lon, CHIP, baseline=it.get("baseline")))
                break
    order = sorted(range(len(dates)), key=lambda i: dates[i])
    chips, dates, bands = [chips[i] for i in order], [dates[i] for i in order], [bands[i] for i in order]
    if len(chips) != 4:
        chips, dates, bands = [], [], []
    ndvi_stack = [b["ndvi"] for b in bands] if bands and all(b is not None for b in bands) else None
    ndbi_pair = (bands[0]["ndbi"], bands[-1]["ndbi"]) if ndvi_stack else None
    return s2_items, s2_note, cb_items, cb_note, chips, dates, ndvi_stack, ndbi_pair


# --------------------------------------------------------------------------- #
# Exportações
# --------------------------------------------------------------------------- #
EXPORT_COLS = ["id", "prioridade", "score", "municipio", "propriedade", "endereco", "lat", "lon",
               "tipo_indicio", "classe_ndvi", "delta_pct", "obra_pct", "colheita_pct", "rebrota_pct",
               "area_alterada_ha", "cobertura_ha", "app_proxima",
               "data_cena_1", "data_cena_2", "data_cena_3", "data_cena_4", "google_maps", "fonte"]


def export_markdown(df: pd.DataFrame, sel: dict, months: int) -> str:
    lines = [
        "# Fiscaliza Rural MS — Relatório de Triagem",
        "",
        f"- Emitido em: {EMITIDO.strftime('%d/%m/%Y %H:%M')}",
        f"- Janela temporal: {months} meses (4 cenas)",
        f"- Alvos listados: {len(df)} | P1: {(df.prioridade == 'P1 Alta').sum()} | "
        f"P2: {(df.prioridade == 'P2 Média').sum()} | P3: {(df.prioridade == 'P3 Baixa').sum()}",
        "",
        "## Ranking de prioridades",
        "",
        "| # | ID | Prioridade | Score | Município | Classe NDVI | Alteração RGB (%) | Obra NDVI (%) "
        "| Colheita (%) | Área (ha) | Coordenadas | Mapa |",
        "|---|----|-----------|------:|-----------|-------------|------:|------:|------:|------:|"
        "-------------|------|",
    ]
    f2 = lambda v: "-" if pd.isna(v) else f"{v:.2f}"  # noqa: E731
    for i, r in enumerate(df.itertuples(), 1):
        lines.append(f"| {i} | {r.id} | {r.prioridade} | {r.score:.1f} | {r.municipio} | {r.classe_ndvi} | "
                     f"{r.delta_pct:.2f} | {f2(r.obra_pct)} | {f2(r.colheita_pct)} | "
                     f"{r.area_alterada_ha:.2f} | {r.lat:.6f}, {r.lon:.6f} | [Google Maps]({r.google_maps}) |")
    lines += [
        "",
        f"## Detalhe do alvo selecionado — {sel['id']}",
        "",
        f"- **Endereço rural:** {sel['endereco']}",
        f"- **Coordenadas (WGS84):** {sel['lat']:.6f}, {sel['lon']:.6f}",
        f"- **Datas das cenas:** {', '.join(sel['datas'])}",
        f"- **Alteração RGB:** {sel['delta_pct']:.2f}% | **Score:** {sel['score']:.1f} | **{sel['prioridade']}**",
        f"- **Filtro NDVI:** {sel['classe_ndvi']} — obra {f2(sel['obra_pct'])}%, "
        f"colheita {f2(sel['colheita_pct'])}%, plantio/rebrota {f2(sel['rebrota_pct'])}%",
        f"- **Fonte:** {sel['fonte']}",
        f"- **Google Maps:** {sel['google_maps']}",
        "",
        "> Triagem indiciária por sensoriamento remoto, sujeita a confirmação por vistoria presencial.",
    ]
    return "\n".join(lines)


@st.cache_data(show_spinner=False, max_entries=64)
def export_xlsx(df: pd.DataFrame, months: int, emitido: datetime) -> bytes:
    """Cacheado: mesma entrada → mesmos bytes (o openpyxl grava a hora do save no zip)."""
    buf = io.BytesIO()
    resumo = pd.DataFrame({
        "Indicador": ["Data de emissão", "Janela (meses)", "Total de alvos", "P1 Alta", "P2 Média",
                      "P3 Baixa", "Alteração RGB média (%)", "Alvos descartados como colheita (NDVI)",
                      "Área com indício de obra (ha)"],
        "Valor": [EMITIDO.strftime("%d/%m/%Y %H:%M"), months, len(df),
                  int((df.prioridade == "P1 Alta").sum()), int((df.prioridade == "P2 Média").sum()),
                  int((df.prioridade == "P3 Baixa").sum()), round(float(df.delta_pct.mean()), 2) if len(df) else 0,
                  int(df.classe_ndvi.str.startswith("Colheita").sum()),
                  round(float(df.area_alterada_ha.sum()), 2)],
    })
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        resumo.to_excel(xw, sheet_name="Resumo", index=False)
        df[EXPORT_COLS].to_excel(xw, sheet_name="Alvos", index=False)
        from openpyxl.styles import Font, PatternFill
        for ws in xw.book.worksheets:
            for cell in ws[1]:
                cell.font = Font(bold=True, color="FFFFFF")
                cell.fill = PatternFill("solid", fgColor=MS_BLUE.strip("#"))
            for col in ws.columns:
                width = max(len(str(c.value or "")) for c in col)
                ws.column_dimensions[col[0].column_letter].width = min(max(12, width + 2), 70)
    return buf.getvalue()



# --------------------------------------------------------------------------- #
# Varredura real e alta resolução (cache)
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner="Varrendo a área com Sentinel-2 (4 cenas, nuvens mascaradas)…",
               ttl=6 * 3600, max_entries=12)
def run_scan(lat: float, lon: float, raio_km: float, end_iso: str, months: int,
             ndvi_cfg: tuple | None) -> dict:
    from src.scan import scan_area
    params = NDVIParams(*ndvi_cfg) if ndvi_cfg else NDVIParams()
    return scan_area(lat, lon, raio_km, four_month_dates(date.fromisoformat(end_iso), months), params)


@st.cache_data(show_spinner="Buscando versões de alta resolução e datas de captura…", ttl=24 * 3600)
def hr_versions(lat: float, lon: float) -> list[dict]:
    return versions_at(round(lat, 5), round(lon, 5))


@st.cache_data(show_spinner=False, ttl=24 * 3600, max_entries=64)
def hr_mosaic(num: int, lat: float, lon: float, half_m: float, z: int | None = None):
    img, mpp, zz = mosaic(num, lat, lon, half_m, z)
    return np.asarray(img), mpp, zz


@st.cache_data(show_spinner=False, ttl=7 * 24 * 3600)
def endereco_de(lat: float, lon: float) -> dict:
    return reverse_geocode(lat, lon)


def scan_targets_df(res: dict, mun_nome: str) -> pd.DataFrame:
    rows = []
    rgb0, rgb3 = res["rgb"][0], res["rgb"][-1]
    for i, t in enumerate(res["targets"], 1):
        from src.scan import crop_px
        a = crop_px(rgb0, res["bbox"], t["lat"], t["lon"], 150)
        b = crop_px(rgb3, res["bbox"], t["lat"], t["lon"], 150)
        delta = difference_map(a, b)[1] if a.size and a.shape == b.shape else np.nan
        rows.append({
            "id": f"R-{i:03d}", "municipio": mun_nome, "propriedade": "—",
            "endereco": f"Zona Rural, {mun_nome} - MS (coordenada {t['lat']:.6f}, {t['lon']:.6f})",
            "lat": t["lat"], "lon": t["lon"], "tipo_indicio": t["tipo_indicio"],
            "classe_ndvi": t["tipo_indicio"], "delta_pct": delta, "obra_pct": np.nan,
            "colheita_pct": np.nan, "rebrota_pct": np.nan, "area_alterada_ha": t["area_ha"],
            "cobertura_ha": t["cobertura_ha"], "app_proxima": False, "score": t["score"],
            "prioridade": t["prioridade"], "fonte": "Sentinel-2 L2A (varredura)",
            "google_maps": f"https://www.google.com/maps?q={t['lat']:.6f},{t['lon']:.6f}",
            **{f"data_cena_{k + 1}": d for k, d in enumerate(res["dates"])},
        })
    return pd.DataFrame(rows)


def _up(arr: np.ndarray, size: int = 320) -> np.ndarray:
    return np.asarray(Image.fromarray(arr).resize((size, size), Image.LANCZOS))


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.markdown("## 🛰️ Fiscaliza Rural MS")
    st.caption("Triagem de indícios de obras em área rural")
    modo = st.radio("Modo", ["Varredura real", "Demonstração (simulado)"],
                    help="Varredura real: detecta obras com Sentinel-2 numa área de MS e confirma com "
                         "imagens submétricas históricas. Demonstração: 48 alvos sintéticos.")
    REAL = modo == "Varredura real"
    months = st.slider("Janela temporal (meses)", 2, 12, 4,
                       help="As 4 cenas são distribuídas igualmente nesta janela.")
    end_date = st.date_input("Data final da janela", value=date.today(), max_value=date.today())
    if REAL:
        opcoes = list(MUNICIPIOS_MS) + ["Coordenada manual"]
        mun_sel = st.selectbox("Centro da varredura", opcoes, index=opcoes.index("Maracaju"))
        if mun_sel == "Coordenada manual":
            c_lat = st.number_input("Latitude", value=-21.665080, format="%.6f", step=0.001)
            c_lon = st.number_input("Longitude", value=-55.158690, format="%.6f", step=0.001)
        else:
            c_lat, c_lon = MUNICIPIOS_MS[mun_sel][:2]
        raio = st.slider("Raio da varredura (km)", 1, 10, 7,
                         help="Quadrado de lado 2×raio. 7 km ≈ 200 km² (~20 s na 1ª execução).")
        st.caption("Área urbana consolidada é excluída automaticamente.")
        run = st.button("▶️ Executar varredura", type="primary", use_container_width=True)
        muns, mode = list(MUNICIPIOS_MS), "Simulado/Cache"
    else:
        muns = st.multiselect("Municípios (área rural de MS)", list(MUNICIPIOS_MS),
                              default=list(MUNICIPIOS_MS))
        mode = st.radio("Fonte de imagens", ["Simulado/Cache", "STAC Sentinel-2 + CBERS-4A INPE"],
                        help="No modo STAC, o alvo selecionado é consultado em tempo real "
                             "(Planetary Computer + INPE/BDC), com fallback para o cache.")
    score_min = st.slider("Score mínimo", 0, 100, 0, step=5)
    prios = st.multiselect("Prioridades", list(PRIO_COLOR), default=list(PRIO_COLOR))
    with st.expander("🌱 Filtro NDVI (colheita × obra)", expanded=False):
        ndvi_on = st.toggle("Separar colheita de obra", value=True,
                            help="Desconta do score a perda de vegetação típica de colheita/manejo "
                                 "agrícola e de plantio/rebrota. Score passa a usar só a classe OBRA.")
        pico = st.slider("NDVI de pico de lavoura", 0.30, 0.90, 0.55, 0.05,
                         help="Pixel que atingiu esse NDVI na janela é tratado como lavoura.")
        piso = st.slider("NDVI mínimo de palhada/solo agrícola", 0.00, 0.40, 0.12, 0.01,
                         help="Após a colheita costuma restar palhada acima deste valor.")
        teto = st.slider("NDVI máximo de obra", 0.05, 0.40, 0.20, 0.01,
                         help="Superfície construída/terraplenada fica abaixo deste NDVI.")
        dperda = st.slider("Queda mínima de NDVI", 0.10, 0.50, 0.20, 0.05)
        janela = st.select_slider("Filtro espacial (px)", [1, 3, 5, 7], value=5,
                                  help="Obra precisa formar mancha contínua; 1 desliga.")
        max_ha = st.slider("Área máx. de uma obra (ha)", 0, 60, 15, 5,
                           help="Mancha contínua de solo exposto maior que isso é tratada como manejo "
                                "de talhão/pivô (colheita, preparo de solo). 0 desliga. Aumente se "
                                "procura terraplenagens extensas.")
    ndvi_cfg = (pico, piso, teto, dperda, True, janela, float(max_ha), PIXEL_M) if ndvi_on else None
    ndvi_params = NDVIParams(*ndvi_cfg) if ndvi_cfg else None
    st.markdown("---")
    st.caption("Sentinel-2 L2A (10 m, a cada ~5 dias): Microsoft Planetary Computer.  \n"
               "Alta resolução (0,3–0,5 m de captura): Esri World Imagery Wayback.  \n"
               "CBERS-4A WPM 2 m: INPE/BDC.")

# --------------------------------------------------------------------------- #
# Dados
# --------------------------------------------------------------------------- #
st.markdown(
    """<div class="ms-header"><h1>Fiscaliza Rural MS</h1>
    <p>Triagem de indícios de obras em área rural de Mato Grosso do Sul • varredura Sentinel-2 +
    confirmação em imagens submétricas • comparação de 4 cenas + mapa diferencial</p></div>""",
    unsafe_allow_html=True,
)
target_dates = four_month_dates(end_date, months)
scan_res = None

if REAL:
    args = (round(float(c_lat), 5), round(float(c_lon), 5), float(raio), end_date.isoformat(), months, ndvi_cfg)
    if run or "scan_args" not in st.session_state:
        st.session_state.scan_args = args
    if st.session_state.scan_args != args:
        st.info("Parâmetros alterados: clique em **▶️ Executar varredura** para atualizar os alvos.")
    scan_res = run_scan(*st.session_state.scan_args)
    s_lat, s_lon, s_raio, s_end, s_months, _ = st.session_state.scan_args
    target_dates = four_month_dates(date.fromisoformat(s_end), s_months)
    if not scan_res.get("ok"):
        st.error(f"Varredura sem resultado: {scan_res.get('note')}. Tente outra data final ou janela maior.")
        st.stop()
    ranked = scan_targets_df(scan_res, mun_sel if mun_sel != "Coordenada manual" else "MS")
    st.caption(f"🛰️ Varredura de {(2 * s_raio) ** 2:.0f} km² centrada em {s_lat:.5f}, {s_lon:.5f} • "
               f"cenas {', '.join(datetime.fromisoformat(d).strftime('%d/%m/%Y') for d in scan_res['dates'])} • "
               f"{scan_res['note']} • {scan_res['valid_pct']}% da área sem nuvem nas 4 cenas.")
    if ranked.empty:
        st.warning("Nenhum indício de obra detectado nesta área e janela.")
        st.stop()
    df = ranked[(ranked.score >= score_min) & ranked.prioridade.isin(prios)].reset_index(drop=True)
else:
    ranked = rank_sites(months, end_date.isoformat(), ndvi_cfg)
    df = ranked[ranked.municipio.isin(muns) & (ranked.score >= score_min) & ranked.prioridade.isin(prios)]
    df = df.reset_index(drop=True)

if df.empty:
    st.warning("Nenhum alvo atende aos filtros selecionados.")
    st.stop()

# KPIs
k = st.columns(6)
k[0].metric("Alvos filtrados", len(df))
k[1].metric("P1 Alta", int((df.prioridade == "P1 Alta").sum()))
k[2].metric("P2 Média", int((df.prioridade == "P2 Média").sum()))
k[3].metric("P3 Baixa", int((df.prioridade == "P3 Baixa").sum()))
if REAL:
    k[4].metric("Cobertura nova (ha)", f"{df.cobertura_ha.sum():.2f}",
                help="Soma das áreas de telhado novo detectadas pelo Sentinel-2 (10 m).")
    k[5].metric("Área com indício (ha)", f"{df.area_alterada_ha.sum():.1f}")
else:
    k[4].metric("Alteração RGB média", f"{df.delta_pct.mean():.2f}%")
    k[5].metric("Colheita descartada", int(df.classe_ndvi.str.startswith("Colheita").sum()) if ndvi_on else "—",
                help="Alvos cuja alteração visual foi explicada por colheita/manejo agrícola (NDVI).")

# Ranking + mapa
c1, c2 = st.columns([1.15, 1])
with c1:
    st.subheader("Ranking de prioridades")
    cols_rank = (["id", "prioridade", "score", "tipo_indicio", "cobertura_ha", "area_alterada_ha",
                  "delta_pct", "lat", "lon", "google_maps"] if REAL else
                 ["id", "prioridade", "score", "municipio", "classe_ndvi", "delta_pct", "obra_pct",
                  "colheita_pct", "area_alterada_ha", "propriedade", "tipo_indicio", "lat", "lon", "google_maps"])
    st.dataframe(
        df[cols_rank], hide_index=True, use_container_width=True, height=430,
        column_config={
            "score": st.column_config.ProgressColumn("Score", min_value=0, max_value=100, format="%.1f"),
            "delta_pct": st.column_config.NumberColumn("Alteração RGB (%)", format="%.2f"),
            "obra_pct": st.column_config.NumberColumn("Obra NDVI (%)", format="%.2f"),
            "colheita_pct": st.column_config.NumberColumn("Colheita (%)", format="%.2f"),
            "cobertura_ha": st.column_config.NumberColumn("Cobertura nova (ha)", format="%.2f"),
            "classe_ndvi": "Classe NDVI",
            "area_alterada_ha": st.column_config.NumberColumn("Área (ha)", format="%.2f"),
            "google_maps": st.column_config.LinkColumn("Mapa", display_text="Abrir"),
            "tipo_indicio": "Indício", "municipio": "Município", "propriedade": "Propriedade",
            "prioridade": "Prioridade", "id": "ID",
        },
    )
with c2:
    st.subheader("Mapa dos alvos")
    if REAL:
        fmap = folium.Map(location=[s_lat, s_lon], zoom_start=12, tiles=None, control_scale=True)
    else:
        fmap = folium.Map(location=[-20.6, -54.6], zoom_start=6, tiles=None, control_scale=True)
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Esri World Imagery", name="Satélite (Esri)").add_to(fmap)
    folium.TileLayer("OpenStreetMap", name="OpenStreetMap").add_to(fmap)
    if REAL:
        minx, miny, maxx, maxy = scan_res["bbox"]
        folium.Rectangle([[miny, minx], [maxy, maxx]], color=MS_GOLD, weight=2, fill=False,
                         tooltip="Área varrida").add_to(fmap)
    for r in df.itertuples():
        folium.CircleMarker(
            [r.lat, r.lon], radius=6 + r.score / 14, color=PRIO_COLOR[r.prioridade],
            fill=True, fill_opacity=0.85, weight=2,
            tooltip=f"{r.id} • {r.prioridade} • {r.score:.1f}",
            popup=folium.Popup(
                f"<b>{r.id}</b> — {r.prioridade}<br>{r.tipo_indicio}<br>"
                f"Área {r.area_alterada_ha:.2f} ha • Score {r.score:.1f}<br>"
                f"<a href='{r.google_maps}' target='_blank'>Google Maps</a>", max_width=300),
        ).add_to(fmap)
    folium.LayerControl().add_to(fmap)
    st_folium(fmap, height=430, use_container_width=True, returned_objects=[])

# --------------------------------------------------------------------------- #
# Comparativo do local selecionado
# --------------------------------------------------------------------------- #
st.markdown("---")
st.subheader("Comparativo de 4 cenas do mesmo local")
labels = [f"{r.id} • {r.prioridade} • {r.tipo_indicio} • {r.lat:.5f}, {r.lon:.5f}" if REAL else
          f"{r.id} • {r.prioridade} • {r.municipio} — {r.propriedade}" for r in df.itertuples()]
idx = st.selectbox("Local rural", range(len(df)), format_func=lambda i: labels[i])
site = df.iloc[idx].to_dict()

s2_items, cb_items, s2_note, cb_note = [], [], "", ""
ndbi_pair = None
det_overlay = None
if REAL:
    from src.scan import crop_px
    HALF = 400.0
    bbox = scan_res["bbox"]
    raw = [crop_px(scan_res["rgb"][i], bbox, site["lat"], site["lon"], HALF) for i in range(4)]
    chips = [_up(c) for c in raw]
    dates = list(scan_res["dates"])
    fonte = "Sentinel-2 L2A (varredura, 10 m)"
    ndvi_stack = [crop_px(v, bbox, site["lat"], site["lon"], HALF) for v in scan_res["ndvi"]]
    ndbi_pair = (crop_px(scan_res["ndbi_first"], bbox, site["lat"], site["lon"], HALF),
                 crop_px(scan_res["ndbi_last"], bbox, site["lat"], site["lon"], HALF))
    ndvi_bg = raw[-1]
    ov = raw[-1].astype(np.float32).copy()
    soil = crop_px(scan_res["soil_new"], bbox, site["lat"], site["lon"], HALF)
    roof = crop_px(scan_res["roof_new"], bbox, site["lat"], site["lon"], HALF)
    ov[soil] = ov[soil] * 0.3 + np.array([255, 140, 0]) * 0.7
    ov[roof] = ov[roof] * 0.2 + np.array([230, 0, 0]) * 0.8
    det_overlay = _up(ov.astype(np.uint8))
    with st.spinner("Buscando endereço…"):
        end_info = endereco_de(site["lat"], site["lon"])
    if end_info.get("endereco"):
        site["endereco"] = end_info["endereco"]
        site["municipio"] = end_info.get("municipio") or site["municipio"]
    cb_items, cb_note = search_cbers4a_inpe(site["lat"], site["lon"], target_dates[0].isoformat(),
                                            end_date.isoformat())
else:
    chips = simulated_chips(site["seed"], site["intensity"])
    ndvi_stack = simulated_ndvi(site["seed"], site["intensity"])
    ndvi_bg = chips[-1]
    dates = [d.isoformat() for d in target_dates]
    fonte = "Simulado/Cache"
    if mode.startswith("STAC"):
        start_iso = (target_dates[0] - timedelta(days=12)).isoformat()
        end_iso = end_date.isoformat()
        (s2_items, s2_note, cb_items, cb_note, real_chips, real_dates,
         real_ndvi, real_ndbi) = stac_bundle(site["lat"], site["lon"], start_iso, end_iso, tuple(dates))
        if real_chips:
            chips, dates, fonte = real_chips, real_dates, "Sentinel-2 L2A (Planetary Computer)"
            ndvi_stack, ndbi_pair, ndvi_bg = real_ndvi, real_ndbi, real_chips[-1]
            if ndvi_on and real_ndvi is None:
                st.warning("Bandas B04/B08 indisponíveis para alguma cena: filtro NDVI não aplicado neste local.")
            site.update(score_site(chips, site["app_proxima"],
                                   real_ndvi if ndvi_on else None, ndvi_params, real_ndbi))
        else:
            st.info("Não foi possível compor 4 cenas Sentinel-2 válidas para o local; "
                    "exibindo recortes do cache simulado.")

site["fonte"] = fonte
site["datas"] = dates
diff_img, delta_pct = difference_map(chips[0], chips[-1])
site["delta_pct"] = delta_pct

if REAL:
    st.caption("Recorte de 800 m × 800 m centrado no alvo (Sentinel-2, 10 m/pixel, ampliado).")
cols = st.columns(6 if det_overlay is not None else 5)
for i in range(4):
    cols[i].image(chips[i], caption=f"Cena {i + 1} — {datetime.fromisoformat(dates[i]).strftime('%d/%m/%Y')}",
                  use_container_width=True)
cols[4].image(diff_img, caption=f"Mapa diferencial — {delta_pct:.2f}% alterado", use_container_width=True)
if det_overlay is not None:
    cols[5].image(det_overlay, caption="Detecção: vermelho = cobertura nova, laranja = terraplenagem",
                  use_container_width=True)

ndvi_class_img, ndvi_stats = None, None
if ndvi_on and ndvi_stack is not None:
    cls = classify_change(ndvi_stack, ndvi_params, *(ndbi_pair or (None, None)))
    ndvi_class_img = class_map(cls, ndvi_bg)
    ndvi_stats = {k: cls[f"{k}_pct"] for k in ("obra", "colheita", "rebrota", "indefinido")}
    ndvi_stats["classe"] = dominant_class(cls)
    ndvi_stats["ndvi_medio"] = [round(float(np.nanmean(v)), 3) for v in ndvi_stack]
    with st.expander("🌱 Série NDVI e classificação da mudança", expanded=not REAL):
        ncols = st.columns(5)
        for i in range(4):
            ncols[i].image(colorize_ndvi(ndvi_stack[i]),
                           caption=f"NDVI cena {i + 1} — média {ndvi_stats['ndvi_medio'][i]:.2f}",
                           use_container_width=True)
        ncols[4].image(ndvi_class_img, caption=f"Classificação: {ndvi_stats['classe']}", use_container_width=True)
        st.markdown(
            f"<span class='ms-badge' style='background:#C62828'>Obra {cls['obra_pct']:.2f}%</span> "
            f"<span class='ms-badge' style='background:{MS_GOLD}'>Colheita {cls['colheita_pct']:.2f}%</span> "
            f"<span class='ms-badge' style='background:{MS_GREEN}'>Plantio/rebrota {cls['rebrota_pct']:.2f}%</span> "
            f"<span class='ms-badge' style='background:#785AA0'>Indefinido {cls['indefinido_pct']:.2f}%</span>",
            unsafe_allow_html=True)

badge = PRIO_COLOR[site["prioridade"]]
cob_txt = (f" • Cobertura nova ≈ {site['cobertura_ha'] * 10_000:,.0f} m²".replace(",", ".")
           if REAL and site.get("cobertura_ha") else "")
st.markdown(
    f"""<div class="ms-card">
    <span class="ms-badge" style="background:{badge}">{site['prioridade']}</span>
    &nbsp;<b>Score {site['score']:.1f}</b> &nbsp;•&nbsp; {site['tipo_indicio']}
    &nbsp;•&nbsp; Área c/ indício ≈ {site['area_alterada_ha']:.2f} ha{cob_txt}
    {'' if REAL else f"&nbsp;•&nbsp; <b>{site['classe_ndvi']}</b>"}<br><br>
    <b>Endereço rural:</b> {site['endereco']}<br>
    <b>Coordenadas (WGS84):</b> {site['lat']:.6f}, {site['lon']:.6f}<br>
    <b>Datas das cenas:</b> {' | '.join(datetime.fromisoformat(d).strftime('%d/%m/%Y') for d in dates)}<br>
    <b>Fonte:</b> {fonte} &nbsp;•&nbsp; <a href="{site['google_maps']}" target="_blank">Abrir no Google Maps</a>
    </div>""",
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------------- #
# Alta resolução (zoom máximo) — antes × depois
# --------------------------------------------------------------------------- #
hr_pdf = None
hr_rows = []
st.markdown("### 🔎 Alta resolução — antes × depois (zoom máximo disponível)")
if not REAL:
    st.caption("Disponível no modo **Varredura real** (os alvos da demonstração são sintéticos).")
else:
    versions = hr_versions(site["lat"], site["lon"])
    if not versions:
        st.warning("Nenhuma imagem de alta resolução disponível para este ponto.")
    else:
        opts = [fmt_version(v) for v in versions]
        v_by = dict(zip(opts, versions))
        b_def, a_def = pick_before_after(versions, target_dates[0], date.fromisoformat(dates[-1]))
        h1, h2, h3 = st.columns([2, 2, 1])
        sel_b = h1.selectbox("Imagem ANTES", opts, index=opts.index(fmt_version(b_def)))
        sel_a = h2.selectbox("Imagem DEPOIS", opts, index=opts.index(fmt_version(a_def)))
        raio_hr = h3.select_slider("Zoom: raio exibido (m)", [60, 80, 120, 160, 200, 250], value=120,
                                   help="Menor raio = mais próximo do solo. A detecção é sempre feita "
                                        "numa janela fixa de 250 m para não variar com o zoom.")
        vb, va = v_by[sel_b], v_by[sel_a]
        with st.spinner("Montando mosaicos de alta resolução e detectando alterações…"):
            A, mpp, z = hr_mosaic(vb["num"], site["lat"], site["lon"], ANALYSIS_HALF_M)
            B, _, _ = hr_mosaic(va["num"], site["lat"], site["lon"], ANALYSIS_HALF_M, z)
            A_full, B_full = Image.fromarray(A), Image.fromarray(B)
            det_full = detect_changes(A_full, B_full, mpp)
        half_px = int(round(raio_hr / mpp))
        A_img, _ = crop_detection(det_full, A_full, half_px)
        B_img, det = crop_detection(det_full, det_full["aligned_after"], half_px)
        scale = max(1, int(round(760 / max(A_img.width, 1))))
        lab_b = f"ANTES • {fmt_version(vb).split(' • publ')[0]}"
        lab_a = f"DEPOIS • {fmt_version(va).split(' • publ')[0]}"
        img_b = label_image(A_img, lab_b, scale)
        img_a = annotate(B_img, det, mpp, scale=scale)
        g1, g2 = st.columns(2)
        g1.image(img_b, caption=lab_b, use_container_width=True)
        g2.image(img_a, caption=lab_a + " — alterações destacadas", use_container_width=True)
        h_px, w_px = A.shape[:2]
        visiveis = {it["n"] for it in det["items"]}
        for it in det_full["items"]:
            x0, y0, x1, y1 = it["bbox"]
            cy, cx = (y0 + y1) / 2, (x0 + x1) / 2
            it_lat = site["lat"] - (cy - h_px / 2) * mpp / 111_320.0
            it_lon = site["lon"] + (cx - w_px / 2) * mpp / (111_320.0 * np.cos(np.radians(site["lat"])))
            dist = float(np.hypot(cy - h_px / 2, cx - w_px / 2) * mpp)
            hr_rows.append({"#": it["n"], "tipo": it["tipo"], "area_m2": it["area_m2"],
                            "dist_m": round(dist), "no_zoom": it["n"] in visiveis,
                            "lat": round(it_lat, 6), "lon": round(it_lon, 6)})
        if hr_rows:
            st.dataframe(pd.DataFrame(hr_rows), hide_index=True, use_container_width=True,
                         column_config={"area_m2": st.column_config.NumberColumn("Área (m²)", format="%d"),
                                        "dist_m": st.column_config.NumberColumn("Distância do alvo (m)"),
                                        "no_zoom": st.column_config.CheckboxColumn("Visível no zoom"),
                                        "tipo": "Alteração", "lat": "Latitude", "lon": "Longitude"})
        else:
            st.info("Nenhuma cobertura nova ou solo exposto novo acima da área mínima entre as duas imagens "
                    f"(janela de análise de {ANALYSIS_HALF_M * 2:.0f} m).")
        cap_a = va.get("captura") or va["publicada"]
        aviso = ""
        if cap_a < date.fromisoformat(dates[-1]):
            aviso = (f" ⚠️ A captura submétrica mais recente ({cap_a.strftime('%d/%m/%Y')}) é anterior ao fim "
                     "da janela do Sentinel-2: obras muito recentes podem ainda não aparecer em alta resolução.")
        st.caption(f"Zoom {z} • {mpp:.2f} m/pixel servido (captura original {vb.get('resolucao_m') or '?'}–"
                   f"{va.get('resolucao_m') or '?'} m) • alinhamento automático {det['shift_px']} px • "
                   f"{ATTRIBUTION}.{aviso}")
        with st.expander(f"🕓 Linha do tempo em alta resolução ({len(versions)} capturas)"):
            tl = st.columns(4)
            for j, v in enumerate(sorted(versions, key=lambda v: v["data_ref"])):
                im, _, _ = hr_mosaic(v["num"], site["lat"], site["lon"], 120.0, z)
                tl[j % 4].image(label_image(Image.fromarray(im), v["data_ref"].strftime("%d/%m/%Y"), 1),
                                caption=fmt_version(v), use_container_width=True)
        hr_pdf = {"antes": img_b, "depois": img_a, "rotulo_antes": lab_b, "rotulo_depois": lab_a,
                  "itens": [{"tipo": r["tipo"], "area_m2": r["area_m2"], "lat": r["lat"], "lon": r["lon"]}
                            for r in hr_rows], "fonte": ATTRIBUTION}

if mode.startswith("STAC") or REAL:
    with st.expander("📚 Catálogos STAC consultados (Sentinel-2 / CBERS-4A WPM 2 m)"):
        t1, t2 = st.tabs(["Sentinel-2 L2A", "CBERS-4A WPM (INPE)"])
        with t1:
            if REAL:
                st.caption("Cenas usadas na varredura: " + ", ".join(scan_res["scene_ids"]))
            else:
                st.caption(s2_note)
                if s2_items:
                    st.dataframe(pd.DataFrame(s2_items), hide_index=True, use_container_width=True)
        with t2:
            (st.success if cb_items else st.warning)(cb_note)
            if cb_items:
                st.dataframe(pd.DataFrame(cb_items), hide_index=True, use_container_width=True)

# --------------------------------------------------------------------------- #
# Exportações
# --------------------------------------------------------------------------- #
st.markdown("---")
st.subheader("Exportar")
stamp = EMITIDO.strftime("%Y%m%d_%H%M")
export_df = df.copy()
for col in ["delta_pct", "obra_pct", "colheita_pct", "rebrota_pct", "classe_ndvi",
            "score", "prioridade", "area_alterada_ha", "fonte", "endereco", "municipio"]:
    if col in site:
        export_df.loc[idx, col] = site[col]
for i, d in enumerate(dates):
    export_df.loc[idx, f"data_cena_{i + 1}"] = d
site.setdefault("obra_pct", np.nan)
site.setdefault("colheita_pct", np.nan)
site.setdefault("rebrota_pct", np.nan)

md = export_markdown(export_df, site, months)
if hr_rows:
    md += "\n\n## Alterações em alta resolução (alvo selecionado)\n\n| # | Alteração | Área (m²) | Lat | Lon |\n" \
          "|---|---|---:|---|---|\n" + "\n".join(
              f"| {r['#']} | {r['tipo']} | {r['area_m2']} | {r['lat']:.6f} | {r['lon']:.6f} |" for r in hr_rows)
json_payload = {"emitido_em": EMITIDO.isoformat(timespec="seconds"), "janela_meses": months,
                "modo": modo, "alvos": json.loads(export_df[EXPORT_COLS].to_json(orient="records", force_ascii=False))}
if hr_rows:
    json_payload["alta_resolucao_alvo_selecionado"] = {"id": site["id"], "alteracoes": hr_rows}

e = st.columns(5)
e[0].download_button("⬇️ Markdown (.md)", md, f"fiscaliza_rural_ms_{stamp}.md", "text/markdown",
                     use_container_width=True)
e[1].download_button("⬇️ CSV (.csv)", export_df[EXPORT_COLS].to_csv(index=False).encode("utf-8-sig"),
                     f"fiscaliza_rural_ms_{stamp}.csv", "text/csv", use_container_width=True)
e[2].download_button("⬇️ JSON (.json)", json.dumps(json_payload, ensure_ascii=False, indent=2, default=str).encode("utf-8"),
                     f"fiscaliza_rural_ms_{stamp}.json", "application/json", use_container_width=True)
e[3].download_button("⬇️ Excel (.xlsx)", export_xlsx(export_df, months, EMITIDO), f"fiscaliza_rural_ms_{stamp}.xlsx",
                     "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                     use_container_width=True)
with tempfile.TemporaryDirectory() as tmp:
    pdf_path = build_pdf_report(site, dates, months, chips, delta_pct, Path(tmp) / "laudo.pdf",
                                ndvi_stack=ndvi_stack if ndvi_on else None,
                                ndvi_class_img=ndvi_class_img, ndvi_stats=ndvi_stats, issued_at=EMITIDO,
                                hr=hr_pdf)
    pdf_bytes = Path(pdf_path).read_bytes()
e[4].download_button("⬇️ Laudo PDF", pdf_bytes, f"laudo_{site['id']}_{stamp}.pdf", "application/pdf",
                     use_container_width=True)

st.caption("⚠️ Triagem indiciária por sensoriamento remoto. Os indícios estão sujeitos a confirmação "
           "por vistoria presencial e análise do órgão competente.")
