"""Integração STAC (Sentinel-2 L2A / CBERS-4A WPM) e geração de recortes.

- Sentinel-2 L2A: Microsoft Planetary Computer (STAC público, sem token).
- CBERS-4A WPM (2 m): catálogo STAC do INPE/BDC, com fallback gracioso
  (lista vazia + nota de consulta manual) se o endpoint estiver offline,
  exigir token ou estiver bloqueado pela rede.
- Recortes simulados (modo Simulado/Cache) e mapa diferencial.
"""
from __future__ import annotations

import io
import math
from datetime import date, datetime, timedelta
from typing import Iterable

import numpy as np
import requests
from PIL import Image

PC_STAC_SEARCH = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
PC_DATA_BBOX = "https://planetarycomputer.microsoft.com/api/data/v1/item/bbox"
INPE_STAC_SEARCH = "https://data.inpe.br/bdc/stac/v1/search"
CBERS_COLLECTION = "CBERS4A-WPM-L4-DN-1"
INPE_PORTAL_NOTE = (
    "Catálogo CBERS-4A WPM (INPE/BDC) indisponível no momento. "
    "Consulte manualmente em https://data.inpe.br/bdc/stac/v1/ ou no portal "
    "Brazil Data Cube (https://data.inpe.br/bdc/) / Catálogo de Imagens INPE "
    "(http://www2.dgi.inpe.br/catalogo/explore), coleção CBERS4A-WPM-L4-DN-1."
)
HTTP_TIMEOUT = 20


# --------------------------------------------------------------------------- #
# Utilidades geográficas
# --------------------------------------------------------------------------- #
def bbox_around(lat: float, lon: float, half_size_m: float = 1100.0) -> list[float]:
    """BBox [minx, miny, maxx, maxy] (WGS84) centrada no ponto."""
    dlat = half_size_m / 111_320.0
    dlon = half_size_m / (111_320.0 * max(math.cos(math.radians(lat)), 1e-6))
    return [lon - dlon, lat - dlat, lon + dlon, lat + dlat]


def _point(lat: float, lon: float) -> dict:
    return {"type": "Point", "coordinates": [lon, lat]}


def _iso_range(start_iso: str, end_iso: str) -> str:
    s = start_iso if "T" in start_iso else f"{start_iso}T00:00:00Z"
    e = end_iso if "T" in end_iso else f"{end_iso}T23:59:59Z"
    return f"{s}/{e}"


# --------------------------------------------------------------------------- #
# Sentinel-2 L2A — Planetary Computer
# --------------------------------------------------------------------------- #
def search_sentinel_stac(lat: float, lon: float, start_iso: str, end_iso: str,
                         max_cloud: float = 35, limit: int = 50) -> tuple[list[dict], str]:
    """Busca cenas Sentinel-2 L2A que cobrem o ponto (nuvens < max_cloud %).

    Retorna (itens, nota). Cada item: id, datetime, cloud_cover, platform, tile, preview.
    """
    body = {
        "collections": ["sentinel-2-l2a"],
        "intersects": _point(lat, lon),
        "datetime": _iso_range(start_iso, end_iso),
        "query": {"eo:cloud_cover": {"lt": max_cloud}},
        "sortby": [{"field": "properties.datetime", "direction": "asc"}],
        "limit": limit,
    }
    try:
        r = requests.post(PC_STAC_SEARCH, json=body, timeout=HTTP_TIMEOUT)
        r.raise_for_status()
        feats = r.json().get("features", [])
    except Exception as exc:  # noqa: BLE001
        return [], f"Planetary Computer indisponível: {exc.__class__.__name__}: {exc}"

    items = []
    for f in feats:
        p = f.get("properties", {})
        assets = f.get("assets", {})
        items.append({
            "fonte": "Sentinel-2 L2A (10 m)",
            "id": f.get("id"),
            "datetime": p.get("datetime"),
            "cloud_cover": round(float(p.get("eo:cloud_cover", 0.0)), 2),
            "platform": p.get("platform"),
            "tile": p.get("s2:mgrs_tile"),
            "baseline": p.get("s2:processing_baseline"),
            "preview": (assets.get("rendered_preview") or {}).get("href"),
        })
    items.sort(key=lambda x: x["datetime"] or "")
    return items, f"{len(items)} cena(s) Sentinel-2 L2A com nuvens < {max_cloud}%."


def local_cloud_fraction(arr: np.ndarray) -> float:
    """Fração de pixels brilhantes e pouco saturados (nuvem/névoa) no recorte TCI."""
    a = arr.astype(np.int16)
    bright = a.min(axis=2) > 175
    low_sat = (a.max(axis=2) - a.min(axis=2)) < 40
    return float((bright & low_sat).mean())


def fetch_sentinel_chip(item_id: str, lat: float, lon: float, size: int = 220,
                        half_size_m: float = 1100.0,
                        max_local_cloud: float = 0.05) -> np.ndarray | None:
    """Recorte RGB (visual/TCI) via Data API do Planetary Computer.

    Retorna None se falhar, se o recorte vier vazio (nodata) ou com nuvem local
    acima de `max_local_cloud` (o filtro eo:cloud_cover vale para a cena inteira).
    """
    minx, miny, maxx, maxy = bbox_around(lat, lon, half_size_m)
    url = f"{PC_DATA_BBOX}/{minx:.6f},{miny:.6f},{maxx:.6f},{maxy:.6f}/{size}x{size}.png"
    params = {
        "collection": "sentinel-2-l2a",
        "item": item_id,
        "assets": "visual",
        "asset_bidx": "visual|1,2,3",
        "nodata": "0",
    }
    try:
        r = requests.get(url, params=params, timeout=HTTP_TIMEOUT)
        r.raise_for_status()
        img = Image.open(io.BytesIO(r.content)).convert("RGB")
        arr = np.asarray(img, dtype=np.uint8)
        if arr.mean() < 3 or (arr.max(axis=2) < 5).mean() > 0.05:  # vazio / nodata
            return None
        if local_cloud_fraction(arr) > max_local_cloud:  # nuvem sobre o alvo
            return None
        return arr
    except Exception:  # noqa: BLE001
        return None


def fetch_sentinel_bands(item_id: str, lat: float, lon: float, size: int = 220,
                         half_size_m: float = 1100.0,
                         baseline: str | None = None) -> dict | None:
    """Bandas B04 (red), B08 (nir) e B11 (swir) em reflectância [0..1] + NDVI/NDBI.

    Usa o formato .npy da Data API (sem dependências extras). Desconta o offset
    de +1000 aplicado pela ESA a partir do processing baseline 04.00.
    """
    minx, miny, maxx, maxy = bbox_around(lat, lon, half_size_m)
    url = f"{PC_DATA_BBOX}/{minx:.6f},{miny:.6f},{maxx:.6f},{maxy:.6f}/{size}x{size}.npy"
    params = [("collection", "sentinel-2-l2a"), ("item", item_id),
              ("assets", "B04"), ("assets", "B08"), ("assets", "B11")]
    try:
        r = requests.get(url, params=params, timeout=HTTP_TIMEOUT)
        r.raise_for_status()
        arr = np.load(io.BytesIO(r.content), allow_pickle=False)
    except Exception:  # noqa: BLE001
        return None
    if arr.ndim != 3 or arr.shape[0] < 3:
        return None
    offset = 1000.0 if (baseline is None or str(baseline) >= "04.00") else 0.0
    bands = np.clip((arr[:3].astype(np.float32) - offset) / 10_000.0, 0, 1.5)
    red, nir, swir = bands
    from src.ndvi import ndbi, ndvi  # import local evita ciclo
    return {"red": red, "nir": nir, "swir": swir,
            "ndvi": ndvi(red, nir), "ndbi": ndbi(swir, nir)}


def pick_items_for_dates(items: list[dict], target_dates: Iterable[date]) -> list[dict | None]:
    """Escolhe, para cada data-alvo, a cena mais próxima (sem repetir quando possível)."""
    chosen: list[dict | None] = []
    used: set[str] = set()
    for td in target_dates:
        best, best_d = None, None
        for it in items:
            try:
                dt = datetime.fromisoformat(it["datetime"].replace("Z", "+00:00")).date()
            except Exception:  # noqa: BLE001
                continue
            d = abs((dt - td).days) + (1000 if it["id"] in used else 0)
            if best_d is None or d < best_d:
                best, best_d = it, d
        if best is not None:
            used.add(best["id"])
        chosen.append(best)
    return chosen


# --------------------------------------------------------------------------- #
# CBERS-4A WPM — INPE / BDC
# --------------------------------------------------------------------------- #
def search_cbers4a_inpe(lat: float, lon: float, start_iso: str, end_iso: str,
                        limit: int = 50, token: str | None = None) -> tuple[list[dict], str]:
    """Consulta o catálogo STAC do INPE/BDC (CBERS-4A WPM 2 m).

    Fallback gracioso: se o endpoint não responder, exigir token ou falhar,
    retorna ([], nota com orientação para consulta manual no portal INPE).
    """
    body = {
        "collections": [CBERS_COLLECTION],
        "intersects": _point(lat, lon),
        "datetime": _iso_range(start_iso, end_iso),
        "limit": limit,
    }
    headers = {"x-api-key": token} if token else {}
    try:
        r = requests.post(INPE_STAC_SEARCH, json=body, headers=headers, timeout=HTTP_TIMEOUT)
        if r.status_code in (401, 403):
            return [], "Catálogo INPE exige autenticação (token BDC). " + INPE_PORTAL_NOTE
        r.raise_for_status()
        feats = r.json().get("features", [])
    except Exception as exc:  # noqa: BLE001
        return [], f"{INPE_PORTAL_NOTE} (detalhe: {exc.__class__.__name__})"

    items = []
    for f in feats:
        p = f.get("properties", {})
        assets = f.get("assets", {})
        thumb = (assets.get("thumbnail") or {}).get("href")
        items.append({
            "fonte": "CBERS-4A WPM (2 m)",
            "id": f.get("id"),
            "datetime": p.get("datetime"),
            "cloud_cover": p.get("eo:cloud_cover") or p.get("cloud_cover"),
            "platform": p.get("platform", "CBERS-4A"),
            "tile": p.get("bdc:tiles") or p.get("path_row"),
            "preview": thumb,
        })
    items.sort(key=lambda x: x["datetime"] or "")
    if not items:
        return [], "Nenhuma cena CBERS-4A WPM no período. " + INPE_PORTAL_NOTE
    return items, f"{len(items)} cena(s) CBERS-4A WPM encontradas no INPE/BDC."


# --------------------------------------------------------------------------- #
# Datas da janela
# --------------------------------------------------------------------------- #
def four_month_dates(end_dt: date | datetime | None = None, months: int = 4) -> list[date]:
    """4 datas igualmente espaçadas cobrindo os últimos `months` meses (default 4)."""
    if end_dt is None:
        end_dt = date.today()
    if isinstance(end_dt, datetime):
        end_dt = end_dt.date()
    span_days = int(round(months * 30.44))
    start = end_dt - timedelta(days=span_days)
    step = span_days / 3.0
    return [start + timedelta(days=int(round(i * step))) for i in range(4)]


# --------------------------------------------------------------------------- #
# Recortes simulados + mapa diferencial
# --------------------------------------------------------------------------- #
_PASTURE = np.array([
    (106, 142, 62), (126, 150, 70), (150, 140, 90), (88, 120, 55),
    (170, 155, 105), (96, 132, 74), (138, 128, 80),
], dtype=np.float32)
_PASTURE_NDVI = np.array([0.55, 0.52, 0.40, 0.62, 0.35, 0.58, 0.42], dtype=np.float32)
_CROP_RGB = np.array((64, 128, 44), dtype=np.float32)      # lavoura em pico
_STRAW_RGB = np.array((196, 176, 128), dtype=np.float32)   # palhada pós-colheita


def _synthetic_scene(seed: int, step_idx: int, intensity: float,
                     size: int = 220) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cena sintética: (rgb uint8, ndvi float32, máscara de obra bool)."""
    rng = np.random.default_rng(seed)
    img = np.zeros((size, size, 3), dtype=np.float32)
    nd = np.zeros((size, size), dtype=np.float32)

    # Talhões / pastagens
    n = rng.integers(3, 6)
    xs = np.sort(rng.choice(np.arange(20, size - 20), n - 1, replace=False))
    ys = np.sort(rng.choice(np.arange(20, size - 20), n - 1, replace=False))
    xb = [0, *xs.tolist(), size]
    yb = [0, *ys.tolist(), size]
    parcels = []
    for i in range(len(yb) - 1):
        for j in range(len(xb) - 1):
            k = rng.integers(len(_PASTURE))
            img[yb[i]:yb[i + 1], xb[j]:xb[j + 1]] = _PASTURE[k]
            nd[yb[i]:yb[i + 1], xb[j]:xb[j + 1]] = _PASTURE_NDVI[k]
            parcels.append((yb[i], yb[i + 1], xb[j], xb[j + 1]))

    # Mata ciliar / reserva
    cx, cy, r = rng.integers(0, size), rng.integers(0, size), rng.integers(25, 50)
    yy, xx = np.mgrid[0:size, 0:size]
    forest = (xx - cx) ** 2 + (yy - cy) ** 2 < r ** 2
    img[forest] = (52, 86, 40)
    nd[forest] = 0.82

    # Estrada vicinal (terra)
    a, b = rng.uniform(-0.8, 0.8), rng.uniform(0.2, 0.8) * size
    road = np.abs(yy - (a * xx + b)) < 2.2

    # Lavouras com colheita ao longo da janela (gerador separado: não altera o resto)
    hrng = np.random.default_rng(seed + 7)
    if hrng.random() < 0.55:
        n_crop = int(hrng.integers(1, 4))
        for ci in hrng.choice(len(parcels), size=min(n_crop, len(parcels)), replace=False):
            y0, y1, x0, x1 = parcels[ci]
            sl = (slice(y0, y1), slice(x0, x1))
            harvest_step = int(hrng.integers(1, 4))
            straw_ndvi = 0.22 + float(hrng.uniform(-0.04, 0.04))  # sorteado sempre (determinístico)
            region = np.zeros((size, size), dtype=bool)
            region[sl] = True
            region &= ~forest
            if step_idx < harvest_step:
                img[region] = _CROP_RGB
                nd[region] = 0.80 - 0.04 * step_idx
            else:
                img[region] = _STRAW_RGB
                nd[region] = straw_ndvi
            # linhas de plantio
            stripes = region & ((yy + xx) % 7 == 0)
            img[stripes] *= 0.9

    img[road] = (186, 156, 116)
    nd[road] = 0.10

    # Textura base (fixa por seed)
    img += rng.normal(0, 6, img.shape).astype(np.float32)
    nd += rng.normal(0, 0.02, nd.shape).astype(np.float32)

    # Variação sazonal leve + ruído de aquisição (por cena)
    srng = np.random.default_rng(seed * 31 + step_idx)
    img *= 1.0 + 0.025 * step_idx
    img += srng.normal(0, 3, img.shape).astype(np.float32)
    nd -= 0.015 * step_idx  # avanço da seca
    nd += srng.normal(0, 0.015, nd.shape).astype(np.float32)

    # Obra (cresce ao longo das cenas)
    mask = np.zeros((size, size), dtype=bool)
    intensity = float(np.clip(intensity, 0.0, 1.0))
    if intensity > 0.02 and step_idx > 0:
        full_w = int(10 + 30 * intensity)  # até ~13 ha a 10 m/px (galpão/silo/sede/pátio)
        full_h = int(8 + 24 * intensity)
        ox = int(rng.integers(10, max(11, size - full_w - 10)))
        oy = int(rng.integers(10, max(11, size - full_h - 10)))
        frac = {1: 0.45, 2: 0.8, 3: 1.0}.get(step_idx, 1.0)
        w, h = max(4, int(full_w * frac)), max(4, int(full_h * frac))
        # Solo exposto / terraplenagem
        img[oy:oy + h, ox:ox + w] = (198, 120, 78)
        nd[oy:oy + h, ox:ox + w] = 0.08
        mask[oy:oy + h, ox:ox + w] = True
        if step_idx >= 2:  # fundações / pátio
            fw, fh = max(3, w // 2), max(3, h // 3)
            img[oy + 3:oy + 3 + fh, ox + 3:ox + 3 + fw] = (150, 150, 150)
            nd[oy + 3:oy + 3 + fh, ox + 3:ox + 3 + fw] = 0.04
        if step_idx >= 3:  # coberturas (galpões)
            k = 1 + int(3 * intensity)
            for i in range(k):
                gx = ox + 4 + i * max(6, w // (k + 1))
                gy = oy + h // 2
                gw, gh = max(4, w // (k + 2)), max(4, h // 3)
                img[gy:gy + gh, gx:gx + gw] = (225, 228, 232) if i % 2 == 0 else (120, 150, 185)
                nd[gy:gy + gh, gx:gx + gw] = 0.02
        # Acesso novo até a estrada
        img[oy + h // 2:oy + h // 2 + 3, max(0, ox - 15):ox] = (190, 150, 110)
        nd[oy + h // 2:oy + h // 2 + 3, max(0, ox - 15):ox] = 0.10
        mask[oy + h // 2:oy + h // 2 + 3, max(0, ox - 15):ox] = True

    return (np.clip(img, 0, 255).astype(np.uint8),
            np.clip(nd, -1, 1).astype(np.float32), mask)


def generate_chip_and_mask(seed: int, step_idx: int, intensity: float,
                           size: int = 220) -> tuple[np.ndarray, np.ndarray]:
    """Gera recorte RGB sintético (paisagem rural) e máscara de alteração (obra).

    step_idx: 0..3 (cena 1 a 4). intensity: 0..1 (porte da obra).
    Alguns locais (por seed) também têm talhões colhidos ao longo da janela,
    o que gera alteração visual que NÃO é obra (o filtro NDVI separa).
    """
    rgb, _, mask = _synthetic_scene(seed, step_idx, intensity, size)
    return rgb, mask


def generate_ndvi_chip(seed: int, step_idx: int, intensity: float,
                       size: int = 220) -> np.ndarray:
    """NDVI sintético coerente com `generate_chip_and_mask`."""
    return _synthetic_scene(seed, step_idx, intensity, size)[1]


def difference_map(chip_a: np.ndarray, chip_b: np.ndarray,
                   threshold: float = 38.0) -> tuple[np.ndarray, float]:
    """Mapa diferencial entre duas cenas.

    Retorna (imagem RGB com alterações em vermelho sobre fundo cinza, % de alteração).
    """
    a = chip_a.astype(np.float32)
    b = chip_b.astype(np.float32)
    if a.shape != b.shape:
        b = np.asarray(Image.fromarray(chip_b).resize((a.shape[1], a.shape[0])), dtype=np.float32)
    # Normaliza brilho global (reduz efeito sazonal/iluminação)
    b = b * (a.mean() / max(b.mean(), 1e-6))
    diff = np.abs(a - b).mean(axis=2)
    changed = diff > threshold
    pct = float(changed.mean() * 100.0)

    gray = b.mean(axis=2, keepdims=True)
    base = np.repeat(gray * 0.55 + 60, 3, axis=2)
    out = base.copy()
    strength = np.clip((diff - threshold) / 60.0, 0.35, 1.0)[..., None]
    red = np.array([220, 30, 30], dtype=np.float32)
    out = np.where(changed[..., None], base * (1 - strength) + red * strength, out)
    return np.clip(out, 0, 255).astype(np.uint8), round(pct, 2)


def to_pil(arr: np.ndarray) -> Image.Image:
    return Image.fromarray(arr.astype(np.uint8))
