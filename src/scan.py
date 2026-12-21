"""Varredura real de área com Sentinel-2 L2A para achar indícios de obra.

Fluxo:
1. Para cada uma das 4 datas-alvo da janela, escolhe a cena Sentinel-2 com
   menos nuvem SOBRE A ÁREA (máscara SCL), no mesmo tile MGRS.
2. Baixa B02, B03, B04, B08, B11 e SCL do recorte (10 m) pela Data API do
   Planetary Computer (formato .npy, sem GDAL).
3. Detecta por pixel:
   - COBERTURA NOVA: telhado claro e pouco saturado na última cena que não
     existia na primeira (galpões, barracões, silos metálicos);
   - OBRA NDVI: supressão de vegetação com superfície exposta (src.ndvi),
     já descontando colheita/manejo de talhão;
4. Agrupa em manchas conectadas, descarta área urbana consolidada e devolve
   uma lista de alvos com coordenadas, área, área de cobertura e score.
"""
from __future__ import annotations

import io
import math
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta

import numpy as np
import requests
from scipy import ndimage

from src.ndvi import NDVIParams, classify_change, ndvi as _ndvi
from src.stac_cbers import PC_DATA_BBOX, bbox_around, search_sentinel_stac

BANDS = ["B02", "B03", "B04", "B08", "B11", "SCL"]
SCL_OK = {4, 5, 6, 7, 11}  # vegetação, solo, água, não classificado, neve
HTTP_TIMEOUT = 120


def _fetch_npy(item_id: str, bbox: list[float], size: int, assets: list[str]) -> np.ndarray | None:
    minx, miny, maxx, maxy = bbox
    url = f"{PC_DATA_BBOX}/{minx:.6f},{miny:.6f},{maxx:.6f},{maxy:.6f}/{size}x{size}.npy"
    params = [("collection", "sentinel-2-l2a"), ("item", item_id), ("resampling", "nearest")]
    params += [("assets", a) for a in assets]
    try:
        r = requests.get(url, params=params, timeout=HTTP_TIMEOUT)
        r.raise_for_status()
        return np.load(io.BytesIO(r.content), allow_pickle=False)
    except Exception:  # noqa: BLE001
        return None


def local_valid_fraction(item: dict, bbox: list[float], size: int = 150) -> float:
    """Fração de pixels sem nuvem/sombra/nodata no recorte (SCL em baixa resolução)."""
    a = _fetch_npy(item["id"], bbox, size, ["SCL"])
    if a is None:
        return 0.0
    scl, mask = a[0], a[-1] > 0
    return float((np.isin(scl, list(SCL_OK)) & mask).mean())


def fetch_scene(item: dict, bbox: list[float], size: int) -> dict | None:
    a = _fetch_npy(item["id"], bbox, size, BANDS)
    if a is None or a.shape[0] < len(BANDS):
        return None
    baseline = item.get("baseline")
    offset = 1000.0 if (baseline is None or str(baseline) >= "04.00") else 0.0
    refl = np.clip((a[:5].astype(np.float32) - offset) / 10_000.0, 0, 1.5)
    b2, b3, b4, b8, b11 = refl
    scl = a[5]
    nodata = a[-1] == 0
    cloud = ~np.isin(scl, list(SCL_OK)) & ~nodata
    # A SCL confunde telhado metálico muito claro com nuvem (classes 8/9/1). Nuvem real
    # ocupa hectares; manchas pequenas e isoladas de "nuvem" voltam a ser válidas.
    lab, n = ndimage.label(cloud)
    if n:
        sizes = ndimage.sum(cloud, lab, np.arange(1, n + 1))
        small = np.isin(lab, np.arange(1, n + 1)[sizes < 150])  # < 1,5 ha a 10 m
        cloud &= ~small
    valid = ~cloud & ~nodata
    return {"date": item["datetime"][:10], "id": item["id"], "b2": b2, "b3": b3, "b4": b4,
            "b8": b8, "b11": b11, "valid": valid,
            "ndvi": _ndvi(b4, b8),
            "ndbi": np.clip((b11 - b8) / np.maximum(b11 + b8, 1e-6), -1, 1)}


def choose_scenes(lat: float, lon: float, bbox: list[float], targets: list[date],
                  tolerance_days: int = 20, min_valid: float = 0.85) -> tuple[list[dict], str]:
    """Escolhe 1 cena por data-alvo (mesmo tile, menos nuvem local, mais próxima)."""
    wide = max(tolerance_days, 50)
    start = (min(targets) - timedelta(days=wide)).isoformat()
    end = (max(targets) + timedelta(days=tolerance_days)).isoformat()
    items, note = search_sentinel_stac(lat, lon, start, end, max_cloud=70, limit=300)
    if not items:
        return [], note
    tiles = [it["tile"] for it in items]
    tile = max(set(tiles), key=tiles.count)
    items = [it for it in items if it["tile"] == tile]
    frac_cache: dict[str, float] = {}

    def valid(its: list[dict]) -> list[float]:
        todo = [it for it in its if it["id"] not in frac_cache]
        with ThreadPoolExecutor(6) as ex:
            for it, fr in zip(todo, ex.map(lambda it: local_valid_fraction(it, bbox), todo)):
                frac_cache[it["id"]] = fr
        return [frac_cache[it["id"]] for it in its]

    chosen, used = [], set()
    for k, td in enumerate(targets):
        best = None
        # tolerância crescente; na estação chuvosa pode ser preciso recuar mais
        for tol in (tolerance_days, wide):
            cands = [it for it in items if it["id"] not in used and
                     abs((date.fromisoformat(it["datetime"][:10]) - td).days) <= tol and
                     (not chosen or it["datetime"] > chosen[-1]["datetime"])]
            cands.sort(key=lambda it: (it["cloud_cover"] > 40,
                                       abs((date.fromisoformat(it["datetime"][:10]) - td).days)))
            cands = cands[:8]
            if not cands:
                continue
            fracs = valid(cands)
            best = next((it for it, fr in zip(cands, fracs) if fr >= min_valid), None)
            if best is None:
                i = int(np.argmax(fracs))
                best = cands[i] if fracs[i] >= 0.5 else None
            if best is not None:
                break
        if best is None:
            return [], f"Sem cena limpa até {wide} dias de {td.isoformat()} (tile {tile})."
        used.add(best["id"])
        chosen.append(best)
    chosen.sort(key=lambda it: it["datetime"])
    return chosen, f"4 cenas do tile {tile} com nuvem local mascarada (SCL)."


def _roof(s: dict, bright: float, max_rel_spread: float, max_ndvi: float = 0.10) -> np.ndarray:
    """Telhado: muito claro no visível, espectro "plano" (pouca cor) e sem vegetação.

    A dispersão entre B02/B03/B04 é medida RELATIVA ao brilho: um telhado metálico
    com 0,45 de reflectância varia ~0,15 entre bandas, enquanto palhada seca (~0,15)
    é avermelhada (B04 ≈ 2×B02) e tem NDVI >= 0,2.
    """
    vis = np.stack([s["b2"], s["b3"], s["b4"]])
    mean = vis.mean(0)
    rel = (vis.max(0) - vis.min(0)) / np.maximum(mean, 1e-6)
    return (mean >= bright) & (rel <= max_rel_spread) & (s["ndvi"] < max_ndvi)


def _box_mean(mask: np.ndarray, k: int) -> np.ndarray:
    return ndimage.uniform_filter(mask.astype(np.float32), size=k, mode="nearest")


def detect(scenes: list[dict], bbox: list[float], params: NDVIParams | None = None,
           roof_bright: float = 0.18, roof_spread: float = 0.50,
           min_area_ha: float = 0.1, urban_texture: float = 0.010, group_px: int = 2,
           urban_buffer_m: float = 500.0, cloud_buffer_px: int = 3) -> dict:
    """Detecta indícios de obra entre a 1ª e a 4ª cena. Retorna máscaras e alvos."""
    p = params or NDVIParams()
    h, w = scenes[0]["ndvi"].shape
    # buffer em volta de nuvem/sombra: bordas de nuvem e névoa clareiam pixels (falso telhado)
    valid = np.logical_and.reduce([ndimage.binary_erosion(s["valid"], iterations=cloud_buffer_px,
                                                          border_value=1) for s in scenes])

    # Cobertura nova (telhado claro) — exige ausência na 1ª cena (com tolerância de 1 px)
    roof_first = _roof(scenes[0], roof_bright * 0.8, roof_spread * 1.2, 0.15)
    roof_last = _roof(scenes[-1], roof_bright, roof_spread)
    # persistência: telhado precisa aparecer também na 3ª cena (descarta reflexo/névoa pontual)
    roof_prev = _roof(scenes[-2], roof_bright * 0.85, roof_spread * 1.2, 0.15)
    persist = roof_last & ndimage.binary_dilation(roof_prev, iterations=1) & valid
    old_near = ndimage.binary_dilation(roof_first, iterations=1)
    core = persist & ~old_near
    # nível de objeto: edificação que já existia e só clareou (ângulo solar, telhado molhado)
    # não é obra; ampliação só conta se a parte nova tiver >= ~1.000 m² (10 px)
    lab_p, n_p = ndimage.label(persist, structure=np.ones((3, 3), bool))
    if n_p:
        ids_p = np.arange(1, n_p + 1)
        tot = ndimage.sum(persist, lab_p, ids_p)
        new_px = ndimage.sum(core, lab_p, ids_p)
        keep = ids_p[(new_px / np.maximum(tot, 1) >= 0.7) | (new_px >= 10)]
        core &= np.isin(lab_p, keep)
    # Crescimento de região: pixels mistos da borda do telhado (10 m) que clarearam muito
    vis0 = (scenes[0]["b2"] + scenes[0]["b3"] + scenes[0]["b4"]) / 3
    vis1 = (scenes[-1]["b2"] + scenes[-1]["b3"] + scenes[-1]["b4"]) / 3
    brighter = ((vis1 - vis0) >= 0.10) & (scenes[-1]["ndvi"] < 0.15) & valid
    roof_new = core.copy()
    if core.any():
        roof_new = ndimage.binary_propagation(core, mask=core | brighter,
                                              structure=np.ones((3, 3), bool))

    # Supressão de vegetação / terraplenagem (regras NDVI + escala, src.ndvi)
    stack = [np.where(valid, s["ndvi"], np.nan) for s in scenes]
    stack = [np.nan_to_num(v, nan=0.0) for v in stack]
    cls = classify_change(stack, p, scenes[0]["ndbi"], scenes[-1]["ndbi"])
    soil_new = cls["obra"] & valid

    # Área urbana consolidada (já construída na 1ª cena): fora do escopo rural
    px_m0 = (bbox[3] - bbox[1]) * 111_320.0 / h
    # textura local: cidade (telhado + árvore + rua a cada 10 m) é muito mais heterogênea que talhão
    vis_f = vis0.astype(np.float32)
    m3 = ndimage.uniform_filter(vis_f, 3)
    sd3 = np.sqrt(np.maximum(ndimage.uniform_filter(vis_f ** 2, 3) - m3 ** 2, 0))
    urban_core = ndimage.uniform_filter(sd3, 41) > urban_texture  # ~400 m
    lab_u, nu = ndimage.label(urban_core)
    if nu:  # só manchas de cidade/vila (> 25 ha), não sedes de fazenda isoladas
        sizes = ndimage.sum(urban_core, lab_u, np.arange(1, nu + 1)) * px_m0 ** 2 / 10_000
        urban_core = np.isin(lab_u, np.arange(1, nu + 1)[sizes > 25])
    it = int(round(urban_buffer_m / px_m0))
    urban = ndimage.binary_dilation(urban_core, iterations=it) if it and urban_core.any() else urban_core

    obra = (roof_new | soil_new) & ~urban
    # agrupa partes da mesma obra (telhado, pátio, acesso) separadas por até ~30 m
    grupos, n = ndimage.label(ndimage.binary_dilation(obra, iterations=group_px),
                              structure=np.ones((3, 3), bool))
    lab = np.where(obra, grupos, 0)
    minx, miny, maxx, maxy = bbox
    px_m = (maxy - miny) * 111_320.0 / h
    px_ha = px_m * px_m / 10_000.0

    targets = []
    if n:
        ids = np.arange(1, n + 1)
        areas = ndimage.sum(lab > 0, lab, ids) * px_ha
        roof_ha = ndimage.sum(roof_new, lab, ids) * px_ha
        drop = ndimage.mean(stack[0] - stack[-1], lab, ids)
        slices = ndimage.find_objects(lab)
        coms = ndimage.center_of_mass(lab > 0, lab, ids)
        edge = np.zeros_like(lab, bool)
        edge[[0, -1], :] = edge[:, [0, -1]] = True
        touch_invalid = ndimage.maximum(ndimage.binary_dilation(~valid, iterations=2) | edge, lab, ids)
        for i, k in enumerate(ids):
            a, r_ha = float(areas[i]), float(roof_ha[i])
            if touch_invalid[i]:
                continue
            if a == 0 or (a < min_area_ha and r_ha < 0.02):
                continue
            if a > 40:  # manchas enormes = agricultura/queimada, não obra pontual
                continue
            sl = slices[i]
            bh, bw = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
            fill = a / max(bh * bw * px_ha, 1e-6)
            if r_ha < 0.02 and (fill < 0.30 or float(drop[i]) < 0.20):
                continue  # terraplenagem sem telhado precisa ser compacta e com perda clara
            cy, cx = coms[i]
            lat = maxy - (cy + 0.5) / h * (maxy - miny)
            lon = minx + (cx + 0.5) / w * (maxx - minx)
            s_roof = min(r_ha / 0.10, 1.0) * 55   # 1.000 m² de cobertura nova já é forte
            s_area = min(a / 1.0, 1.0) * 15
            s_drop = min(max(float(drop[i]), 0.0) / 0.35, 1.0) * 20
            s_comp = 10.0 if fill >= 0.35 else 0.0
            score = round(s_roof + s_area + s_drop + s_comp, 1)
            prio = "P1 Alta" if score >= 65 else ("P2 Média" if score >= 40 else "P3 Baixa")
            tipo = ("Cobertura nova + terraplenagem" if r_ha >= 0.02 and a - r_ha >= 0.1
                    else "Cobertura nova (galpão/edificação)" if r_ha >= 0.02
                    else "Terraplenagem / supressão de vegetação")
            targets.append({
                "lat": round(lat, 6), "lon": round(lon, 6), "area_ha": round(a, 2),
                "cobertura_ha": round(r_ha, 3), "queda_ndvi": round(float(drop[i]), 3),
                "compacidade": round(fill, 2), "tipo_indicio": tipo, "score": score,
                "prioridade": prio, "bbox_px": (sl[0].start, sl[1].start, sl[0].stop, sl[1].stop),
            })
    targets.sort(key=lambda t: t["score"], reverse=True)
    return {"targets": targets, "roof_new": roof_new, "soil_new": soil_new, "urban": urban,
            "valid": valid, "colheita": cls["colheita"] & valid, "px_m": px_m,
            "valid_pct": round(float(valid.mean() * 100), 1)}


def scan_area(lat: float, lon: float, radius_km: float, targets: list[date],
              params: NDVIParams | None = None) -> dict:
    """Varre um quadrado de lado 2*radius_km centrado no ponto."""
    half = radius_km * 1000.0
    bbox = bbox_around(lat, lon, half)
    size = int(min(2400, max(200, round(2 * half / 10.0))))
    scenes_meta, note = choose_scenes(lat, lon, bbox, targets)
    if len(scenes_meta) != 4:
        return {"ok": False, "note": note, "targets": []}
    with ThreadPoolExecutor(4) as ex:
        scenes = list(ex.map(lambda it: fetch_scene(it, bbox, size), scenes_meta))
    if any(s is None for s in scenes):
        return {"ok": False, "note": "Falha ao baixar bandas de alguma cena.", "targets": []}
    det = detect(scenes, bbox, params)
    det.update(ok=True, note=note, bbox=bbox, dates=[s["date"] for s in scenes],
               scene_ids=[s["id"] for s in scenes],
               rgb=[_rgb(s) for s in scenes],
               ndvi=[s["ndvi"].astype(np.float32) for s in scenes],
               ndbi_first=scenes[0]["ndbi"], ndbi_last=scenes[-1]["ndbi"])
    return det


def _rgb(s: dict, gain: float = 3.2) -> np.ndarray:
    rgb = np.stack([s["b4"], s["b3"], s["b2"]], axis=-1) * gain
    return (np.clip(rgb, 0, 1) ** (1 / 1.2) * 255).astype(np.uint8)


def crop_px(arr: np.ndarray, bbox: list[float], lat: float, lon: float, half_m: float) -> np.ndarray:
    """Recorte centrado em (lat, lon) de uma imagem da varredura."""
    h, w = arr.shape[:2]
    minx, miny, maxx, maxy = bbox
    cy = (maxy - lat) / (maxy - miny) * h
    cx = (lon - minx) / (maxx - minx) * w
    r = half_m / ((maxy - miny) * 111_320.0 / h)
    y0, y1 = int(max(0, cy - r)), int(min(h, cy + r))
    x0, x1 = int(max(0, cx - r)), int(min(w, cx + r))
    return arr[y0:y1, x0:x1]


def km_to_deg(lat: float, km: float) -> tuple[float, float]:
    return km / 111.32, km / (111.32 * math.cos(math.radians(lat)))
