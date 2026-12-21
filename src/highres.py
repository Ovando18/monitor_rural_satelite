"""Imagens submétricas históricas (Esri World Imagery Wayback) e detecção de mudança.

- Lista de versões: catálogo público do Wayback (config JSON no S3 da Esri).
- Para um ponto, descobre as versões DISTINTAS do bloco (hash do tile) e a data
  real de CAPTURA de cada uma (serviço de metadados: data, sensor, resolução).
- Monta mosaico centrado no ponto no maior zoom disponível (z18/z17).
- Compara duas capturas: alinha (correlação de fase), detecta coberturas novas
  (telhados), solo exposto novo (terraplenagem) e supressão de vegetação, e
  desenha caixas com a área em m².

Uso sujeito aos termos da Esri (atribuição: "Esri, Maxar, Earthstar Geographics,
Vantor e comunidade de usuários GIS").
"""
from __future__ import annotations

import hashlib
import io
import json
import math
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime
from functools import lru_cache

import numpy as np
import requests
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

WAYBACK_CONFIG = "https://s3-us-west-2.amazonaws.com/config.maptiles.arcgis.com/waybackconfig.json"
ATTRIBUTION = "Esri World Imagery Wayback (Esri, Maxar, Vantor, Earthstar Geographics)"
HTTP_TIMEOUT = 25
_session = requests.Session()
_session.headers["User-Agent"] = "fiscaliza-rural-ms/1.0"


# --------------------------------------------------------------------------- #
# Catálogo e blocos (tiles)
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=1)
def releases() -> list[dict]:
    """Versões do Wayback, da mais recente para a mais antiga."""
    cfg = _session.get(WAYBACK_CONFIG, timeout=HTTP_TIMEOUT).json()
    out = []
    for k, v in cfg.items():
        title = v.get("itemTitle", "")
        try:
            pub = datetime.strptime(title[-11:-1], "%Y-%m-%d").date()
        except ValueError:
            continue
        out.append({"num": int(k), "published": pub, "url": v["itemURL"],
                    "metadata": v.get("metadataLayerUrl")})
    out.sort(key=lambda r: r["published"], reverse=True)
    return out


def _release(num: int) -> dict:
    for r in releases():
        if r["num"] == num:
            return r
    raise KeyError(num)


def tile_xy(lat: float, lon: float, z: int) -> tuple[float, float]:
    n = 2 ** z
    x = (lon + 180.0) / 360.0 * n
    y = (1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n
    return x, y


def meters_per_px(lat: float, z: int) -> float:
    return 156_543.03392 * math.cos(math.radians(lat)) / (2 ** z)


@lru_cache(maxsize=4096)
def fetch_tile(num: int, z: int, row: int, col: int) -> bytes | None:
    url = _release(num)["url"].format(level=z, row=row, col=col)
    try:
        r = _session.get(url, timeout=HTTP_TIMEOUT)
    except Exception:  # noqa: BLE001
        return None
    if r.status_code != 200 or not r.headers.get("content-type", "").startswith("image"):
        return None
    return r.content


def max_zoom(lat: float, lon: float, num: int, zmax: int = 19, zmin: int = 15) -> int:
    for z in range(zmax, zmin - 1, -1):
        x, y = tile_xy(lat, lon, z)
        if fetch_tile(num, z, int(y), int(x)):
            return z
    return zmin


# --------------------------------------------------------------------------- #
# Versões distintas + data de captura
# --------------------------------------------------------------------------- #
def capture_info(num: int, lat: float, lon: float) -> dict:
    """Data de captura, sensor e resolução da imagem da versão `num` no ponto."""
    meta = _release(num).get("metadata")
    info = {"captura": None, "resolucao_m": None, "sensor": None, "fornecedor": None}
    if not meta:
        return info
    params = {"geometry": f"{lon},{lat}", "geometryType": "esriGeometryPoint", "sr": 4326,
              "layers": "top", "tolerance": 0, "returnGeometry": "false", "f": "json",
              "mapExtent": f"{lon - 0.002},{lat - 0.002},{lon + 0.002},{lat + 0.002}",
              "imageDisplay": "256,256,96"}
    try:
        res = _session.get(meta + "/identify", params=params, timeout=45).json().get("results", [])
    except Exception:  # noqa: BLE001
        return info
    if not res:
        return info
    a = res[0].get("attributes", {})
    raw = a.get("SRC_DATE") or ""
    try:
        info["captura"] = datetime.strptime(str(raw)[:8], "%Y%m%d").date()
    except ValueError:
        pass
    info["resolucao_m"] = a.get("SRC_RES")
    info["sensor"] = a.get("SRC_DESC")
    info["fornecedor"] = a.get("NICE_DESC")
    return info


def versions_at(lat: float, lon: float, z: int = 17, with_capture: bool = True,
                workers: int = 24) -> list[dict]:
    """Versões distintas da imagem no ponto, da mais recente para a mais antiga."""
    rels = releases()
    x, y = tile_xy(lat, lon, z)
    row, col = int(y), int(x)
    with ThreadPoolExecutor(workers) as ex:
        blobs = list(ex.map(lambda r: fetch_tile(r["num"], z, row, col), rels))
    seen, out = set(), []
    for r, b in zip(rels, blobs):
        if not b:
            continue
        h = hashlib.md5(b).hexdigest()
        if h in seen:
            continue
        seen.add(h)
        out.append({"num": r["num"], "publicada": r["published"]})
    if with_capture and out:
        with ThreadPoolExecutor(8) as ex:
            infos = list(ex.map(lambda v: capture_info(v["num"], lat, lon), out))
        for v, inf in zip(out, infos):
            v.update(inf)
        # mesma captura republicada (reprocessamento): mantém a versão mais recente
        dedup, caps = [], set()
        for v in out:
            key = v["captura"] or v["publicada"]
            if key in caps:
                continue
            caps.add(key)
            dedup.append(v)
        out = dedup
    for v in out:
        v["data_ref"] = v.get("captura") or v["publicada"]
    out.sort(key=lambda v: v["data_ref"], reverse=True)
    return out


def pick_before_after(versions: list[dict], start: date, end: date) -> tuple[dict | None, dict | None]:
    """'Antes': captura mais recente até o início da janela (ou a mais antiga).
    'Depois': primeira captura após o fim da janela (ou a mais recente)."""
    if not versions:
        return None, None
    asc = sorted(versions, key=lambda v: v["data_ref"])
    before = [v for v in asc if v["data_ref"] <= start]
    after = [v for v in asc if v["data_ref"] >= end]
    b = before[-1] if before else asc[0]
    a = after[0] if after else asc[-1]
    if a["num"] == b["num"] and len(asc) > 1:
        b = asc[-2] if a is asc[-1] else b
    return b, a


# --------------------------------------------------------------------------- #
# Mosaico centrado
# --------------------------------------------------------------------------- #
def mosaic(num: int, lat: float, lon: float, half_m: float = 250.0,
           z: int | None = None) -> tuple[Image.Image, float, int]:
    """Imagem centrada exatamente no ponto, cobrindo ±half_m. Retorna (img, m/px, zoom)."""
    if z is None:
        z = max_zoom(lat, lon, num)
    mpp = meters_per_px(lat, z)
    fx, fy = tile_xy(lat, lon, z)
    cx, cy = fx * 256, fy * 256  # pixel global
    r = half_m / mpp
    x0, y0, x1, y1 = int(cx - r), int(cy - r), int(cx + r), int(cy + r)
    tx0, ty0, tx1, ty1 = x0 // 256, y0 // 256, x1 // 256, y1 // 256
    coords = [(tx, ty) for ty in range(ty0, ty1 + 1) for tx in range(tx0, tx1 + 1)]
    with ThreadPoolExecutor(12) as ex:
        blobs = list(ex.map(lambda c: fetch_tile(num, z, c[1], c[0]), coords))
    big = Image.new("RGB", ((tx1 - tx0 + 1) * 256, (ty1 - ty0 + 1) * 256), (30, 30, 30))
    for (tx, ty), b in zip(coords, blobs):
        if b:
            big.paste(Image.open(io.BytesIO(b)).convert("RGB"), ((tx - tx0) * 256, (ty - ty0) * 256))
    crop = big.crop((x0 - tx0 * 256, y0 - ty0 * 256, x1 - tx0 * 256, y1 - ty0 * 256))
    return crop, mpp, z


# --------------------------------------------------------------------------- #
# Detecção de mudança em alta resolução
# --------------------------------------------------------------------------- #
def _align(a: np.ndarray, b: np.ndarray, max_shift: int = 20) -> tuple[np.ndarray, tuple[int, int]]:
    """Alinha b em a por correlação de fase (deslocamento inteiro)."""
    ga = a.mean(2) - a.mean()
    gb = b.mean(2) - b.mean()
    F = np.fft.fft2(ga) * np.conj(np.fft.fft2(gb))
    F /= np.maximum(np.abs(F), 1e-9)
    corr = np.fft.ifft2(F).real
    dy, dx = np.unravel_index(np.argmax(corr), corr.shape)
    h, w = corr.shape
    dy = dy - h if dy > h // 2 else dy
    dx = dx - w if dx > w // 2 else dx
    if abs(dy) > max_shift or abs(dx) > max_shift:
        return b, (0, 0)
    return np.roll(np.roll(b, dy, axis=0), dx, axis=1), (int(dy), int(dx))


def _normalize(img: np.ndarray) -> np.ndarray:
    """Ganho único de luminância (preserva a cor): p95 do brilho -> 220.
    Use sempre a mesma janela de análise (ANALYSIS_HALF_M) para resultados estáveis."""
    f = img.astype(np.float32)
    p95 = np.percentile(f.mean(2), 95)
    return np.clip(f * (220.0 / max(p95, 40.0)), 0, 255)


def _masks(img: np.ndarray) -> dict:
    f = _normalize(img)
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    mx, mn = f.max(2), f.min(2)
    bright = f.mean(2)
    sat = (mx - mn) / np.maximum(mx, 1)
    exg = 2 * g - r - b
    veg = (exg > 12) & (g > r * 0.95)
    blue_roof = (b > r + 15) & (b > g) & (bright > 110) & (sat < 0.45)
    core = ((bright > 185) & (sat < 0.20) & ~veg) | blue_roof
    # cresce o telhado a partir do núcleo claro (bordas e faces sombreadas da cobertura)
    loose = (bright > 135) & (sat < 0.30) & ~veg | blue_roof
    roof = ndimage.binary_propagation(core, mask=loose) if core.any() else core
    soil = (r > g * 1.12) & (r > b * 1.35) & (r > 95) & ~roof & ~veg  # latossolo vermelho exposto
    return {"veg": veg, "roof": roof, "soil": soil}


def _clean(m: np.ndarray, it: int = 1) -> np.ndarray:
    return ndimage.binary_opening(m, iterations=it)


def _new_objects(after: np.ndarray, before: np.ndarray, tol: int, min_px: int,
                 max_overlap: float = 0.30) -> np.ndarray:
    """Objetos (manchas) de `after` que NÃO existiam em `before` (sobreposição < 30%)."""
    lab, n = ndimage.label(after, structure=np.ones((3, 3), bool))
    if not n:
        return np.zeros_like(after)
    ids = np.arange(1, n + 1)
    size = ndimage.sum(after, lab, ids)
    prev = ndimage.binary_dilation(before, iterations=tol)
    overlap = ndimage.mean(prev, lab, ids)
    keep = ids[(size >= min_px) & (overlap < max_overlap)]
    return np.isin(lab, keep)


def detect_changes(img_a: Image.Image, img_b: Image.Image, mpp: float,
                   min_roof_m2: float = 60.0, min_soil_m2: float = 400.0,
                   max_area_ha: float = 15.0, max_soil_m2: float = 20_000.0) -> dict:
    """Compara 'antes' (a) e 'depois' (b) da mesma área. Retorna máscaras e itens."""
    a = np.asarray(img_a.convert("RGB"))
    b = np.asarray(img_b.convert("RGB").resize(img_a.size))
    b, shift = _align(a, b)
    ma, mb = _masks(a), _masks(b)
    tol = max(1, int(round(4.0 / mpp)))  # ~4 m de tolerância de registro
    px_m2 = mpp * mpp
    roof_new = _new_objects(_clean(mb["roof"]), ma["roof"], tol, int(min_roof_m2 / px_m2))
    # só solo vermelho claro (latossolo compactado/terraplenado). Lavoura colhida ou arada fica
    # mais escura e não entra; perda de vegetação sozinha não é indício de obra.
    soil_after = _clean(mb["soil"] & (_normalize(b).mean(2) > 105), 2)
    soil_new = _new_objects(soil_after, ma["soil"] | ma["roof"], tol, int(min_soil_m2 / px_m2))

    items = []
    kept = {"roof": np.zeros_like(roof_new), "soil": np.zeros_like(soil_new)}
    for kind, mask, min_m2, label in [("roof", roof_new, min_roof_m2, "Cobertura nova"),
                                      ("soil", soil_new, min_soil_m2, "Solo exposto / terraplenagem")]:
        lab, n = ndimage.label(ndimage.binary_closing(mask, iterations=2))
        if not n:
            continue
        ids = np.arange(1, n + 1)
        areas = ndimage.sum(mask, lab, ids) * px_m2
        for k, sl in zip(ids, ndimage.find_objects(lab)):
            m2 = float(areas[k - 1])
            if m2 < min_m2 or m2 > max_area_ha * 10_000:
                continue
            if kind == "soil" and m2 > max_soil_m2:  # talhão colhido/arado em latossolo vermelho
                continue
            kept[kind] |= (lab == k) & mask
            items.append({"tipo": label, "kind": kind, "area_m2": round(m2),
                          "bbox": (sl[1].start, sl[0].start, sl[1].stop, sl[0].stop)})
    items.sort(key=lambda d: (d["kind"] != "roof", -d["area_m2"]))
    for n, it in enumerate(items, 1):
        it["n"] = n
    return {"roof_new": kept["roof"], "soil_new": kept["soil"], "items": items,
            "shift_px": shift, "aligned_after": Image.fromarray(b)}


ANALYSIS_HALF_M = 250.0  # janela fixa de análise (m); o zoom de exibição só recorta


def crop_detection(det: dict, img: Image.Image, half_px: int) -> tuple[Image.Image, dict]:
    """Recorta imagem e detecção (centradas) para exibir mais perto do solo."""
    w, h = img.size
    cx, cy = w // 2, h // 2
    x0, y0, x1, y1 = max(0, cx - half_px), max(0, cy - half_px), min(w, cx + half_px), min(h, cy + half_px)
    items = []
    for it in det["items"]:
        a, b, c, d = it["bbox"]
        if c <= x0 or a >= x1 or d <= y0 or b >= y1:
            continue
        items.append({**it, "bbox": (max(a, x0) - x0, max(b, y0) - y0, min(c, x1) - x0, min(d, y1) - y0),
                      "bbox_full": it["bbox"]})
    out = {**det, "items": items, "roof_new": det["roof_new"][y0:y1, x0:x1],
           "soil_new": det["soil_new"][y0:y1, x0:x1]}
    return img.crop((x0, y0, x1, y1)), out


def _font(size: int):
    for name in ("DejaVuSans-Bold.ttf", "DejaVuSans.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(name, size), True
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size), False
    except TypeError:
        return ImageFont.load_default(), False


def _m2(font_ok: bool) -> str:
    return "m²" if font_ok else "m2"


def annotate(img: Image.Image, det: dict, mpp: float, center_mark: bool = True,
             scale: int = 2) -> Image.Image:
    """Desenha máscaras semitransparentes, caixas numeradas e barra de escala."""
    base = np.asarray(img.convert("RGB")).astype(np.float32)
    over = base.copy()
    over[det["soil_new"]] = over[det["soil_new"]] * 0.45 + np.array([255, 140, 0]) * 0.55
    over[det["roof_new"]] = over[det["roof_new"]] * 0.35 + np.array([230, 0, 0]) * 0.65
    im = Image.fromarray(over.astype(np.uint8)).resize((img.width * scale, img.height * scale), Image.LANCZOS)
    d = ImageDraw.Draw(im)
    font, ok = _font(16)
    for i, it in enumerate(det["items"], 1):
        x0, y0, x1, y1 = [v * scale for v in it["bbox"]]
        col = (255, 40, 40) if it["kind"] == "roof" else (255, 170, 0)
        d.rectangle([x0 - 4, y0 - 4, x1 + 4, y1 + 4], outline=col, width=3)
        txt = f"{it.get('n', i)}. {it['tipo']} ~{it['area_m2']:,} {_m2(ok)}".replace(",", ".")
        tw = d.textlength(txt, font=font)
        ty = y0 - 24 if y0 >= 28 else y1 + 6
        tx = int(min(max(4, x0), im.width - tw - 10))
        d.rectangle([tx - 4, ty, tx + tw + 6, ty + 20], fill=(0, 0, 0))
        d.text((tx, ty + 2), txt, fill=col, font=font)
    if center_mark:
        cx, cy = im.width // 2, im.height // 2
        d.line([cx - 14, cy, cx + 14, cy], fill=(255, 255, 0), width=2)
        d.line([cx, cy - 14, cx, cy + 14], fill=(255, 255, 0), width=2)
    # barra de escala de 50 m
    bar = 50 / mpp * scale
    x0, y0 = 14, im.height - 26
    d.rectangle([x0 - 6, y0 - 8, x0 + bar + 50, y0 + 16], fill=(0, 0, 0))
    d.line([x0, y0 + 4, x0 + bar, y0 + 4], fill=(255, 255, 255), width=4)
    d.text((x0 + bar + 6, y0 - 4), "50 m", fill=(255, 255, 255), font=font)
    return im


def label_image(img: Image.Image, text: str, scale: int = 2) -> Image.Image:
    im = img.convert("RGB").resize((img.width * scale, img.height * scale), Image.LANCZOS)
    d = ImageDraw.Draw(im)
    font, _ = _font(18)
    tw = d.textlength(text, font=font)
    d.rectangle([0, 0, tw + 14, 28], fill=(0, 75, 135))
    d.text((7, 4), text, fill=(255, 255, 255), font=font)
    cx, cy = im.width // 2, im.height // 2
    d.line([cx - 14, cy, cx + 14, cy], fill=(255, 255, 0), width=2)
    d.line([cx, cy - 14, cx, cy + 14], fill=(255, 255, 0), width=2)
    return im


def fmt_version(v: dict) -> str:
    cap = v.get("captura")
    cap_s = cap.strftime("%d/%m/%Y") if cap else "data de captura indisponível"
    res = v.get("resolucao_m")
    sen = v.get("sensor") or ""
    return f"Captura {cap_s}" + (f" • {sen} {float(res):.2f} m" if res else "") + \
        f" • publ. {v['publicada'].strftime('%d/%m/%Y')}"
