"""Filtro NDVI: separa colheita/manejo agrícola de indícios de obra.

Regras por pixel, sobre a série de 4 cenas (NDVI_1..NDVI_4):

- perda      = max(NDVI) - NDVI_4 >= delta_perda
- COLHEITA   = perda E max(NDVI) >= pico_lavoura E NDVI_4 >= piso_palhada
               (havia dossel agrícola denso e restou palhada/solo agrícola)
- OBRA       = perda E não-colheita E NDVI_4 < teto_obra
               (vegetação suprimida, superfície exposta/construída persistente)
               reforço opcional: NDBI_4 > NDBI_1 (aumento de resposta "construída")
- REBROTA    = NDVI_4 - NDVI_1 >= delta_perda (plantio/rebrota, não é obra)
- INDEFINIDO = perda que não se encaixa nas classes acima
- Filtro de maioria espacial (janela k x k): obra precisa formar mancha contínua;
  pixels isolados em talhão agrícola voltam para COLHEITA.
- Regra de escala (manchas conectadas): mancha de "obra" maior que `max_obra_ha`
  é manejo de talhão (colheita/preparo de solo de pivô ou lavoura inteira) -> COLHEITA.
  Obras rurais típicas (galpão, silo, sede, pátio) ficam bem abaixo disso.
- Regra de vizinhança: fragmento de "obra" que encosta em área de manejo e cujo
  NDVI final mediano é de palhada (>= piso_palhada) é parte do mesmo talhão -> COLHEITA.
  Terraplenagem/edificação (NDVI final < piso) continua como OBRA mesmo ao lado de lavoura.

Os limiares são heurísticos e ajustáveis pelo painel. O filtro reduz falsos
positivos de safra (pivôs, soja/milho), mas não substitui vistoria.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

CLASS_COLORS = {
    "obra": (198, 40, 40),        # vermelho
    "colheita": (242, 169, 0),    # dourado MS
    "rebrota": (0, 122, 51),      # verde MS
    "indefinido": (120, 90, 160),  # lilás
}


@dataclass
class NDVIParams:
    pico_lavoura: float = 0.55
    piso_palhada: float = 0.12
    teto_obra: float = 0.20
    delta_perda: float = 0.20
    usar_ndbi: bool = True
    janela_maioria: int = 5  # filtro espacial (px); 1 desliga
    max_obra_ha: float = 15.0  # mancha maior que isso, em área de lavoura = preparo de solo
    pixel_m: float = 10.0


def ndvi(red: np.ndarray, nir: np.ndarray) -> np.ndarray:
    red = red.astype(np.float32)
    nir = nir.astype(np.float32)
    return np.clip((nir - red) / np.maximum(nir + red, 1e-6), -1, 1)


def ndbi(swir: np.ndarray, nir: np.ndarray) -> np.ndarray:
    swir = swir.astype(np.float32)
    nir = nir.astype(np.float32)
    return np.clip((swir - nir) / np.maximum(swir + nir, 1e-6), -1, 1)


def _box_mean(mask: np.ndarray, k: int) -> np.ndarray:
    """Média móvel k x k (janela ímpar) via soma acumulada, sem SciPy."""
    r = k // 2
    a = np.pad(mask.astype(np.float32), r, mode="edge")
    c = a.cumsum(0).cumsum(1)
    c = np.pad(c, ((1, 0), (1, 0)))
    s = c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]
    return s / (k * k)


def classify_change(ndvi_stack: list[np.ndarray], params: NDVIParams | None = None,
                    ndbi_first: np.ndarray | None = None,
                    ndbi_last: np.ndarray | None = None,
                    upto: int | None = None) -> dict:
    """Classifica a mudança entre a cena 1 e a cena `upto` (default: última).

    Retorna dict com máscaras booleanas (obra, colheita, rebrota, indefinido)
    e percentuais da área do recorte (*_pct).
    """
    p = params or NDVIParams()
    n = len(ndvi_stack) if upto is None else upto + 1
    stack = np.stack([s.astype(np.float32) for s in ndvi_stack[:n]])
    first, last = stack[0], stack[-1]
    vmax = stack.max(axis=0)

    perda = (vmax - last) >= p.delta_perda
    colheita = perda & (vmax >= p.pico_lavoura) & (last >= p.piso_palhada)
    obra = perda & ~colheita & (last < p.teto_obra)
    if p.usar_ndbi and ndbi_first is not None and ndbi_last is not None:
        obra &= (ndbi_last - ndbi_first) > -0.02  # descarta perda com queda de NDBI (água/sombra)
    if p.janela_maioria and p.janela_maioria > 1:
        # obra é mancha contínua: remove pixels isolados (ruído em palhada/solo agrícola)
        k = int(p.janela_maioria) | 1
        solida = _box_mean(obra, k) > 0.5
        obra_limpa = obra & solida
        colheita |= (obra & ~obra_limpa) & (vmax >= p.pico_lavoura)
        obra = obra_limpa
    if p.max_obra_ha and p.max_obra_ha > 0 and obra.any():
        px_ha = (p.pixel_m ** 2) / 10_000.0
        conn = np.ones((3, 3), dtype=bool)
        lab, n = ndimage.label(obra, structure=conn)
        ids = np.arange(1, n + 1)
        area_ha = ndimage.sum(obra, lab, ids) * px_ha
        manejo = np.isin(lab, ids[area_ha > p.max_obra_ha])
        colheita |= manejo
        obra &= ~manejo
        # fragmentos do mesmo talhão (separados por carreadores/bordas de pivô)
        if obra.any() and colheita.any():
            lab, n = ndimage.label(obra, structure=conn)
            ids = np.arange(1, n + 1)
            viz = ndimage.binary_dilation(colheita, structure=conn, iterations=2)
            toca = ndimage.maximum(viz, lab, ids) > 0
            mediana_final = np.array(ndimage.labeled_comprehension(
                last, lab, ids, np.median, np.float32, 0.0))
            frag = np.isin(lab, ids[toca & (mediana_final >= p.piso_palhada)])
            colheita |= frag
            obra &= ~frag
    rebrota = ((last - first) >= p.delta_perda) & ~perda
    indefinido = perda & ~colheita & ~obra

    out = {"obra": obra, "colheita": colheita, "rebrota": rebrota, "indefinido": indefinido}
    for k in list(out):
        out[f"{k}_pct"] = round(float(out[k].mean() * 100.0), 2)
    return out


def dominant_class(cls: dict, min_obra_pct: float = 0.3) -> str:
    """Classe predominante; obra tem precedência acima de `min_obra_pct`."""
    if cls["obra_pct"] >= min_obra_pct:
        return ("Indício de obra (com colheita no entorno)" if cls["colheita_pct"] >= 1.0
                else "Indício de obra")
    keys = ["colheita", "rebrota", "indefinido"]
    vals = {k: cls[f"{k}_pct"] for k in keys}
    k = max(vals, key=vals.get)
    if vals[k] < 0.5:
        return "Sem alteração relevante"
    return {"colheita": "Colheita/manejo agrícola", "rebrota": "Plantio/rebrota",
            "indefinido": "Perda de vegetação indefinida"}[k]


def class_map(cls: dict, background_rgb: np.ndarray) -> np.ndarray:
    """Imagem RGB: classes coloridas sobre a cena final em tons de cinza."""
    gray = background_rgb.astype(np.float32).mean(axis=2, keepdims=True)
    out = np.repeat(gray * 0.5 + 70, 3, axis=2)
    for k in ["indefinido", "rebrota", "colheita", "obra"]:
        out[cls[k]] = CLASS_COLORS[k]
    return np.clip(out, 0, 255).astype(np.uint8)


def colorize_ndvi(v: np.ndarray) -> np.ndarray:
    """Rampa marrom → amarelo → verde para NDVI em [-0.1, 0.9]."""
    t = np.clip((v.astype(np.float32) + 0.1) / 1.0, 0, 1)[..., None]
    stops = np.array([[140, 81, 10], [246, 232, 195], [90, 174, 97], [0, 104, 55]], np.float32)
    pos = t * (len(stops) - 1)
    i = np.clip(pos.astype(int), 0, len(stops) - 2)
    f = pos - i
    lo = stops[i[..., 0]]
    hi = stops[i[..., 0] + 1]
    return np.clip(lo * (1 - f) + hi * f, 0, 255).astype(np.uint8)
