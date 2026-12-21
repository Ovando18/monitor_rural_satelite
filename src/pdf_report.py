"""Laudo de triagem em PDF (A4) com reportlab."""
from __future__ import annotations

from datetime import date, datetime
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import ImageReader, simpleSplit
from reportlab.pdfgen import canvas

from src.ndvi import CLASS_COLORS, colorize_ndvi
from src.stac_cbers import difference_map

MS_BLUE = colors.HexColor("#004B87")
MS_GREEN = colors.HexColor("#007A33")
MS_GOLD = colors.HexColor("#F2A900")
MS_BG = colors.HexColor("#F4F6F9")
PRIORITY_COLORS = {"P1": colors.HexColor("#C62828"), "P2": MS_GOLD, "P3": MS_GREEN}


def _fmt_date(d) -> str:
    if isinstance(d, (date, datetime)):
        return d.strftime("%d/%m/%Y")
    try:
        return datetime.fromisoformat(str(d).replace("Z", "+00:00")).strftime("%d/%m/%Y")
    except Exception:  # noqa: BLE001
        return str(d)


def _img(arr) -> ImageReader:
    if isinstance(arr, Image.Image):
        return ImageReader(arr.convert("RGB"))
    return ImageReader(Image.fromarray(np.asarray(arr, dtype=np.uint8)).convert("RGB"))


def _text(c: canvas.Canvas, x, y, txt, size=9, bold=False, color=colors.black, width=None):
    font = "Helvetica-Bold" if bold else "Helvetica"
    c.setFont(font, size)
    c.setFillColor(color)
    lines = simpleSplit(str(txt), font, size, width) if width else [str(txt)]
    for ln in lines:
        c.drawString(x, y, ln)
        y -= size + 2.5
    return y


def build_pdf_report(site_row: dict, dates: Sequence, months_window: int,
                     chips: Sequence, delta_pct: float, output_path: str | Path,
                     ndvi_stack: Sequence | None = None, ndvi_class_img=None,
                     ndvi_stats: dict | None = None,
                     issued_at: datetime | None = None,
                     hr: dict | None = None) -> str:
    """Gera laudo A4 de triagem indiciária.

    site_row: dict com id, municipio, endereco, lat, lon, score, prioridade,
              area_alterada_ha, fonte (opcionais: propriedade, google_maps).
    dates: 4 datas das cenas. chips: 4 recortes RGB (np.ndarray ou PIL).
    ndvi_stack / ndvi_class_img / ndvi_stats (opcionais): adicionam a página 2
    com a série NDVI e a separação colheita × obra.
    hr (opcional): página de ALTA RESOLUÇÃO com antes/depois submétricos e as
    alterações detectadas: {"antes": PIL, "depois": PIL (anotada), "rotulo_antes",
    "rotulo_depois", "itens": [{tipo, area_m2, lat, lon}], "fonte"}.
    """
    output_path = str(output_path)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    W, H = A4
    m = 36
    issued_at = issued_at or datetime.now()
    # invariant=1: PDF reprodutível (mesmo conteúdo → mesmos bytes)
    c = canvas.Canvas(output_path, pagesize=A4, invariant=1)
    c.setTitle(f"Laudo de Triagem Rural - {site_row.get('id', '')}")
    c.setAuthor("Fiscaliza Rural MS")

    # Fundo e cabeçalho
    c.setFillColor(MS_BG)
    c.rect(0, 0, W, H, stroke=0, fill=1)
    c.setFillColor(MS_BLUE)
    c.rect(0, H - 78, W, 78, stroke=0, fill=1)
    c.setFillColor(MS_GREEN)
    c.rect(0, H - 84, W, 6, stroke=0, fill=1)
    c.setFillColor(MS_GOLD)
    c.rect(0, H - 87, W, 3, stroke=0, fill=1)
    _text(c, m, H - 32, "GOVERNO DO ESTADO DE MATO GROSSO DO SUL", 9, True, colors.white)
    _text(c, m, H - 52, "Fiscaliza Rural MS — Laudo de Triagem Rural", 14, True, colors.white)
    _text(c, m, H - 68, f"Emitido em {issued_at.strftime('%d/%m/%Y %H:%M')}  •  "
          f"Alvo {site_row.get('id', '-')}", 8.5, False, colors.white)

    # Selo de prioridade
    pr = str(site_row.get("prioridade", "P3"))[:2]
    pc = PRIORITY_COLORS.get(pr, MS_GREEN)
    c.setFillColor(pc)
    c.roundRect(W - m - 130, H - 70, 130, 46, 6, stroke=0, fill=1)
    _text(c, W - m - 122, H - 44, str(site_row.get("prioridade", "-")), 11, True, colors.white)
    _text(c, W - m - 122, H - 60, f"Score {float(site_row.get('score', 0)):.1f} / 100", 9, False, colors.white)

    # Bloco de identificação (altura calculada pelo conteúdo)
    lat, lon = float(site_row.get("lat", 0)), float(site_row.get("lon", 0))
    gm = site_row.get("google_maps") or f"https://www.google.com/maps?q={lat:.6f},{lon:.6f}"
    fields = [
        ("Município", f"{site_row.get('municipio', '-')} - MS (zona rural)"),
        ("Endereço rural", site_row.get("endereco", "-")),
        ("Propriedade", site_row.get("propriedade", "-")),
        ("Coordenadas (WGS84)", f"Lat {lat:.6f}  /  Lon {lon:.6f}"),
        ("Google Maps", gm),
        ("Fonte das imagens", site_row.get("fonte", "Simulado/Cache")),
    ]
    vw = W - 2 * m - 130
    n_lines = sum(len(simpleSplit(str(v), "Helvetica", 8.5, vw)) for _, v in fields)
    y = H - 104
    box_h = 30 + n_lines * 11 + len(fields) * 1 + 6
    c.setFillColor(colors.white)
    c.setStrokeColor(MS_BLUE)
    c.roundRect(m, y - box_h, W - 2 * m, box_h, 6, stroke=1, fill=1)
    yy = _text(c, m + 10, y - 16, "1. IDENTIFICAÇÃO DO LOCAL", 10, True, MS_BLUE) - 2
    for k, v in fields:
        _text(c, m + 10, yy, f"{k}:", 8.5, True)
        y_before = yy
        yy = _text(c, m + 120, yy, v, 8.5, width=vw,
                   color=MS_BLUE if k == "Google Maps" else colors.black) - 1
        if k == "Google Maps":
            c.linkURL(gm, (m + 120, yy + 2, W - m - 10, y_before + 9), relative=0)

    # Indicadores
    y = y - box_h - 12
    box_h2 = 92
    c.setFillColor(colors.white)
    c.roundRect(m, y - box_h2, W - 2 * m, box_h2, 6, stroke=1, fill=1)
    yy = _text(c, m + 10, y - 16, "2. JANELA TEMPORAL E INDICADORES", 10, True, MS_BLUE)
    _text(c, m + 10, yy, f"Janela de análise: {months_window} meses", 8.5, True)
    ds = "   |   ".join(f"Cena {i + 1}: {_fmt_date(d)}" for i, d in enumerate(dates))
    yy = _text(c, m + 10, yy - 12, ds, 8.5)
    inds = [
        ("Alteração RGB (cena 1 → 4)", f"{delta_pct:.2f} %"),
        ("Área c/ indício de obra", f"{float(site_row.get('area_alterada_ha', 0)):.2f} ha"),
        ("Score de prioridade", f"{float(site_row.get('score', 0)):.1f}"),
        ("Classificação", str(site_row.get("prioridade", "-"))),
    ]
    colw = (W - 2 * m - 20) / 4
    for i, (k, v) in enumerate(inds):
        x = m + 10 + i * colw
        _text(c, x, yy - 6, k, 7.5, False, colors.HexColor("#555555"))
        _text(c, x, yy - 22, v, 12, True, MS_GREEN if i < 3 else pc)
    if ndvi_stats:
        _text(c, m + 10, y - box_h2 + 8,
              f"Filtro NDVI: {ndvi_stats.get('classe', '-')}  —  obra {ndvi_stats.get('obra', 0):.2f}%  •  "
              f"colheita {ndvi_stats.get('colheita', 0):.2f}%  •  plantio/rebrota {ndvi_stats.get('rebrota', 0):.2f}%"
              "  (detalhes na página 2)", 8, True, MS_BLUE)

    # Grade de imagens
    y = y - box_h2 - 12
    _text(c, m, y - 4, "3. COMPARATIVO DAS 4 CENAS E MAPA DIFERENCIAL", 10, True, MS_BLUE)
    gap = 8
    top = y - 16
    cell = 128  # cenas em grade 2x2
    for i in range(4):
        x = m + (i % 2) * (cell + gap)
        yt = top - (i // 2) * (cell + 18)
        c.drawImage(_img(chips[i]), x, yt - cell, cell, cell)
        c.setStrokeColor(MS_BLUE)
        c.rect(x, yt - cell, cell, cell, stroke=1, fill=0)
        _text(c, x, yt - cell - 11, f"Cena {i + 1} — {_fmt_date(dates[i])}", 7.5, True)
    diff_img, _ = difference_map(np.asarray(chips[0]), np.asarray(chips[-1]))
    dx = m + 2 * (cell + gap) + 6
    dsz = W - m - dx
    dsz = min(dsz, 2 * cell + 18)
    c.drawImage(_img(diff_img), dx, top - dsz, dsz, dsz)
    c.setStrokeColor(colors.HexColor("#C62828"))
    c.setLineWidth(1.5)
    c.rect(dx, top - dsz, dsz, dsz, stroke=1, fill=0)
    c.setLineWidth(1)
    _text(c, dx, top - dsz - 11, f"Mapa diferencial (cena 1 → 4): {delta_pct:.2f}% alterado",
          7.5, True, colors.HexColor("#C62828"))
    _text(c, m, top - 2 * cell - 18 - 26,
          "Legenda: no mapa diferencial, pixels em vermelho indicam alteração espectral significativa "
          "entre a cena 1 e a cena 4 (possível supressão de vegetação, terraplenagem ou edificação).",
          7.5, False, colors.HexColor("#444444"), width=W - 2 * m)

    # Aviso legal
    yb = 112
    c.setFillColor(colors.HexColor("#FFF6DB"))
    c.setStrokeColor(MS_GOLD)
    c.setLineWidth(1.5)
    c.roundRect(m, yb - 62, W - 2 * m, 62, 6, stroke=1, fill=1)
    c.setLineWidth(1)
    _text(c, m + 10, yb - 15, "AVISO", 9, True, colors.HexColor("#7A5500"))
    _text(c, m + 10, yb - 28,
          "Este documento constitui TRIAGEM INDICIÁRIA baseada em sensoriamento remoto e não comprova, "
          "por si só, irregularidade. Os indícios estão sujeitos a confirmação por VISTORIA PRESENCIAL, "
          "consulta a licenças/alvarás e análise técnica do órgão competente.",
          8, False, colors.HexColor("#4A3A00"), width=W - 2 * m - 20)

    # Rodapé
    c.setFillColor(MS_BLUE)
    c.rect(0, 0, W, 30, stroke=0, fill=1)
    _text(c, m, 12, "Fiscaliza Rural MS • Sentinel-2 L2A (Copernicus/Planetary Computer) • "
          "CBERS-4A WPM (INPE)", 7.5, False, colors.white)
    c.showPage()

    if ndvi_stack is not None:
        _ndvi_page(c, site_row, dates, ndvi_stack, ndvi_class_img, ndvi_stats or {})
    if hr:
        _highres_page(c, site_row, hr)
    c.save()
    return output_path


def _ndvi_page(c: canvas.Canvas, site_row: dict, dates, ndvi_stack, class_img, stats: dict):
    W, H = A4
    m = 36
    c.setFillColor(MS_BG)
    c.rect(0, 0, W, H, stroke=0, fill=1)
    c.setFillColor(MS_BLUE)
    c.rect(0, H - 56, W, 56, stroke=0, fill=1)
    c.setFillColor(MS_GREEN)
    c.rect(0, H - 61, W, 5, stroke=0, fill=1)
    _text(c, m, H - 30, "4. FILTRO NDVI — SEPARAÇÃO COLHEITA × OBRA", 13, True, colors.white)
    _text(c, m, H - 46, f"Alvo {site_row.get('id', '-')} • {site_row.get('municipio', '-')} - MS", 8.5,
          False, colors.white)

    top = H - 84
    gap = 8
    cell = (W - 2 * m - 3 * gap) / 4
    for i in range(4):
        x = m + i * (cell + gap)
        c.drawImage(_img(colorize_ndvi(np.asarray(ndvi_stack[i]))), x, top - cell, cell, cell)
        c.setStrokeColor(MS_GREEN)
        c.rect(x, top - cell, cell, cell, stroke=1, fill=0)
        med = float(np.nanmean(ndvi_stack[i]))
        _text(c, x, top - cell - 11, f"NDVI cena {i + 1} — {_fmt_date(dates[i])}", 7.5, True)
        _text(c, x, top - cell - 21, f"média {med:.2f}", 7.5, False, colors.HexColor("#555555"))
    # rampa de cores
    ry = top - cell - 40
    ramp = colorize_ndvi(np.tile(np.linspace(-0.1, 0.9, 200, dtype=np.float32), (8, 1)))
    c.drawImage(_img(ramp), m, ry, 200, 8)
    _text(c, m, ry - 10, "-0.1 (solo/obra)", 6.5)
    _text(c, m + 150, ry - 10, "0.9 (vegetação densa)", 6.5)

    # mapa de classes + estatísticas
    y2 = ry - 26
    size = 250
    if class_img is not None:
        c.drawImage(_img(class_img), m, y2 - size, size, size)
        c.setStrokeColor(MS_BLUE)
        c.rect(m, y2 - size, size, size, stroke=1, fill=0)
        _text(c, m, y2 - size - 11, "Classificação da mudança (cena 1 → 4)", 7.5, True)
    x2 = m + size + 18
    yy = _text(c, x2, y2 - 6, "Resultado", 10, True, MS_BLUE)
    yy = _text(c, x2, yy - 2, stats.get("classe", "-"), 11, True,
               colors.HexColor("#C62828") if "obra" in str(stats.get("classe", "")).lower() else MS_GREEN)
    yy -= 6
    labels = [("obra", "Indício de obra"), ("colheita", "Colheita / manejo agrícola"),
              ("rebrota", "Plantio / rebrota"), ("indefinido", "Perda indefinida")]
    for k, lab in labels:
        c.setFillColor(colors.Color(*[v / 255 for v in CLASS_COLORS[k]]))
        c.rect(x2, yy - 2, 10, 10, stroke=0, fill=1)
        _text(c, x2 + 16, yy, f"{lab}: {float(stats.get(k, 0)):.2f}% do recorte", 9)
        yy -= 16
    yy -= 6
    _text(c, x2, yy, "Score/prioridade consideram apenas a classe OBRA.", 8, True, MS_BLUE,
          width=W - m - x2)

    # metodologia
    yb = y2 - size - 34
    c.setFillColor(colors.white)
    c.setStrokeColor(MS_BLUE)
    c.roundRect(m, yb - 150, W - 2 * m, 150, 6, stroke=1, fill=1)
    yy = _text(c, m + 10, yb - 16, "Metodologia (heurística por pixel, Sentinel-2 B04/B08/B11)", 9.5, True, MS_BLUE)
    for ln in [
        "NDVI = (B08 − B04) / (B08 + B04); NDBI = (B11 − B08) / (B11 + B08).",
        "Perda: queda do NDVI máximo da janela até a cena 4 acima do limiar configurado.",
        "Colheita: perda em pixel que atingiu NDVI de lavoura (pico) e manteve NDVI de palhada/solo agrícola.",
        "Obra: perda que não é colheita, com NDVI final baixo (superfície exposta/construída) e NDBI sem queda.",
        "Filtro espacial de maioria: obra precisa formar mancha contínua; pixels isolados em talhão voltam a colheita.",
        "Escala: mancha contínua de solo exposto acima da área máxima de obra (padrão 15 ha) = manejo de talhão/pivô.",
        "Vizinhança: fragmento colado a talhão em manejo e com NDVI final de palhada pertence ao mesmo talhão.",
        "Plantio/rebrota: ganho de NDVI entre a cena 1 e a cena 4 (não constitui indício).",
        "Limitações: terraplenagem extensa (acima do limite de área), queimadas e nuvens/sombras residuais podem "
        "confundir a classificação; ajuste os limiares no painel.",
    ]:
        yy = _text(c, m + 14, yy - 1, "• " + ln, 8, width=W - 2 * m - 28)

    c.setFillColor(colors.HexColor("#FFF6DB"))
    c.setStrokeColor(MS_GOLD)
    c.roundRect(m, 46, W - 2 * m, 34, 6, stroke=1, fill=1)
    _text(c, m + 10, 66, "Triagem indiciária: sujeita a confirmação por vistoria presencial e análise do "
          "órgão competente.", 8, True, colors.HexColor("#4A3A00"))
    c.setFillColor(MS_BLUE)
    c.rect(0, 0, W, 30, stroke=0, fill=1)
    _text(c, m, 12, "Fiscaliza Rural MS • Filtro NDVI colheita × obra", 7.5, False, colors.white)
    c.showPage()


def _highres_page(c: canvas.Canvas, site_row: dict, hr: dict):
    W, H = A4
    m = 36
    c.setFillColor(MS_BG)
    c.rect(0, 0, W, H, stroke=0, fill=1)
    c.setFillColor(MS_BLUE)
    c.rect(0, H - 56, W, 56, stroke=0, fill=1)
    c.setFillColor(MS_GOLD)
    c.rect(0, H - 61, W, 5, stroke=0, fill=1)
    _text(c, m, H - 30, "5. ALTA RESOLUÇÃO — ANTES × DEPOIS", 13, True, colors.white)
    _text(c, m, H - 46, f"Alvo {site_row.get('id', '-')} • Lat {float(site_row.get('lat', 0)):.6f} / "
          f"Lon {float(site_row.get('lon', 0)):.6f}", 8.5, False, colors.white)

    top = H - 76
    cell = (W - 2 * m - 10) / 2
    for i, (key, lab) in enumerate([("antes", "rotulo_antes"), ("depois", "rotulo_depois")]):
        x = m + i * (cell + 10)
        img = hr.get(key)
        if img is not None:
            c.drawImage(_img(img), x, top - cell, cell, cell)
        c.setStrokeColor(MS_BLUE if i == 0 else colors.HexColor("#C62828"))
        c.setLineWidth(1.5)
        c.rect(x, top - cell, cell, cell, stroke=1, fill=0)
        c.setLineWidth(1)
        _text(c, x, top - cell - 12, str(hr.get(lab, "")), 8, True, width=cell)

    y = top - cell - 40
    c.setFillColor(colors.white)
    c.setStrokeColor(MS_BLUE)
    itens = hr.get("itens", [])[:14]
    box_h = 40 + 13 * max(1, len(itens))
    c.roundRect(m, y - box_h, W - 2 * m, box_h, 6, stroke=1, fill=1)
    yy = _text(c, m + 10, y - 16, "Alterações detectadas na imagem de alta resolução", 10, True, MS_BLUE)
    if not itens:
        _text(c, m + 10, yy - 2, "Nenhuma cobertura nova ou solo exposto novo acima da área mínima.", 8.5)
    for i, it in enumerate(itens, 1):
        cor = colors.HexColor("#C62828") if "Cobertura" in it["tipo"] else colors.HexColor("#B26B00")
        yy = _text(c, m + 10, yy - 1,
                   f"{i}. {it['tipo']} — ~{it['area_m2']:,} m²".replace(",", ".") +
                   f"  •  Lat {it['lat']:.6f} / Lon {it['lon']:.6f}", 8.5, i <= 3, cor)
    _text(c, m, y - box_h - 14, f"Fonte: {hr.get('fonte', '')}. Vermelho = cobertura nova "
          "(telhado/galpão); laranja = solo exposto/terraplenagem novos. Imagens alinhadas "
          "automaticamente; áreas aproximadas.", 7.5, False, colors.HexColor("#444444"), width=W - 2 * m)

    c.setFillColor(colors.HexColor("#FFF6DB"))
    c.setStrokeColor(MS_GOLD)
    c.roundRect(m, 46, W - 2 * m, 34, 6, stroke=1, fill=1)
    _text(c, m + 10, 66, "Triagem indiciária: sujeita a confirmação por vistoria presencial e análise do "
          "órgão competente.", 8, True, colors.HexColor("#4A3A00"))
    c.setFillColor(MS_BLUE)
    c.rect(0, 0, W, 30, stroke=0, fill=1)
    _text(c, m, 12, "Fiscaliza Rural MS • Alta resolução: Esri World Imagery Wayback", 7.5, False, colors.white)
    c.showPage()
