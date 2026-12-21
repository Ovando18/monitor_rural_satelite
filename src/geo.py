"""Geocodificação reversa (endereço rural aproximado) via Nominatim/OpenStreetMap.

Política de uso do Nominatim: no máximo 1 requisição por segundo e User-Agent
identificando a aplicação. O app só consulta o alvo selecionado (com cache).
"""
from __future__ import annotations

import requests

NOMINATIM = "https://nominatim.openstreetmap.org/reverse"
HEADERS = {"User-Agent": "fiscaliza-rural-ms/1.0 (triagem de obras rurais)"}


def reverse_geocode(lat: float, lon: float) -> dict:
    """Retorna {'endereco': str, 'municipio': str|None, 'cep': str|None, 'fonte': str}."""
    params = {"lat": f"{lat:.6f}", "lon": f"{lon:.6f}", "format": "jsonv2", "zoom": 17,
              "addressdetails": 1, "accept-language": "pt-BR"}
    try:
        r = requests.get(NOMINATIM, params=params, headers=HEADERS, timeout=20)
        r.raise_for_status()
        a = r.json().get("address", {})
    except Exception:  # noqa: BLE001
        return {"endereco": None, "municipio": None, "cep": None, "fonte": "indisponível"}
    via = a.get("road") or a.get("track") or a.get("path")
    local = a.get("hamlet") or a.get("village") or a.get("suburb") or a.get("neighbourhood") \
        or a.get("farm") or a.get("isolated_dwelling")
    mun = a.get("city") or a.get("town") or a.get("municipality") or a.get("village")
    uf = a.get("ISO3166-2-lvl4", "BR-MS").split("-")[-1]
    partes = [p for p in [via, local, "Zona Rural", f"{mun} - {uf}" if mun else None,
                          f"CEP {a['postcode']}" if a.get("postcode") else None] if p]
    return {"endereco": ", ".join(partes) if partes else None, "municipio": mun,
            "cep": a.get("postcode"), "fonte": "OpenStreetMap/Nominatim (aproximado)"}
