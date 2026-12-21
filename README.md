# Fiscaliza Rural MS

Triagem de indícios de obras em área rural de Mato Grosso do Sul por comparação de
4 cenas de satélite numa janela de 4 meses (configurável), com score de prioridade
(P1 Alta, P2 Média, P3 Baixa), mapa diferencial, filtro NDVI colheita × obra e
exportação em `.md`, `.csv`, `.json`, `.xlsx` e laudo PDF.

> Triagem **indiciária**: os resultados estão sujeitos a confirmação por vistoria
> presencial e análise do órgão competente.

## Varredura real (modo padrão)

1. **Detecção (Sentinel-2 L2A, 10 m, revisita ~5 dias).** A área escolhida (município
   ou coordenada, raio de 1–10 km) é varrida em 4 cenas da janela. Nuvem e sombra são
   mascaradas pela banda SCL, com buffer de 30 m. Indícios:
   - **cobertura nova**: telhado claro na última cena que persiste na cena anterior e
     não existia na 1ª (edificação existente que só clareou não conta; ampliação conta
     a partir de ~1.000 m²);
   - **terraplenagem / supressão de vegetação**: regras NDVI/NDBI do filtro colheita × obra.
   Área urbana consolidada (textura de cidade) + 500 m é excluída.
2. **Confirmação visual (alta resolução, 0,3–0,5 m de captura).** Para cada alvo, o app
   busca todas as capturas históricas do Esri World Imagery Wayback no ponto, com data
   de captura, sensor e resolução. Escolhe "antes" e "depois" da janela e mostra o par
   no zoom máximo disponível (~1,1 m/pixel servido). Coberturas novas (vermelho) e
   solo exposto novo (laranja) aparecem com área em m² e coordenadas.
   A análise usa sempre uma janela fixa de 500 m × 500 m. O zoom só recorta a exibição.

Validação no exemplo de Maracaju (-21.66508, -55.15869):
- janela abr–ago/2024: galpão sul detectado como P1;
- janela jan–mai/2025: galpões da Unidade de Transbordo detectados como P1.
Em alta resolução (2024-10 → 2025-09) aparecem os 2 galpões novos (~0,9 e ~1,1 mil m²).

**Limites:** as capturas submétricas gratuitas são esparsas (cerca de 1 por ano por local).
A mais recente pode ser anterior ao fim da janela do Sentinel-2; nesse caso o app avisa.
Lonas brancas de silo-bolsa e telhados molhados podem gerar falso "cobertura nova".
Confirme sempre na imagem de alta resolução.

## Fontes de imagem

| Modo | Origem |
|---|---|
| Simulado/Cache | Recortes sintéticos determinísticos (48 alvos em 16 municípios de MS), com obras e colheitas simuladas. Funciona offline. |
| STAC Sentinel-2 + CBERS-4A INPE | Sentinel-2 L2A (10 m) via [Microsoft Planetary Computer](https://planetarycomputer.microsoft.com/) — busca STAC, recorte RGB e bandas B04/B08/B11 para NDVI/NDBI. CBERS-4A WPM (2 m) via STAC do INPE/BDC, com fallback gracioso (lista vazia + orientação de consulta manual) se o catálogo estiver indisponível. |

## Filtro NDVI (colheita × obra)

Comparar só cores (RGB) confunde safra com obra: um pivô colhido muda tanto quanto
uma terraplenagem. O filtro classifica cada pixel pela série NDVI das 4 cenas:

| Classe | Regra (limiares ajustáveis na barra lateral) |
|---|---|
| **Colheita / manejo** | Perda de NDVI em pixel que atingiu NDVI de lavoura e terminou com NDVI de palhada; **ou** mancha contínua de solo exposto maior que a área máxima de obra (padrão 15 ha: talhão/pivô inteiro); **ou** fragmento colado a um talhão em manejo, com NDVI final de palhada. |
| **Obra** | Perda de NDVI que não é colheita, com NDVI final baixo (< 0,20), sem queda de NDBI, formando mancha contínua (filtro de maioria 5×5). |
| **Plantio / rebrota** | Ganho de NDVI entre a 1ª e a 4ª cena. |
| **Indefinido** | Demais perdas de vegetação (ex.: seca de pastagem). |

Com o filtro ligado, **o score e a prioridade consideram apenas a classe Obra**.

Validação feita: nos dados simulados, 0 falsos positivos em 115 locais sem obra e
nenhuma das 345 obras simuladas perdida. Num caso real (pivôs colhidos em Rio
Brilhante, ago–nov/2026), o filtro reclassificou 64 ha de "obra" como manejo agrícola.
Ainda **não** foi validado com obras reais conhecidas: calibre os limiares com casos
já vistoriados antes de uso operacional.

## Executar localmente

```bash
./run.sh
```

Ou manualmente:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

O painel abre em http://localhost:8501.

## Publicar no Streamlit Community Cloud

1. Envie este projeto para um repositório no GitHub (público ou privado).
2. Acesse https://share.streamlit.io e entre com a conta do GitHub.
3. **Create app** → escolha o repositório, branch `main` e arquivo principal `app.py`.
4. Em **Advanced settings**, selecione Python 3.12 (ou superior).
5. **Deploy**. Cada `git push` na branch atualiza o app automaticamente.

Não há segredos obrigatórios: o Planetary Computer é público. Se o catálogo do INPE
passar a exigir token, a função `search_cbers4a_inpe(..., token=...)` já aceita uma chave,
que pode ser guardada em **Settings → Secrets** do app e lida via `st.secrets`.

## Estrutura

```
app.py                 Painel Streamlit
src/stac_cbers.py      STAC Sentinel-2/CBERS-4A, recortes, bandas, mapa diferencial
src/ndvi.py            Filtro NDVI colheita × obra
src/scan.py            Varredura Sentinel-2 de área (detecção de cobertura nova/terraplenagem)
src/highres.py         Imagens submétricas históricas (Wayback): versões, mosaico, antes × depois
src/geo.py             Endereço rural por geocodificação reversa (Nominatim)
src/pdf_report.py      Laudo PDF (reportlab)
.streamlit/config.toml Tema com a paleta institucional MS
```
