# Ethereum Accumulation Zones – Streamlit Version 1

En interaktiv analysapp för Nackademins ML-gruppprojekt. Streamlit och Plotly.

## Ingår

- **Price & Indicators:** Historiskt ETH-pris, Q1/Q10/Q25, ackumulationszon, 20W SMA, 21W EMA, 200D SMA, tekniska marknadsregimer och Measure Tool.
- **Backtesting:** Exporterade walk-forward-resultat, 180/365 dagars innehav, daglig/månadsvis jämförelse och årsjämförelser.
- **Model Evaluation:** Låst sluttest 2025-01-01–2026-10-31 och Coverage för Q1/Q10/Q25.
- **Future Projections:** Extrapolerade band 6 eller 12 månader framåt med datumval och tydlig osäkerhetsmärkning.

**Viktigt:** Historical Full-Fit-band används inte för backtesting. Framtidsbanden är en matematisk fortsättning av den redan anpassade full-history-modellen, inte en förutsägelse av faktiska framtida ETH-priser.

## Filstruktur

```text
ML-Gruppprojekt/
├── data/
│   └── processed/
│       └── crypto_dataset.csv
└── Streamlit_app/
    ├── app.py
    ├── regression_bands.csv
    ├── future_projection.csv
    ├── projection_metadata.json
    ├── backtesting_results.csv
    ├── backtesting_by_year.csv
    ├── model_final_test.csv
    └── requirements.txt
```

`data/processed/crypto_dataset.csv` ska vara det ursprungliga gemensamma datasetet (4104 rader, 2015-08-08–2026-11-01). Kopiera inte en andra dataversion in i appmappen.

## Starta lokalt (från ML-Gruppprojekt)

```bash
source .venv/bin/activate
python -m pip install -r Streamlit_app/requirements.txt
python -m streamlit run Streamlit_app/app.py
```

## Publicera på Streamlit Community Cloud

1. Spara alla dessa appfiler samt `data/processed/crypto_dataset.csv` i **samma GitHub-repository**. Undvik att committa `.venv/`, hemligheter eller andra privata filer.
2. Logga in på https://share.streamlit.io/ med GitHub och välj **Create app** / **Deploy app**.
3. Välj repository och rätt branch. Välj `Streamlit_app/app.py` som **entrypoint**.
4. Låt `Streamlit_app/requirements.txt` ligga bredvid `app.py`; Community Cloud hittar den.
5. Publicera och kontrollera alla fyra flikar i webbläsaren. Ingen API-nyckel behövs.

Den fasta CSV-filen innebär att värden i appen inte uppdateras automatiskt.

## Data och vetenskapliga begränsningar

- Coin Metrics: bearbetad daglig ETH/BTC-prisdata.
- Full-history fit: beskriver historiska data som modellen redan sett.
- Walk-forward backtesting: använder historiskt tillgängliga band, men de överlappande innehavsperioderna är inte oberoende.
- Sluttest 2025–2026: Q25 Coverage 88,19 % jämfört med förväntade 25 % – modellen generaliserar svagt.
- Framtid: *experimentell extrapolering* 2026-11-02–2027-11-01; bandordning verifierad men sannolikhetskalibrering kan inte antas.
- `projection_metadata.json` beskriver de återvunna koefficienterna från den redan exporterade full-history-kurvan (ingen ny träning på historiska priser).

Detta är ett utbildningsprojekt och inte investeringsrådgivning.
