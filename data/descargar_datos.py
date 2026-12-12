"""
Descarga de precios para el análisis de riesgo de mercado de un portafolio
multiactivo de un inversionista mexicano (todo valuado en pesos).

Activos:
    ^MXX            : índice S&P/BMV IPC (renta variable México, MXN)
    SPY             : ETF que replica el S&P 500 (renta variable EE. UU., USD)
    GLD             : ETF respaldado por oro físico (USD)
    MXN=X           : tipo de cambio USD/MXN (pesos por dólar)

Fuente: Yahoo Finance (librería `yfinance`), precios de cierre ajustados.

Uso (desde la raíz del repositorio):
    python data/descargar_datos.py

Genera: data/raw/precios_portafolio.csv
"""

from pathlib import Path

import yfinance as yf

# Nota: se usa el índice ^MXX y no el ETF NAFTRAC porque la serie de NAFTRAC en
# Yahoo Finance tiene un hueco de datos de agosto de 2013 a julio de 2014.
TICKERS = ["^MXX", "SPY", "GLD", "MXN=X"]
FECHA_INICIO = "2010-01-01"
FECHA_FIN = "2026-12-01"  # exclusiva: datos hasta el 30-nov-2026

RUTA_SALIDA = Path(__file__).resolve().parent / "raw" / "precios_portafolio.csv"


def main():
    datos = yf.download(TICKERS, start=FECHA_INICIO, end=FECHA_FIN,
                        auto_adjust=True, progress=False)["Close"][TICKERS]

    # Calendario: se usan los días en que operó la BMV (días con dato del IPC).
    # En días feriados de EE. UU. (o sin dato de tipo de cambio) se repite el último
    # precio conocido, como lo haría una valuación diaria a mercado en México.
    dias_bmv = datos["^MXX"].dropna().index
    precios = datos.ffill(limit=5).loc[dias_bmv].dropna()

    precios = precios.rename(columns={
        "^MXX": "IPC", "SPY": "SPY_USD", "GLD": "GLD_USD", "MXN=X": "USDMXN"})
    precios.index.name = "Fecha"

    RUTA_SALIDA.parent.mkdir(parents=True, exist_ok=True)
    precios.round(6).to_csv(RUTA_SALIDA)
    print(f"Guardado: {RUTA_SALIDA}")
    print(f"Periodo: {precios.index.min().date()} a {precios.index.max().date()} "
          f"({len(precios)} días hábiles)")


if __name__ == "__main__":
    main()
