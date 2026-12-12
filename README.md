# Riesgo de Mercado: Volatilidad GARCH, Valor en Riesgo (VaR) y CVaR

**Proyecto 2 de 3 · Portafolio de Ciencia de Datos aplicada a Finanzas Cuantitativas**

![Python](https://img.shields.io/badge/Python-3.10%2B-blue) ![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange) ![Estado](https://img.shields.io/badge/estado-terminado-brightgreen)

Medición y validación del riesgo de mercado de un portafolio de **$10 millones de pesos**
(50 % IPC, 30 % S&P 500 y 20 % oro, valuado en pesos). Se comparan cuatro métodos para
estimar el **VaR** y el **CVaR (Expected Shortfall)** a un día, y se validan con **12 años de
backtesting** usando las pruebas que exigen los reguladores: Kupiec, Christoffersen y el
semáforo de Basilea.

![Zoom COVID-19](reports/figuras/06_zoom_covid.png)

## Resumen ejecutivo

| | |
|---|---|
| **Pregunta** | ¿Cuánto puede perder el portafolio en un mal día y qué modelo de riesgo es confiable? |
| **Datos** | Precios diarios del IPC, S&P 500 (SPY), oro (GLD) y tipo de cambio USD/MXN, 2010–2026 (4,241 días) |
| **Métodos** | Simulación histórica, paramétrico normal, Monte Carlo con t multivariada (10,000 escenarios) y GJR-GARCH con t de Student |
| **Validación** | 2,995 días de pronósticos fuera de muestra (2015–2026) con pruebas de Kupiec, Christoffersen, cobertura condicional y semáforo de Basilea |

### Resultados principales

**Riesgo al 30 de noviembre de 2026** (pérdida máxima a 1 día con 99 % de confianza):

| Método | VaR 99 % | CVaR 99 % |
|---|---:|---:|
| Histórico | $214,936 | $339,802 |
| Normal | $210,627 | $242,266 |
| Monte Carlo t | $238,962 | $327,745 |
| **GJR-GARCH t** | **$228,580** | **$284,663** |

**Backtesting al 99 %:**

| Método | Excepciones (esperadas: 30) | Pruebas regulatorias | Tiempo en zona roja de Basilea | Excepciones en el COVID-19 |
|---|---:|:---:|---:|---:|
| Histórico | 40 | ✅ Acepta | 1.1 % | 8 |
| Normal | 48 | ❌ Rechaza | 8.7 % | 11 |
| Monte Carlo t | 36 | ✅ Acepta | 7.2 % | 10 |
| **GJR-GARCH t** | 40 | ✅ Acepta | **0.0 %** | **4** |

- Los rendimientos **no son normales**: hubo 31 caídas mayores a 3 desviaciones estándar contra
  menos de 6 esperadas. Por eso el VaR normal es el único rechazado.
- El **GJR-GARCH t** es el más robusto en crisis: nunca entró en la zona roja de Basilea y su VaR
  se adapta en días, no en meses.
- **Efecto apalancamiento:** las caídas mueven la volatilidad cuatro veces más que las subidas.
- Ningún modelo anticipó el choque de los aranceles de abril de 2025 (−5.4 % en un día), lo que
  muestra por qué el VaR debe complementarse con CVaR y pruebas de estrés.

![Semáforo de Basilea](reports/figuras/07_semaforo_basilea.png)

## Estructura del repositorio

```
CalculoActuarial2/
├── README.md                      ← este archivo
├── requirements.txt               ← librerías necesarias
├── data/
│   ├── descargar_datos.py         ← script de descarga (Yahoo Finance)
│   └── raw/precios_portafolio.csv ← datos utilizados (incluidos en el repo)
├── src/
│   └── riesgo.py                  ← VaR, CVaR, GARCH y pruebas de backtesting
├── notebooks/
│   └── riesgo_mercado_var.ipynb   ← PRODUCTO PRINCIPAL: análisis completo
├── docs/
│   ├── documento_teorico.pdf      ← justificación, marco teórico y metodología
│   └── documento_teorico.md       ← mismo documento en Markdown
└── reports/figuras/               ← gráficas generadas por el notebook
```

## Requisitos del entorno

- **Python 3.10 o superior** (probado con Python 3.13)
- **Jupyter** (Notebook o JupyterLab), o VS Code con la extensión de Jupyter
- Librerías (ver `requirements.txt`): `numpy`, `pandas`, `scipy`, `matplotlib`, `statsmodels`,
  `arch` (modelos GARCH), `yfinance`
- Conexión a internet **solo** si se quieren actualizar los datos (el CSV ya está incluido)

## Cómo ejecutar el proyecto

**1. Clonar el repositorio**

```bash
git clone https://github.com/Diegoa3105/CalculoActuarial2.git
cd CalculoActuarial2
```

**2. Crear un entorno virtual (recomendado) e instalar dependencias**

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

**3. (Opcional) Actualizar los datos**

`data/raw/precios_portafolio.csv` ya viene incluido. Para volver a descargarlo:

```bash
python data/descargar_datos.py
```

**4. Ejecutar el análisis**

```bash
jupyter notebook notebooks/riesgo_mercado_var.ipynb
```

En Jupyter, usa **Kernel → Restart & Run All**. El notebook tarda alrededor de **30 segundos**
(el backtest simula 10,000 escenarios Monte Carlo para cada uno de los ~3,700 días) y guarda las
gráficas en `reports/figuras/`. Los resultados son reproducibles porque las simulaciones usan
semillas fijas.

> Todas las rutas son **relativas**, así que el proyecto funciona en cualquier computadora sin
> modificar nada.

## Parámetros configurables

En la sección 1 del notebook:

| Parámetro | Valor | Descripción |
|---|---|---|
| `VALOR_PORTAFOLIO` | 10,000,000 | Monto invertido en pesos |
| `PESOS` | 50 / 30 / 20 % | Composición: IPC / S&P 500 / oro |
| `NIVELES` | 1 % y 5 % | VaR al 99 % y al 95 % |
| `VENTANA` | 500 días | Historia para histórico, normal y Monte Carlo |
| `VENTANA_GARCH` | 1,000 días | Historia para estimar el GARCH |
| `REESTIMAR_CADA` | 20 días | Frecuencia de re-estimación del GARCH |
| `NU_MONTECARLO` | 5 | Grados de libertad de la t multivariada |

## Documento teórico

[`docs/documento_teorico.pdf`](docs/documento_teorico.pdf) desarrolla:

- **Por qué:** la necesidad regulatoria y de negocio de medir el riesgo de mercado (Basilea, CNBV, CONSAR).
- **Para qué:** objetivos e impacto del proyecto.
- **Cómo:** definición formal de VaR y CVaR, medidas coherentes de riesgo, hechos estilizados,
  fórmulas de cada método, modelos GARCH y GJR-GARCH, descomposición de Euler y las pruebas de
  backtesting con sus estadísticos, más la metodología paso a paso.

## Fuente de datos

- **Yahoo Finance**, mediante la librería [`yfinance`](https://github.com/ranaroussi/yfinance):
  `^MXX` (S&P/BMV IPC), `SPY` (S&P 500), `GLD` (oro) y `MXN=X` (USD/MXN).
- Precios de cierre ajustados, diarios, del 4 de enero de 2010 al 30 de noviembre de 2026.
  Descargados en diciembre de 2026.

## Herramientas

`Python` · `pandas` · `NumPy` · `SciPy` · `arch` (GARCH) · `statsmodels` · `Matplotlib` ·
`yfinance` · `Jupyter`

## Autor

**Diego** · Estudiante de Actuaría con enfoque en Ciencia de Datos para Finanzas
[GitHub: @Diegoa3105](https://github.com/Diegoa3105)

---

*Proyecto con fines académicos. No constituye una recomendación de inversión.*
