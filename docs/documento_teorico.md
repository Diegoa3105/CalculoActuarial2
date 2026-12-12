---
title: "Riesgo de Mercado: Volatilidad GARCH, Valor en Riesgo (VaR) y CVaR"
subtitle: "Documento teórico y metodológico"
author: "Diego · Ciencia de Datos aplicada a Finanzas Cuantitativas"
date: "Diciembre 2026"
lang: es
---

# Resumen

Este proyecto mide el riesgo de mercado de un portafolio multiactivo de \$10 millones de pesos
(50 % IPC, 30 % S&P 500 y 20 % oro, valuados en pesos) y compara cuatro métodos para estimar el
Valor en Riesgo (VaR) y el Valor en Riesgo Condicional (CVaR) a un día: simulación histórica,
paramétrico normal, Monte Carlo con t de Student multivariada y un modelo GJR-GARCH con
innovaciones t. Con datos diarios de 2010 a 2026 se verifican los hechos estilizados de los
rendimientos financieros y se valida cada método con 2,995 días de backtesting fuera de muestra
(2015–2026), usando las pruebas de Kupiec, Christoffersen y el semáforo de Basilea. El VaR normal
es el único rechazado al 99 %; el GJR-GARCH t pasa las pruebas, nunca entra en la zona roja de
Basilea y es el que mejor se adapta en crisis como la del COVID-19.

# 1. Problemática: ¿por qué este proyecto?

Cualquier institución que invierte en mercados financieros necesita responder una pregunta
sencilla de plantear y difícil de contestar: **¿cuánto podemos perder?**

- **Es una obligación regulatoria.** El Comité de Supervisión Bancaria de Basilea establece que los
  bancos deben medir su riesgo de mercado con modelos internos de VaR y, más recientemente, de
  Expected Shortfall (CVaR), y validarlos con backtesting. En México, la CNBV exige a bancos y casas
  de bolsa medir y validar su riesgo de mercado, y la CONSAR fija límites de VaR a las SIEFORES
  que invierten el ahorro para el retiro de los trabajadores.
- **Un mal modelo cuesta dinero.** Si el modelo subestima el riesgo, la institución queda expuesta
  a pérdidas que no esperaba y, en el marco de Basilea, se le exige más capital. Si lo
  sobrestima, inmoviliza capital que podría invertir.
- **Los supuestos más simples fallan.** Los modelos de libro de texto suponen rendimientos normales
  con volatilidad constante. En la práctica, los mercados tienen caídas extremas más frecuentes y
  periodos de turbulencia que se agrupan, como en 2008, 2020 o 2025. Un modelo que ignora esto
  da una falsa sensación de seguridad justo cuando más se necesita.

Además, para un inversionista mexicano el riesgo no viene solo de las bolsas: el **tipo de cambio**
afecta el valor en pesos de cualquier inversión en el extranjero.

# 2. Objetivo e impacto: ¿para qué?

**Objetivo general.** Estimar el VaR y el CVaR de un portafolio multiactivo en pesos con cuatro
metodologías y determinar, con pruebas estadísticas formales, cuál es la más confiable.

**Objetivos específicos.**

1. Construir los rendimientos en pesos del portafolio, incluyendo el efecto del tipo de cambio.
2. Contrastar los supuestos de normalidad y varianza constante (hechos estilizados).
3. Estimar y comparar modelos GARCH para la volatilidad condicional.
4. Calcular el VaR y el CVaR actuales con cada método, y la contribución de cada activo al riesgo.
5. Validar los modelos con backtesting fuera de muestra y las pruebas regulatorias.

**Impacto.** El proyecto reproduce el flujo de trabajo de un área de riesgos de un banco, una
aseguradora o una Afore: medir, explicar y validar. El módulo `src/riesgo.py` puede reutilizarse
con cualquier portafolio, y las conclusiones permiten justificar ante un comité de riesgos qué
modelo usar y por qué.

# 3. Marco teórico: ¿cómo?

## 3.1 Rendimientos del portafolio

Sea $P_{i,t}$ el precio en pesos del activo $i$. Para un activo cotizado en dólares con precio
$P^{USD}_{i,t}$ y tipo de cambio $S_t$ (pesos por dólar), $P_{i,t} = P^{USD}_{i,t}\,S_t$, y su
rendimiento en pesos es

$$
1 + r_{i,t} = \left(1 + r^{USD}_{i,t}\right)\left(1 + r^{S}_{t}\right),
$$

es decir, combina el rendimiento del activo y el de la divisa. Con pesos constantes $\mathbf{w}$,
el rendimiento del portafolio es $r_{p,t} = \mathbf{w}^\top \mathbf{r}_t$ y su pérdida es
$L_t = -r_{p,t}$.

## 3.2 Valor en Riesgo (VaR)

Para un nivel de confianza $1-\alpha$ (por ejemplo, 99 %, con $\alpha = 0.01$), el VaR es el cuantil
de la distribución de pérdidas:

$$
\mathrm{VaR}_{\alpha} = \inf\{\, \ell : \Pr(L_{t+1} > \ell) \le \alpha \,\} = -q_{\alpha}(r_{p,t+1}).
$$

**Interpretación:** con probabilidad $1-\alpha$, la pérdida del día siguiente no superará el VaR.
El VaR es fácil de comunicar, pero tiene dos debilidades: no dice nada sobre el tamaño de las
pérdidas que lo superan y no es subaditivo, así que puede penalizar la diversificación.

## 3.3 Valor en Riesgo Condicional (CVaR o Expected Shortfall)

El CVaR es la pérdida esperada **dado que** se superó el VaR:

$$
\mathrm{CVaR}_{\alpha} = \mathbb{E}\left[\, L_{t+1} \mid L_{t+1} \ge \mathrm{VaR}_{\alpha} \,\right].
$$

Artzner et al. (1999) definieron cuatro propiedades que debe cumplir una **medida de riesgo
coherente**: monotonía, subaditividad, homogeneidad positiva e invarianza ante traslaciones. El
CVaR las cumple; el VaR falla la subaditividad. Por eso Basilea, en su revisión del libro de
negociación (FRTB), sustituyó el VaR al 99 % por el CVaR al 97.5 % para el capital regulatorio.

## 3.4 Hechos estilizados de los rendimientos

Cont (2001) documenta regularidades presentes en casi todos los mercados:

1. **Colas pesadas:** curtosis mayor a la normal; las pérdidas extremas son más frecuentes.
2. **Agrupamiento de volatilidad:** grandes cambios tienden a seguir a grandes cambios. Los
   rendimientos casi no están autocorrelacionados, pero $r_t^2$ y $|r_t|$ sí.
3. **Efecto apalancamiento:** la volatilidad sube más después de caídas que de subidas.

Se contrastan con estas pruebas:

- **Jarque-Bera:** $JB = \frac{n}{6}\left(S^2 + \frac{(K-3)^2}{4}\right) \sim \chi^2_2$ bajo
  normalidad, con $S$ la asimetría y $K$ la curtosis.
- **Ljung-Box:** $Q = n(n+2)\sum_{k=1}^{m} \frac{\hat{\rho}_k^2}{n-k} \sim \chi^2_m$ bajo ausencia
  de autocorrelación, aplicada a $r_t$ y a $r_t^2$.
- **ARCH-LM de Engle (1982):** regresión de $r_t^2$ sobre sus rezagos; $nR^2 \sim \chi^2_m$ bajo
  varianza constante.

## 3.5 Métodos de estimación del VaR y el CVaR

**(a) Simulación histórica.** Usa la distribución empírica de los últimos $N$ rendimientos (aquí
$N = 500$): el VaR es el cuantil empírico y el CVaR el promedio de las pérdidas que lo superan. No
supone ninguna distribución, pero asume que el pasado reciente representa al futuro y reacciona
lento a los cambios.

**(b) Paramétrico normal.** Supone $r_{p} \sim N(\mu, \sigma^2)$:

$$
\mathrm{VaR}_{\alpha} = -(\mu + \sigma z_{\alpha}), \qquad
\mathrm{CVaR}_{\alpha} = -\mu + \sigma\,\frac{\phi(z_{\alpha})}{\alpha},
$$

donde $z_\alpha = \Phi^{-1}(\alpha)$ y $\phi$ es la densidad normal estándar.

**(c) t de Student estandarizada.** Con $\nu$ grados de libertad y escala ajustada para que la
varianza sea $\sigma^2$, si $q = t_\nu^{-1}(\alpha)$:

$$
\mathrm{VaR}_{\alpha} = -\left(\mu + \sigma\sqrt{\tfrac{\nu-2}{\nu}}\, q\right), \qquad
\mathrm{CVaR}_{\alpha} = -\mu + \sigma\sqrt{\tfrac{\nu-2}{\nu}}\;
\frac{f_\nu(q)}{\alpha}\;\frac{\nu + q^2}{\nu - 1}.
$$

**(d) Monte Carlo con t multivariada.** Se simulan $M = 10{,}000$ escenarios conjuntos de los
tres activos:

$$
\mathbf{r}^{(m)} = \hat{\boldsymbol{\mu}} + \frac{\mathbf{Z}^{(m)}}{\sqrt{W^{(m)}/\nu}}, \qquad
\mathbf{Z}^{(m)} \sim N\!\left(\mathbf{0}, \tfrac{\nu-2}{\nu}\hat{\boldsymbol{\Sigma}}\right), \quad
W^{(m)} \sim \chi^2_\nu,
$$

con $\nu = 5$. Este método respeta las correlaciones entre activos y genera colas pesadas
conjuntas: en los escenarios extremos, todos los activos tienden a moverse a la vez. El VaR y el
CVaR se obtienen de la distribución simulada de $\mathbf{w}^\top \mathbf{r}^{(m)}$.

## 3.6 Modelos de volatilidad condicional GARCH

Bollerslev (1986) propuso el modelo GARCH(1,1), en el que la varianza de mañana depende del choque
y de la varianza de hoy:

$$
r_t = \mu + \varepsilon_t, \qquad \varepsilon_t = \sigma_t z_t, \qquad
\sigma_t^2 = \omega + \alpha\,\varepsilon_{t-1}^2 + \beta\,\sigma_{t-1}^2 ,
$$

con $\omega > 0$, $\alpha, \beta \ge 0$ y $\alpha + \beta < 1$ para que sea estacionario. La varianza
de largo plazo es $\bar{\sigma}^2 = \omega / (1 - \alpha - \beta)$ y la vida media de un choque es
$\ln(0.5)/\ln(\alpha+\beta)$.

El **GJR-GARCH** (Glosten, Jagannathan y Runkle, 1993) añade un término asimétrico para el efecto
apalancamiento:

$$
\sigma_t^2 = \omega + \left(\alpha + \gamma\,\mathbb{1}_{\{\varepsilon_{t-1} < 0\}}\right)\varepsilon_{t-1}^2
+ \beta\,\sigma_{t-1}^2 .
$$

Si $\gamma > 0$, las caídas aumentan más la volatilidad. Las innovaciones $z_t$ pueden ser normales o
t de Student estandarizadas (Bollerslev, 1987), que capturan las colas pesadas que quedan después de
modelar la volatilidad. Los parámetros se estiman por **máxima verosimilitud** y los modelos se
comparan con los criterios de información $\mathrm{AIC} = 2k - 2\ln\hat{L}$ y
$\mathrm{BIC} = k\ln n - 2\ln\hat{L}$.

El VaR condicional del día siguiente usa el pronóstico de volatilidad:
$\mathrm{VaR}_{\alpha,t+1} = -\left(\hat\mu + \hat\sigma_{t+1}\sqrt{\tfrac{\nu-2}{\nu}}\,t^{-1}_\nu(\alpha)\right)$.

## 3.7 Contribución al riesgo

Como la volatilidad del portafolio $\sigma_p(\mathbf{w})$ es homogénea de grado uno, por el teorema de
Euler se descompone exactamente en contribuciones de cada activo:

$$
\sigma_p = \sum_i w_i \frac{\partial \sigma_p}{\partial w_i}
= \sum_i \frac{w_i\,(\boldsymbol{\Sigma}\mathbf{w})_i}{\sigma_p}.
$$

## 3.8 Backtesting del VaR

Sea $I_t = \mathbb{1}\{L_t > \mathrm{VaR}_{\alpha,t}\}$ el indicador de **excepción**. Si el modelo es
correcto, las $I_t$ son independientes y siguen una Bernoulli($\alpha$).

**Prueba de Kupiec (1995), proporción de fallas.** Con $x$ excepciones en $n$ días y
$\hat{p} = x/n$:

$$
LR_{POF} = -2\ln\!\left[\frac{(1-\alpha)^{n-x}\alpha^{x}}{(1-\hat{p})^{n-x}\hat{p}^{x}}\right] \sim \chi^2_1 .
$$

**Prueba de Christoffersen (1998), independencia.** Sea $n_{ij}$ el número de días en estado $j$
precedidos por un día en estado $i$, $\pi_{ij} = n_{ij}/(n_{i0}+n_{i1})$ y
$\pi = (n_{01}+n_{11})/n$:

$$
LR_{IND} = -2\ln\!\left[\frac{(1-\pi)^{n_{00}+n_{10}}\,\pi^{n_{01}+n_{11}}}
{(1-\pi_{01})^{n_{00}}\pi_{01}^{n_{01}}(1-\pi_{11})^{n_{10}}\pi_{11}^{n_{11}}}\right] \sim \chi^2_1 .
$$

La **cobertura condicional** combina ambas: $LR_{CC} = LR_{POF} + LR_{IND} \sim \chi^2_2$.

**Semáforo de Basilea (BCBS, 1996).** Para un VaR al 99 % evaluado en 250 días: zona verde con 0 a 4
excepciones, amarilla con 5 a 9 (el regulador aumenta el capital requerido) y roja con 10 o más
(el modelo se considera deficiente).

# 4. Metodología paso a paso

**Paso 1. Datos.** Precios diarios de Yahoo Finance (`data/descargar_datos.py`) del índice IPC
(`^MXX`), los ETF SPY (S&P 500) y GLD (oro) y el tipo de cambio USD/MXN, del 4 de enero de 2010 al
30 de noviembre de 2026. Se usa el índice IPC en lugar del ETF NAFTRAC porque la serie de este
último tiene un hueco de datos entre agosto de 2013 y julio de 2014.

**Paso 2. Limpieza.** Se toma como calendario los días hábiles de la BMV (4,241 días). En los
feriados de EE. UU. se repite el último precio, como en una valuación diaria a mercado. Los activos
en dólares se convierten a pesos y se calculan los rendimientos diarios del portafolio con pesos
fijos de 50/30/20.

**Paso 3. Hechos estilizados.** Histograma contra la normal y la t ajustada, gráfica Q-Q,
autocorrelogramas de $r_t$ y $r_t^2$, y las pruebas de Jarque-Bera, Ljung-Box y ARCH-LM.

**Paso 4. Modelos GARCH.** Se estiman GARCH(1,1) normal, GARCH(1,1) t y GJR-GARCH(1,1,1) t con la
librería `arch`; se eligen por AIC/BIC y se verifican los residuos estandarizados.

**Paso 5. Riesgo actual.** Con la información al 30 de noviembre de 2026 se calculan el VaR y el
CVaR a un día al 95 % y 99 % con los cuatro métodos, el VaR a 10 días con la regla
$\mathrm{VaR}_{10} \approx \sqrt{10}\,\mathrm{VaR}_1$ y la contribución de cada activo al riesgo.

**Paso 6. Pronósticos fuera de muestra.** Para cada día $t$ desde enero de 2015:

- Histórico, normal y Monte Carlo: se usan los 500 días previos ($t-500, \dots, t-1$).
- GJR-GARCH t: los parámetros se re-estiman cada 20 días con los 1,000 días previos; entre
  re-estimaciones, la volatilidad se actualiza diario con los nuevos rendimientos.

En ningún caso se usa información del día que se pronostica ni posterior.

**Paso 7. Backtesting.** Se cuentan las excepciones y se aplican las pruebas de Kupiec,
Christoffersen y cobertura condicional al 5 % de significancia; el semáforo de Basilea en ventanas
móviles de 250 días; y, para el CVaR, el cociente entre la pérdida real y el CVaR pronosticado en
los días de excepción (un valor cercano a 1 indica que el CVaR estimó bien la severidad).

**Paso 8. Estrés.** Se comparan los 10 peores días del periodo con el VaR que pronosticó cada modelo.

# 5. Resultados

## 5.1 Hechos estilizados

| Prueba | Estadístico | Valor p | Conclusión |
|---|---:|---:|---|
| Jarque-Bera | 10,537.3 | < 0.001 | Se rechaza la normalidad |
| Ljung-Box $r$ (10 rezagos) | 101.9 | < 0.001 | Autocorrelación débil en el nivel |
| Ljung-Box $r^2$ (10 rezagos) | 1,529.7 | < 0.001 | Fuerte agrupamiento de volatilidad |
| ARCH-LM (10 rezagos) | 733.3 | < 0.001 | Hay efectos ARCH |

La curtosis en exceso es de 7.7, y hubo 31 caídas mayores a 3 desviaciones estándar contra 5.7
esperadas bajo normalidad.

![Distribución de los rendimientos y gráfica Q-Q.](../reports/figuras/02_distribucion_qq.png)

## 5.2 Modelos GARCH

| Modelo | $\omega$ | $\alpha$ | $\gamma$ | $\beta$ | $\nu$ | AIC | BIC |
|---|---:|---:|---:|---:|---:|---:|---:|
| GARCH normal | 0.0136 | 0.0991 | — | 0.8787 | — | 8,765.0 | 8,790.5 |
| GARCH t | 0.0105 | 0.0828 | — | 0.8997 | 7.69 | 8,617.3 | 8,649.1 |
| **GJR-GARCH t** | 0.0101 | 0.0304 | 0.0929 | 0.9066 | 8.01 | **8,586.2** | **8,624.3** |

En el GJR-GARCH t, todos los parámetros son significativos al 1 %. Una caída aumenta la varianza
con coeficiente $\alpha+\gamma = 0.12$, contra $\alpha = 0.03$ para una subida. La persistencia
$\alpha + \gamma/2 + \beta = 0.983$ implica una vida media de 42 días hábiles y una volatilidad
anual de largo plazo de 12.4 %. Los residuos estandarizados ya no presentan efectos ARCH (valor p
de 0.17).

![Volatilidad condicional anualizada del portafolio.](../reports/figuras/04_volatilidad_garch.png)

## 5.3 Riesgo actual (30 de noviembre de 2026, portafolio de \$10,000,000)

| Método | VaR 95 % | CVaR 95 % | VaR 99 % | CVaR 99 % |
|---|---:|---:|---:|---:|
| Histórico | \$130,219 | \$205,985 | \$214,936 | \$339,802 |
| Normal | \$146,999 | \$186,013 | \$210,627 | \$242,266 |
| Monte Carlo t | \$142,306 | \$205,981 | \$238,962 | \$327,745 |
| GJR-GARCH t | \$145,018 | \$197,761 | \$228,580 | \$284,663 |

Contribución al riesgo en los últimos dos años: IPC 45.7 % (peso 50 %), S&P 500 30.0 % (peso 30 %)
y oro 24.3 % (peso 20 %).

## 5.4 Backtesting (enero 2015 – noviembre 2026, 2,995 días)

| Nivel | Método | Exc. (esp.) | Tasa | Kupiec | Christ. | CC | L/CVaR | Resultado |
|---|---|---:|---:|---:|---:|---:|---:|---|
| 99 % | Histórico | 40 (30) | 1.34 % | 0.079 | 0.117 | 0.063 | 1.07 | Acepta |
| 99 % | Normal | 48 (30) | 1.60 % | 0.002 | 0.048 | 0.001 | 1.26 | **Rechaza** |
| 99 % | MC t | 36 (30) | 1.20 % | 0.282 | 0.455 | 0.424 | 1.07 | Acepta |
| 99 % | GJR-GARCH | 40 (30) | 1.34 % | 0.079 | 0.117 | 0.063 | 1.06 | Acepta |
| 95 % | Histórico | 158 (150) | 5.28 % | 0.493 | 0.616 | 0.697 | 1.06 | Acepta |
| 95 % | Normal | 140 (150) | 4.67 % | 0.409 | 0.854 | 0.699 | 1.18 | Acepta |
| 95 % | MC t | 157 (150) | 5.24 % | 0.546 | 0.931 | 0.831 | 1.05 | Acepta |
| 95 % | GJR-GARCH | 174 (150) | 5.81 % | 0.047 | 0.061 | 0.024 | 1.03 | **Rechaza** |

*Exc. (esp.)*: excepciones observadas (esperadas). *Kupiec*, *Christ.* y *CC*: valores p de las
pruebas de Kupiec, independencia de Christoffersen y cobertura condicional. *L/CVaR*: pérdida real
promedio entre el CVaR pronosticado en los días de excepción. *MC t*: Monte Carlo con t
multivariada. Se rechaza si el valor p de Kupiec o de CC es menor a 0.05.

Proporción del tiempo en la zona roja de Basilea: normal 8.7 %, Monte Carlo t 7.2 %, histórico
1.1 % y GJR-GARCH t 0.0 %. Durante el COVID-19 (enero a junio de 2020), el GJR-GARCH t tuvo 4
excepciones al 99 %, contra 8 del histórico, 10 del Monte Carlo y 11 del normal.

![Pérdidas diarias contra el VaR al 99 % pronosticado.](../reports/figuras/05_backtest_var99.png)

![Semáforo de Basilea en ventanas móviles de 250 días.](../reports/figuras/07_semaforo_basilea.png)

# 6. Conclusiones

1. **Riesgo actual.** El VaR al 99 % a un día del portafolio de \$10 millones está entre \$211,000 y
   \$239,000 según el método; si se supera, la pérdida promedio (CVaR) sería de \$242,000 a
   \$340,000.
2. **Suponer normalidad subestima el riesgo.** El VaR normal es el único rechazado al 99 %, pasa
   8.7 % del tiempo en zona roja y subestima la severidad de las pérdidas extremas en 26 %.
3. **El GJR-GARCH t es el más robusto en crisis.** Pasa las pruebas al 99 %, nunca entra en zona
   roja y su VaR se adapta en días. Su debilidad es el nivel de 95 %, donde se rechaza por poco.
4. **El Monte Carlo t es el más preciso en promedio,** aceptado con holgura en ambos niveles, aunque
   lento para reaccionar a cambios de régimen.
5. **Ningún modelo anticipa choques sorpresivos.** La pérdida del 4 de abril de 2025 (−5.4 %)
   triplicó todos los VaR, lo que justifica complementar el VaR con CVaR y pruebas de estrés.

**Recomendación:** usar el GJR-GARCH t como modelo principal y el Monte Carlo t como modelo de
contraste, reportando siempre el CVaR junto con el VaR.

**Limitaciones.** Pesos constantes; la regla $\sqrt{10}$ ignora la reversión de la volatilidad; posible
asincronía horaria del tipo de cambio de Yahoo Finance; grados de libertad fijos en el Monte Carlo;
el IPC es un índice de precios sin dividendos.

**Trabajo futuro.** Correlaciones dinámicas con DCC-GARCH (Engle, 2002), teoría de valores extremos
para modelar las colas, y backtesting formal del CVaR (Acerbi y Székely, 2014).

# Referencias

- Acerbi, C. y Székely, B. (2014). Backtesting Expected Shortfall. *Risk*, diciembre 2014.
- Artzner, P., Delbaen, F., Eber, J.-M. y Heath, D. (1999). Coherent Measures of Risk. *Mathematical Finance*, 9(3), 203–228.
- Basel Committee on Banking Supervision (1996). *Supervisory Framework for the Use of "Backtesting" in Conjunction with the Internal Models Approach to Market Risk Capital Requirements*. Bank for International Settlements.
- Basel Committee on Banking Supervision (2019). *Minimum Capital Requirements for Market Risk*. Bank for International Settlements.
- Bollerslev, T. (1986). Generalized Autoregressive Conditional Heteroskedasticity. *Journal of Econometrics*, 31(3), 307–327.
- Bollerslev, T. (1987). A Conditionally Heteroskedastic Time Series Model for Speculative Prices and Rates of Return. *The Review of Economics and Statistics*, 69(3), 542–547.
- Christoffersen, P. (1998). Evaluating Interval Forecasts. *International Economic Review*, 39(4), 841–862.
- Cont, R. (2001). Empirical Properties of Asset Returns: Stylized Facts and Statistical Issues. *Quantitative Finance*, 1(2), 223–236.
- Engle, R. (1982). Autoregressive Conditional Heteroscedasticity with Estimates of the Variance of United Kingdom Inflation. *Econometrica*, 50(4), 987–1007.
- Engle, R. (2002). Dynamic Conditional Correlation. *Journal of Business & Economic Statistics*, 20(3), 339–350.
- Glosten, L., Jagannathan, R. y Runkle, D. (1993). On the Relation between the Expected Value and the Volatility of the Nominal Excess Return on Stocks. *The Journal of Finance*, 48(5), 1779–1801.
- Jorion, P. (2007). *Value at Risk: The New Benchmark for Managing Financial Risk* (3.ª ed.). McGraw-Hill.
- Kupiec, P. (1995). Techniques for Verifying the Accuracy of Risk Measurement Models. *The Journal of Derivatives*, 3(2), 73–84.
