"""
Funciones para medir y validar el riesgo de mercado de un portafolio:
Valor en Riesgo (VaR), Valor en Riesgo Condicional (CVaR / Expected Shortfall),
modelos de volatilidad GARCH y pruebas de backtesting regulatorias.

Convenciones:
- Los rendimientos son simples y diarios, en decimales (0.01 = 1 %).
- El VaR y el CVaR se reportan como PÉRDIDAS POSITIVAS: un VaR de 0.02 significa
  que con probabilidad (1 - alpha) la pérdida de un día no superará el 2 %.
- `alpha` es la probabilidad de cola (0.01 para un VaR al 99 % de confianza).
"""

from pathlib import Path

import numpy as np
import pandas as pd
from arch import arch_model
from scipy import stats

DIAS_HABILES = 252


# ---------------------------------------------------------------------------
# 1. Datos
# ---------------------------------------------------------------------------
def cargar_precios(ruta):
    return pd.read_csv(Path(ruta), index_col="Fecha", parse_dates=True).sort_index()


def precios_en_pesos(precios):
    """Convierte los activos en dólares a pesos con el tipo de cambio USD/MXN."""
    return pd.DataFrame({
        "IPC": precios["IPC"],
        "S&P 500 (MXN)": precios["SPY_USD"] * precios["USDMXN"],
        "Oro (MXN)": precios["GLD_USD"] * precios["USDMXN"],
    })


def rendimientos_portafolio(rendimientos_activos, pesos):
    """Rendimiento diario de un portafolio con pesos constantes (rebalanceo diario)."""
    return (rendimientos_activos * pd.Series(pesos)).sum(axis=1).rename("Portafolio")


# ---------------------------------------------------------------------------
# 2. Hechos estilizados de los rendimientos financieros
# ---------------------------------------------------------------------------
def pruebas_hechos_estilizados(r, rezagos=10):
    """
    Pruebas estadísticas sobre una serie de rendimientos:
    - Jarque-Bera: H0 = los rendimientos son normales.
    - Ljung-Box sobre r: H0 = no hay autocorrelación en los rendimientos.
    - Ljung-Box sobre r^2: H0 = no hay autocorrelación en la volatilidad.
    - ARCH-LM de Engle: H0 = no hay efectos ARCH (varianza constante).
    """
    import warnings
    from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch

    jb = stats.jarque_bera(r)
    lb_r = acorr_ljungbox(r, lags=[rezagos])
    lb_r2 = acorr_ljungbox(r ** 2, lags=[rezagos])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        arch_lm = het_arch(r, nlags=rezagos)
    return pd.DataFrame({
        "Estadístico": [jb.statistic, lb_r["lb_stat"].iloc[0],
                        lb_r2["lb_stat"].iloc[0], arch_lm[0]],
        "Valor p": [jb.pvalue, lb_r["lb_pvalue"].iloc[0],
                    lb_r2["lb_pvalue"].iloc[0], arch_lm[1]],
    }, index=["Jarque-Bera (normalidad)", f"Ljung-Box r ({rezagos} rezagos)",
              f"Ljung-Box r² ({rezagos} rezagos)", f"ARCH-LM ({rezagos} rezagos)"])


# ---------------------------------------------------------------------------
# 3. VaR y CVaR: fórmulas por método
# ---------------------------------------------------------------------------
def var_es_historico(r, alpha):
    """Simulación histórica: cuantil empírico de los rendimientos observados."""
    r = np.asarray(r)
    q = np.quantile(r, alpha)
    return -q, -r[r <= q].mean()


def var_es_normal(mu, sigma, alpha):
    """Paramétrico normal (varianza-covarianza)."""
    z = stats.norm.ppf(alpha)
    var = -(mu + sigma * z)
    es = -(mu - sigma * stats.norm.pdf(z) / alpha)
    return var, es


def var_es_t(mu, sigma, nu, alpha):
    """
    Paramétrico con t de Student estandarizada (varianza 1) y nu grados de libertad.
    sigma es la desviación estándar del rendimiento.
    """
    escala = np.sqrt((nu - 2) / nu)  # convierte la t estándar en t de varianza 1
    q = stats.t.ppf(alpha, nu)
    var = -(mu + sigma * escala * q)
    es = -(mu - sigma * escala * stats.t.pdf(q, nu) / alpha * (nu + q ** 2) / (nu - 1))
    return var, es


def simular_t_multivariada(mu, cov, nu, n_sim, rng):
    """
    Simula rendimientos de varios activos con una distribución t multivariada
    (colas pesadas y dependencia conjunta). La matriz de escala se ajusta para que
    la covarianza simulada sea igual a `cov`.
    """
    d = len(mu)
    escala = np.asarray(cov) * (nu - 2) / nu
    z = rng.multivariate_normal(np.zeros(d), escala, size=n_sim)
    w = rng.chisquare(nu, size=(n_sim, 1)) / nu
    return np.asarray(mu) + z / np.sqrt(w)


def var_es_montecarlo(rendimientos_activos, pesos, alpha, nu=5, n_sim=10_000, rng=None):
    """
    Monte Carlo: se simulan rendimientos conjuntos de los activos (t multivariada
    calibrada con la media y covarianza de la ventana) y se valúa el portafolio en
    cada escenario.
    """
    rng = rng or np.random.default_rng(0)
    escenarios = simular_t_multivariada(
        rendimientos_activos.mean().values, rendimientos_activos.cov().values, nu, n_sim, rng)
    r_port = escenarios @ np.asarray(pesos)
    return var_es_historico(r_port, alpha)


# ---------------------------------------------------------------------------
# 4. Modelos GARCH
# ---------------------------------------------------------------------------
def ajustar_garch(r, modelo="GARCH", distribucion="normal", **kwargs):
    """
    Ajusta un modelo de volatilidad condicional a rendimientos diarios.
    Se trabaja en porcentaje (r * 100) por estabilidad numérica.

    modelo: "GARCH" -> GARCH(1,1);  "GJR" -> GJR-GARCH(1,1,1) con efecto apalancamiento.
    distribucion: "normal" o "t" (t de Student estandarizada).
    """
    o = 1 if modelo == "GJR" else 0
    am = arch_model(r * 100, mean="Constant", vol="GARCH", p=1, o=o, q=1, dist=distribucion)
    return am, am.fit(disp="off", **kwargs)


def pronostico_var_garch(r, alpha, ventana=1000, cada=20, modelo="GJR", distribucion="t"):
    """
    Pronóstico rodante (fuera de muestra) del VaR y el CVaR a 1 día con un GARCH.

    Cada `cada` días se re-estiman los parámetros con los últimos `ventana` días;
    entre re-estimaciones, la volatilidad se actualiza diariamente con los nuevos
    rendimientos usando los parámetros vigentes. El pronóstico del día t solo usa
    información hasta el día t-1.

    Devuelve un DataFrame indexado por la fecha a la que aplica el pronóstico, con
    columnas: mu, sigma, nu, VaR, ES (en decimales).
    """
    o = 1 if modelo == "GJR" else 0
    am = arch_model(r * 100, mean="Constant", vol="GARCH", p=1, o=o, q=1, dist=distribucion)
    fechas = r.index
    resultados = []

    for inicio in range(ventana, len(r), cada):
        res = am.fit(first_obs=inicio - ventana, last_obs=inicio, disp="off")
        nu = res.params.get("nu", np.inf)
        # Pronósticos a 1 día hechos al cierre de los días inicio-1 ... inicio+cada-2
        fc = res.forecast(horizon=1, start=inicio - 1, reindex=False)
        assert fc.mean.index[0] == fechas[inicio - 1]  # origen del primer pronóstico
        n = min(cada, len(fechas) - inicio)  # el último origen pronostica fuera de la muestra
        bloque = pd.DataFrame({
            "mu": fc.mean["h.1"].values[:n] / 100,
            "sigma": np.sqrt(fc.variance["h.1"].values[:n]) / 100,
        }, index=fechas[inicio:inicio + n])  # fecha a la que aplica cada pronóstico
        bloque["nu"] = nu
        resultados.append(bloque)

    pron = pd.concat(resultados)
    if distribucion == "t":
        var, es = var_es_t(pron["mu"], pron["sigma"], pron["nu"], alpha)
    else:
        var, es = var_es_normal(pron["mu"], pron["sigma"], alpha)
    pron["VaR"], pron["ES"] = var, es
    return pron


# ---------------------------------------------------------------------------
# 5. Pronóstico rodante para los métodos no GARCH
# ---------------------------------------------------------------------------
def pronostico_var_rodante(r_port, r_activos, pesos, alpha, ventana=500,
                           nu_mc=5, n_sim=10_000, semilla=0):
    """
    VaR/CVaR a 1 día fuera de muestra con ventana móvil para tres métodos:
    histórico, normal y Monte Carlo (t multivariada). El pronóstico del día t usa
    los `ventana` días previos (t-ventana ... t-1).
    """
    rng = np.random.default_rng(semilla)
    pesos = np.asarray(pesos)
    x_port = r_port.values
    x_act = r_activos.values
    filas = []
    for t in range(ventana, len(r_port)):
        h = x_port[t - ventana:t]
        var_h, es_h = var_es_historico(h, alpha)
        var_n, es_n = var_es_normal(h.mean(), h.std(ddof=1), alpha)

        ha = x_act[t - ventana:t]
        esc = simular_t_multivariada(ha.mean(axis=0), np.cov(ha, rowvar=False), nu_mc, n_sim, rng)
        var_m, es_m = var_es_historico(esc @ pesos, alpha)
        filas.append((var_h, es_h, var_n, es_n, var_m, es_m))

    cols = pd.MultiIndex.from_product([["Histórico", "Normal", "Monte Carlo t"], ["VaR", "ES"]])
    return pd.DataFrame(filas, index=r_port.index[ventana:], columns=cols)


# ---------------------------------------------------------------------------
# 6. Backtesting del VaR
# ---------------------------------------------------------------------------
def prueba_kupiec(excepciones, alpha):
    """
    Prueba de proporción de fallas (POF) de Kupiec (1995).
    H0: la frecuencia observada de excepciones es igual a alpha.
    """
    x = np.asarray(excepciones, dtype=int)
    n, k = len(x), x.sum()
    p_hat = k / n
    if k in (0, n):
        lr = -2 * (n * np.log(1 - alpha) if k == 0 else n * np.log(alpha))
    else:
        lr = -2 * ((n - k) * np.log(1 - alpha) + k * np.log(alpha)
                   - (n - k) * np.log(1 - p_hat) - k * np.log(p_hat))
    return lr, 1 - stats.chi2.cdf(lr, 1)


def prueba_christoffersen(excepciones):
    """
    Prueba de independencia de Christoffersen (1998).
    H0: las excepciones no se agrupan (hoy no depende de ayer).
    """
    x = np.asarray(excepciones, dtype=int)
    ant, act = x[:-1], x[1:]
    n00 = np.sum((ant == 0) & (act == 0)); n01 = np.sum((ant == 0) & (act == 1))
    n10 = np.sum((ant == 1) & (act == 0)); n11 = np.sum((ant == 1) & (act == 1))
    pi0 = n01 / max(n00 + n01, 1)
    pi1 = n11 / max(n10 + n11, 1)
    pi = (n01 + n11) / max(n00 + n01 + n10 + n11, 1)

    def ll(p, a, b):  # log-verosimilitud con protección para log(0)
        return (a * np.log(1 - p) if a else 0) + (b * np.log(p) if b else 0)

    lr = -2 * (ll(pi, n00 + n10, n01 + n11) - ll(pi0, n00, n01) - ll(pi1, n10, n11))
    return lr, 1 - stats.chi2.cdf(lr, 1)


def zona_basilea(excepciones_250):
    """Semáforo del Comité de Basilea para un VaR al 99 % evaluado en 250 días."""
    if excepciones_250 <= 4:
        return "Verde"
    if excepciones_250 <= 9:
        return "Amarilla"
    return "Roja"


def resumen_backtest(r_real, var, es, alpha):
    """Tabla resumen del backtesting de un modelo de VaR/CVaR."""
    datos = pd.concat([r_real.rename("r"), var.rename("VaR"), es.rename("ES")], axis=1).dropna()
    perdida = -datos["r"]
    exc = perdida > datos["VaR"]
    lr_pof, p_pof = prueba_kupiec(exc, alpha)
    lr_ind, p_ind = prueba_christoffersen(exc)
    lr_cc = lr_pof + lr_ind
    p_cc = 1 - stats.chi2.cdf(lr_cc, 2)
    # Para el CVaR: en los días con excepción, ¿qué tan cerca estuvo el ES de la pérdida real?
    ratio_es = (perdida[exc] / datos.loc[exc, "ES"]).mean() if exc.any() else np.nan
    ultimos_250 = int(exc.iloc[-250:].sum())
    return {
        "Días evaluados": len(datos),
        "Excepciones esperadas": alpha * len(datos),
        "Excepciones observadas": int(exc.sum()),
        "Tasa observada": exc.mean(),
        "Kupiec (valor p)": p_pof,
        "Christoffersen ind. (valor p)": p_ind,
        "Cobertura condicional (valor p)": p_cc,
        "Pérdida real / ES en excepciones": ratio_es,
        "Excepciones últimos 250 días": ultimos_250,
        "Zona Basilea (últimos 250)": zona_basilea(ultimos_250) if alpha == 0.01 else "N/A",
    }
