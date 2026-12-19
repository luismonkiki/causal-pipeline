"""
Generadores del nivel H (escala de evidencia), adaptados de ``validation/vlib.py``,
``02_timeseries.py``, ``03_economia.py`` y del piloto de placebos (SPEC_ADDENDUM_01 §2).

Convención de ``links``: clave (i, j, lag) = x_i(t−lag) → x_j(t), valor = coeficiente.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["make_links", "companion_radius", "stabilize", "simulate_var", "ts_frame",
           "gen_tabular", "var_hidden", "seasonal_common", "monetary_chain", "var_env_noise",
           "var_break_flip", "ar1_independent", "factor_var", "hub_var", "factor_mixed",
           "chain_var", "THEORIST_TRUE_EDGES", "realistic32", "REAL32_NAMES", "REAL32_PLANTED",
           "REAL32_WITHIN", "REAL32_LATENT", "gauss_pair"]


def make_links(p, max_lag, seed, auto=0.5, n_cross=None, coef=(0.3, 0.6)):
    rng = np.random.default_rng(seed)
    n_cross = p if n_cross is None else n_cross
    links = {(i, i, 1): auto for i in range(p)} if auto else {}
    tries = 0
    while sum(1 for (i, j, _) in links if i != j) < n_cross and tries < 10000:
        tries += 1
        i, j = rng.choice(p, 2, replace=False)
        if any((i, j, l) in links or (j, i, l) in links for l in range(1, max_lag + 1)):
            continue
        lag = list(range(1, max_lag + 1))[len([1 for (a, b, _) in links if a != b]) % max_lag]
        links[(int(i), int(j), lag)] = float(rng.uniform(*coef) * rng.choice([-1, 1]))
    return links


def companion_radius(links, p):
    L = max(l for (_, _, l) in links)
    A = np.zeros((p * L, p * L))
    for (i, j, l), c in links.items():
        A[j, (l - 1) * p + i] += c
    if L > 1:
        A[p:, :-p] = np.eye(p * (L - 1))
    return float(np.max(np.abs(np.linalg.eigvals(A))))


def stabilize(links, p, target=0.95):
    links = dict(links)
    for _ in range(200):
        if companion_radius(links, p) < target:
            break
        for k in list(links):
            if k[0] != k[1]:
                links[k] *= 0.9
    return links


def simulate_var(links, p, T, seed, noise="t5", burn=300, regime2=None, break_at=None,
                 noise_scale=None):
    """VAR con ruido t5 (o gauss). ``noise_scale``: (T, p) multiplicador del ruido tras el burn-in."""
    rng = np.random.default_rng(seed + 1000)
    L = max(l for (_, _, l) in links)
    N = T + burn
    E = rng.standard_normal((N, p)) if noise == "gauss" else \
        rng.standard_t(5, size=(N, p)) / np.sqrt(5 / 3)
    if noise_scale is not None:
        E[burn:] *= noise_scale
    X = np.zeros((N, p))
    for t in range(L, N):
        lk = links if (regime2 is None or t < burn + break_at) else regime2
        x = E[t].copy()
        for (i, j, l), c in lk.items():
            x[j] += c * X[t - l, i]
        X[t] = x
    return X[burn:]


def ts_frame(X, freq="M", start="1980-01"):
    return pd.DataFrame(X, columns=[f"X{i}" for i in range(X.shape[1])],
                        index=pd.period_range(start, periods=X.shape[0], freq=freq))


def gen_tabular(n, p, noise, frac_nonlin, frac_hidden, seed, edges_per_node=1.0):
    """SCM aditivo ER con latentes (copia funcional de vlib.gen_tabular).

    Devuelve (df, W (p×p, W[i,j]≠0 ⇒ i→j), pares_latentes (frozenset de índices), info).
    """
    rng = np.random.default_rng(seed)
    k = int(round(frac_hidden * p))
    order = rng.permutation(p)
    W = np.zeros((p, p))
    prob = min(1.0, 2 * edges_per_node / max(p - 1, 1))
    for a in range(p):
        for b in range(a + 1, p):
            if rng.random() < prob:
                W[order[a], order[b]] = rng.uniform(0.5, 2.0) * rng.choice([-1, 1])
    nonlin = np.zeros((p, p), dtype=int)
    idx = np.argwhere(W != 0)
    rng.shuffle(idx)
    for t, (i, j) in enumerate(idx[: int(round(frac_nonlin * len(idx)))]):
        nonlin[i, j] = 1 + (t % 2)
    lat_children = []
    for _ in range(k):
        ch = rng.choice(p, size=rng.integers(2, 4), replace=False)
        lat_children.append([(c, rng.uniform(0.7, 1.5) * rng.choice([-1, 1])) for c in ch])
    L = rng.standard_normal((n, k)) if k else np.zeros((n, 0))
    X = np.zeros((n, p))

    def _noise(m):
        if noise == "gauss":
            return rng.standard_normal(m)
        return rng.laplace(scale=1 / np.sqrt(2), size=m)

    for j in order:
        x = _noise(n)
        for i in np.nonzero(W[:, j])[0]:
            z = X[:, i]
            if nonlin[i, j] == 0:
                x = x + W[i, j] * z
            else:
                zs = (z - z.mean()) / (z.std() + 1e-12)
                f = np.tanh(2 * zs) if nonlin[i, j] == 1 else (zs ** 2 - 1) / np.sqrt(2)
                x = x + W[i, j] * f * z.std()
        for li, chl in enumerate(lat_children):
            for c, w in chl:
                if c == j:
                    x = x + w * L[:, li]
        X[:, j] = x
    lat_pairs = set()
    for chl in lat_children:
        cs = [c for c, _ in chl]
        for a in range(len(cs)):
            for b in range(a + 1, len(cs)):
                lat_pairs.add(frozenset((cs[a], cs[b])))
    return pd.DataFrame(X, columns=[f"X{i}" for i in range(p)]), W, lat_pairs, {"n_latent": k}


def var_hidden(seed, p=5, T=500, latent_var_change=None, change_at=0.5, noise="t5"):
    """Caso ``hidden``: L(t−1)→Xa, L(t−2)→Xb, L AR(0.5). Espuria esperada Xa(t−1)→Xb.

    ``latent_var_change``: factor de la desviación típica del ruido de L a partir de la
    fracción ``change_at`` de la muestra (por defecto, la segunda mitad).
    """
    links = stabilize(make_links(p, 3, seed), p, 0.95)
    pairs = {(i, j) for (i, j, _) in links if i != j}
    cand = [(a, b) for a in range(p) for b in range(p)
            if a != b and (a, b) not in pairs and (b, a) not in pairs]
    a, b = cand[np.random.default_rng(seed).integers(len(cand))]
    sim = dict(links)
    sim[(p, p, 1)] = 0.5
    sim[(p, a, 1)] = 0.8
    sim[(p, b, 2)] = 0.8
    scale = None
    if latent_var_change:
        scale = np.ones((T, p + 1))
        scale[int(change_at * T):, p] = latent_var_change
    X = simulate_var(sim, p + 1, T, seed, noise=noise, noise_scale=scale)[:, :p]
    return ts_frame(X), links, (a, b)


def seasonal_common(seed, T=240):
    """E4: 3 series mensuales = seno de periodo 12 + AR(0.3), sin causalidad."""
    rng = np.random.default_rng(seed)
    t = np.arange(T)
    cols = {}
    for i in range(3):
        e = rng.standard_t(6, size=T + 200)
        x = np.zeros(T + 200)
        for k in range(1, T + 200):
            x[k] = 0.3 * x[k - 1] + e[k]
        cols[f"S{i}"] = 2.0 * np.sin(2 * np.pi * t / 12 + 0.2 * i) + x[200:]
    return pd.DataFrame(cols, index=pd.period_range("1995-01", periods=T, freq="M"))


def monetary_chain(seed, T=500):
    """E5: tasa(t−1)→crédito, crédito(t−2)→inversión, inversión(t−1)→producto,
    producto(t−1)→desempleo; inflación AR independiente."""
    rng = np.random.default_rng(seed)
    N = T + 200
    e = rng.standard_t(6, size=(N, 6))
    tasa, cred, inv, prod, des, infl = (np.zeros(N) for _ in range(6))
    for t in range(2, N):
        tasa[t] = 0.8 * tasa[t - 1] + 0.5 * e[t, 0]
        cred[t] = 0.5 * cred[t - 1] - 0.6 * tasa[t - 1] + e[t, 1]
        inv[t] = 0.5 * inv[t - 1] + 0.5 * cred[t - 2] + e[t, 2]
        prod[t] = 0.5 * prod[t - 1] + 0.5 * inv[t - 1] + e[t, 3]
        des[t] = 0.6 * des[t - 1] - 0.4 * prod[t - 1] + e[t, 4]
        infl[t] = 0.6 * infl[t - 1] + e[t, 5]
    d = pd.DataFrame(dict(tasa=tasa, credito=cred, inversion=inv, producto=prod,
                          desempleo=des, inflacion=infl)).iloc[200:]
    d.index = pd.period_range("1990-01", periods=T, freq="M")
    truth = {("tasa", "credito", 1), ("credito", "inversion", 2), ("inversion", "producto", 1),
             ("producto", "desempleo", 1)}
    return d, truth


def var_env_noise(seed, p=5, T=900):
    """H8: VAR con mecanismos fijos; solo cambia, por tercios, la varianza del ruido de las
    fuentes RAÍZ (variables sin padres cruzados). Así ningún objetivo ve intervenido su propio
    mecanismo (supuesto de ICP) y los entornos son informativos para todas las fuentes.

    Estructura fija: X0→X2 (lag 1), X1→X3 (lag 2), X2→X4 (lag 1), X0→X4 (lag 3); autolazos 0.5.
    """
    rng = np.random.default_rng(seed)
    links = {(i, i, 1): 0.5 for i in range(p)}
    for (i, j, l) in [(0, 2, 1), (1, 3, 2), (2, 4, 1), (0, 4, 3)]:
        links[(i, j, l)] = float(rng.uniform(0.3, 0.6) * rng.choice([-1, 1]))
    links = stabilize(links, p, 0.9)
    scale = np.ones((T, p))
    for k, f in enumerate([1.0, 2.5, 0.6]):
        scale[k * T // 3:(k + 1) * T // 3, [0, 1]] = f
    X = simulate_var(links, p, T, seed, noise="t5", noise_scale=scale)
    return ts_frame(X), links


def var_break_flip(seed, p=5, T=500):
    """``break_flip``: los coeficientes cruzados cambian de signo a mitad de muestra."""
    links = stabilize(make_links(p, 3, seed, n_cross=p), p, 0.95)
    reg2 = {k: (v if k[0] == k[1] else -v) for k, v in links.items()}
    X = simulate_var(links, p, T, seed, noise="t5", regime2=reg2, break_at=T // 2)
    return ts_frame(X), links


def ar1_independent(seed, p=30, T=600):
    """Control negativo en series: p AR(1) independientes con φ ~ U(0.3, 0.9)."""
    rng = np.random.default_rng(seed + 99)
    phi = rng.uniform(0.3, 0.9, p)
    X = np.zeros((T + 200, p))
    E = rng.standard_normal((T + 200, p))
    for t in range(1, T + 200):
        X[t] = phi * X[t - 1] + E[t]
    return ts_frame(X[200:])


def _t5(rng, size):
    return rng.standard_t(5, size=size) / np.sqrt(5 / 3)


def factor_var(seed, k=10, p=30, T=1000, lam=(0.5, 1.0), rho_L=0.8, burn=300, shocks=None,
               shock_size=10.0):
    """R65 / §2.1: VAR(1) con p series, ruido t5, latente L AR(ρ_L) que carga en X0..X_{k−1}
    (contemporáneo, carga ±U(lam)). Aristas verdaderas: X21(t−1)→X20 y X0(t−1)→X22 (fuente
    cargada en el factor). Autolazos U(0.2, 0.5).

    ``shocks``: posiciones (filas de la salida) donde se suma ±``shock_size`` a la innovación
    del latente (choques plantados del factor, R67).

    Devuelve (DataFrame, links verdaderos entre observadas, lista de series cargadas).
    """
    rng = np.random.default_rng(seed + 7_000)
    a = rng.uniform(0.2, 0.5, p)
    ld = np.zeros(p)
    ld[:k] = rng.uniform(*lam, k) * rng.choice([-1, 1], k)
    links = {(i, i, 1): float(a[i]) for i in range(p)}
    links[(21, 20, 1)] = 0.5
    links[(0, 22, 1)] = 0.5
    N = T + burn
    E, eL = _t5(rng, (N, p)), _t5(rng, N)
    for j, pos in enumerate(shocks or ()):
        eL[burn + int(pos)] += shock_size * (1 if j % 2 == 0 else -1)
    X, L = np.zeros((N, p)), np.zeros(N)
    for t in range(1, N):
        L[t] = rho_L * L[t - 1] + eL[t]
        x = E[t] + ld * L[t]
        for (i, j, l), c in links.items():
            x[j] += c * X[t - l, i]
        X[t] = x
    return ts_frame(X[burn:]), links, list(range(k))


def hub_var(seed, lag=1, p=30, T=1000, b=(0.4, 0.8), n_children=9, burn=300):
    """R65 / §2.1: hub observado X0 → X1..X9 con rezago ``lag`` (0, 1, 2), sin latente; ruido
    t5, autolazos U(0.2, 0.5) y coeficientes ±U(b). Devuelve (DataFrame, links)."""
    rng = np.random.default_rng(seed + 8_000)
    a = rng.uniform(0.2, 0.5, p)
    links = {(i, i, 1): float(a[i]) for i in range(p)}
    for j in range(1, n_children + 1):
        links[(0, j, lag)] = float(rng.uniform(*b) * rng.choice([-1, 1]))
    N = T + burn
    E = _t5(rng, (N, p))
    X = np.zeros((N, p))
    for t in range(2, N):
        x = E[t].copy()
        for (i, j, l), c in links.items():
            if l == 0:
                continue
            x[j] += c * X[t - l, i]
        if lag == 0:  # el hub es raíz: su valor contemporáneo ya está completo
            x0 = x[0]
            for j in range(1, n_children + 1):
                x[j] += links[(0, j, 0)] * x0
        X[t] = x
    return ts_frame(X[burn:]), links


# DGP del teórico (work/theory/r_factor_common.simulate, iteración 8), portado tal cual
THEORIST_TRUE_EDGES = [(10, 1, 25, "E1"), (26, 1, 27, "E2"), (28, 0, 29, "E3"), (20, 2, 21, "E4"),
                       (22, 1, 11, "E5")]


def factor_mixed(seed, kind="latente", k=0, hub_lag=None, b=0.5, lam0=None, dyn=False,
                 n_children=9, p=30, T=1000, burn=300):
    """DGP del teórico (r_factor_common.simulate). X_i(t) = a_i X_i(t−1) + λ_i L(t−d_i) + aristas
    + e_i, a_i ~ U(0.2, 0.6), ruido t5. ``latente``: L AR(1) φ = 0.6 carga en X10..X(10+k−1),
    λ ~ ±U(0.6, 1.0), d_i ∈ {0, 1, 2} cíclico si ``dyn``; ``hub``: X0 (a = 0.6) → X1..Xn con
    coeficiente b y rezago ``hub_lag``; ``mixto``: ambos. Aristas verdaderas E1–E5 (coef 0.35):
    X10(t−1)→X25, X26(t−1)→X27, X28(t)→X29, X20(t−2)→X21, X22(t−1)→X11.

    Devuelve (DataFrame, padres {t: {(v, lag)}} con los autolazos, info con ``edges`` (s, lag, t,
    etiqueta) y ``loaded``).
    """
    rng = np.random.default_rng(seed + 9_000)
    N = T + burn
    a = rng.uniform(0.2, 0.6, p)
    e = _t5(rng, (N, p))
    loaded = list(range(10, 10 + k)) if kind in ("latente", "mixto") else []
    lam = np.zeros(p)
    d = np.zeros(p, int)
    for j, i in enumerate(loaded):
        lam[i] = rng.uniform(0.6, 1.0) * rng.choice([-1, 1])
        d[i] = (j % 3) if dyn else 0
    if lam0 is not None and loaded:
        lam[loaded[0]] = lam0
    L = np.zeros(N)
    eL = _t5(rng, N)
    edges = list(THEORIST_TRUE_EDGES)
    if kind in ("hub", "mixto"):
        a[0] = 0.6
        edges = edges + [(0, hub_lag, i, "hub") for i in range(1, 1 + n_children)]
    X = np.zeros((N, p))
    for t in range(3, N):
        L[t] = 0.6 * L[t - 1] + eL[t]
        X[t] = a * X[t - 1] + e[t] + lam * L[t - d]
        for (s, lg, tt, lab) in edges:
            if lg > 0:
                X[t, tt] += (b if lab == "hub" else 0.35) * X[t - lg, s]
        for (s, lg, tt, lab) in edges:
            if lg == 0:
                X[t, tt] += (b if lab == "hub" else 0.35) * X[t, s]
    pa = {i: {(i, 1)} for i in range(p)}
    for (s, lg, tt, _) in edges:
        pa[tt].add((s, lg))
    return ts_frame(X[burn:]), pa, {"edges": edges, "loaded": loaded}


def chain_var(seed, mode="timeseries", lag=0, c=0.7, length=12, p=30, T=1000, burn=300):
    """Cadena observada X0 → X1 → … → X(length−1) (coef ``c``, rezago ``lag``), sin latente;
    ruido t5 y, en series, autolazos 0.4 en todas. En tabular las filas se permutan.
    Devuelve (DataFrame, padres {t: {(v, lag)}})."""
    rng = np.random.default_rng(seed + 10_000)
    N = T + burn
    E = _t5(rng, (N, p))
    X = np.zeros((N, p))
    for t in range(2, N):
        x = E[t].copy()
        if mode == "timeseries":
            x += 0.4 * X[t - 1]
        for j in range(1, length):
            x[j] += c * (x[j - 1] if lag == 0 else X[t - 1, j - 1])
        X[t] = x
    X = X[burn:]
    if mode == "tabular":
        X = X[rng.permutation(len(X))]
    pa = {j: ({(j, 1)} if mode == "timeseries" else set()) for j in range(p)}
    for j in range(1, length):
        pa[j].add((j - 1, lag))
    df = ts_frame(X) if mode == "timeseries" else pd.DataFrame(X, columns=[f"X{i}" for i in range(p)])
    return df, pa


# ── Caso realista de validation/11_descubrimiento.py (HR1), portado tal cual ──
REAL32_NAMES = [
    "precio_frijol", "precio_maiz_tortilla", "precio_carne", "precio_energia_electrica",
    "precio_gasolina", "inflacion_subyacente", "precio_vivienda", "precio_petroleo",
    "lluvia_norte", "lluvia_sur", "temp_norte", "temp_centro", "indice_enso",
    "humedad_suelo", "dias_helada", "radiacion_solar",
    "export_hortalizas", "export_manufacturas", "export_autos", "import_maiz",
    "import_combustibles", "import_bienes_capital", "volumen_puertos", "export_carne",
    "remesas",
    "tc_mxn_usd", "tc_mxn_eur", "tasa_banxico", "tasa_fed", "riesgo_pais",
    "indice_bolsa", "reservas",
]
REAL32_DOMAINS = {"precios": REAL32_NAMES[0:8], "clima": REAL32_NAMES[8:16],
                  "comercio": REAL32_NAMES[16:25], "finanzas": REAL32_NAMES[25:32]}
REAL32_PLANTED = {("lluvia_norte", "precio_frijol", 2), ("tc_mxn_usd", "export_hortalizas", 1),
                  ("indice_enso", "import_maiz", 3)}
REAL32_WITHIN = {("precio_petroleo", "precio_gasolina", 1), ("precio_gasolina", "inflacion_subyacente", 1),
                 ("precio_maiz_tortilla", "precio_carne", 2), ("lluvia_norte", "humedad_suelo", 1),
                 ("temp_norte", "dias_helada", 0), ("export_autos", "volumen_puertos", 1),
                 ("tasa_fed", "tasa_banxico", 1), ("tasa_banxico", "tc_mxn_usd", 1),
                 ("riesgo_pais", "tc_mxn_eur", 1), ("indice_bolsa", "reservas", 2)}
REAL32_LATENT = ["precio_petroleo", "export_manufacturas", "tc_mxn_usd"]
_R32_SEASONAL = ["lluvia_norte", "lluvia_sur", "temp_norte", "temp_centro", "humedad_suelo",
                 "dias_helada", "radiacion_solar", "precio_frijol", "precio_maiz_tortilla",
                 "precio_energia_electrica", "export_hortalizas", "export_carne"]
_R32_TREND = ["export_hortalizas", "export_manufacturas", "export_autos", "import_maiz",
              "import_combustibles", "import_bienes_capital", "volumen_puertos", "export_carne",
              "remesas"]
_R32_I1 = ["precio_carne", "precio_vivienda", "inflacion_subyacente"]


def realistic32(seed, T=360, burn=200):
    """``simulate`` de validation/11_descubrimiento.py: 32 series mensuales de 4 dominios, 3
    relaciones plantadas entre dominios, 10 dentro de dominios, tendencias, estacionalidad y un
    confusor oculto «demanda global» (AR 0.8) que mueve precio_petroleo(t),
    export_manufacturas(t−1) y tc_mxn_usd(t)."""
    rng = np.random.default_rng(seed)
    names = REAL32_NAMES
    p = len(names)
    ix = {n: i for i, n in enumerate(names)}
    N = T + burn
    auto = rng.uniform(0.3, 0.7, p)
    coef = {}
    for (s, t, l) in sorted(REAL32_PLANTED):  # sorted: los sets de str dependen de PYTHONHASHSEED
        coef[(ix[s], ix[t], l)] = 0.35
    for (s, t, l) in sorted(REAL32_WITHIN):
        coef[(ix[s], ix[t], l)] = rng.uniform(0.3, 0.5) * rng.choice([-1, 1])
    L = np.zeros(N)
    eL = rng.standard_normal(N)
    E = rng.standard_t(6, size=(N, p)) / np.sqrt(1.5)
    X = np.zeros((N, p))
    month = np.arange(N) % 12
    seas = np.zeros((N, p))
    for nme in _R32_SEASONAL:
        ph = rng.uniform(0, 2 * np.pi)
        seas[:, ix[nme]] = 1.5 * np.sin(2 * np.pi * month / 12 + ph)
    for t in range(3, N):
        L[t] = 0.8 * L[t - 1] + eL[t]
        x = auto * X[t - 1] + E[t]
        for (i, j, l), c in coef.items():
            if l == 0:
                continue
            x[j] += c * X[t - l, i]
        x[ix["precio_petroleo"]] += 0.8 * L[t]
        x[ix["export_manufacturas"]] += 0.8 * L[t - 1]
        x[ix["tc_mxn_usd"]] += 0.8 * L[t]
        for (i, j, l), c in coef.items():
            if l == 0:
                x[j] += c * x[i]
        X[t] = x
    X = X[burn:] + seas[burn:]
    tt = np.arange(T)
    for nme in _R32_TREND:
        X[:, ix[nme]] += 0.01 * tt
    for nme in _R32_I1:
        X[:, ix[nme]] = np.cumsum(X[:, ix[nme]]) * 0.3
    return pd.DataFrame(X, columns=names, index=pd.period_range("1995-01", periods=T, freq="M"))


def gauss_pair(seed, kind, n=1000, beta=0.6, gamma=0.8, noise="gauss"):
    """Pares de R01 (HN1/HN2): ``causa`` x → y; ``confusor`` x ← L → y; ``causa_confusor``
    ambos. Devuelve (DataFrame con x, y; True si x → y es causal)."""
    rng = np.random.default_rng(seed + 40_000)

    def e(m):
        return rng.standard_normal(m) if noise == "gauss" else rng.laplace(scale=1 / np.sqrt(2), size=m)

    L = e(n)
    x = e(n) + (gamma * L if kind != "causa" else 0.0)
    y = e(n) + (beta * x if kind != "confusor" else 0.0) + (gamma * L if kind != "causa" else 0.0)
    return pd.DataFrame({"x": x, "y": y}), kind != "confusor"


def _common_driver_frame(seed, kind, n=1000, p=10):
    """IT10-2. ``kind="hetero"`` (HH1): Z0 observada es causa común de X1…X9, con errores de
    escala exp(0.8·Z0), y hay 4 aristas lineales entre las X. ``kind="nolin"`` (HH2): X1…X6
    dependen de Z0 y de Z0² − 1, X7…X9 no dependen de Z0, y hay 3 aristas lineales entre las X.
    Devuelve (df, W) con W[i, j] ≠ 0 ⇒ i → j (incluye las aristas desde Z0)."""
    rng = np.random.default_rng(seed + (50_000 if kind == "hetero" else 60_000))
    W = np.zeros((p, p))
    z = rng.standard_normal(n)
    X = np.zeros((n, p))
    X[:, 0] = z
    k_edges = 4 if kind == "hetero" else 3
    xs = np.arange(1, p)
    pairs = [(int(a), int(b)) for i, a in enumerate(xs) for b in xs[i + 1:]]
    sel = rng.choice(len(pairs), size=k_edges, replace=False)
    edges = sorted(pairs[i] for i in sel)
    for j in xs:
        e = rng.standard_normal(n)
        if kind == "hetero":
            a = rng.uniform(0.5, 1.5) * rng.choice([-1, 1])
            X[:, j] = a * z + np.exp(0.8 * z) * e
            W[0, j] = a
        elif j <= 6:
            b = rng.uniform(0.3, 0.8) * rng.choice([-1, 1])
            c = rng.uniform(0.7, 1.2) * rng.choice([-1, 1])
            X[:, j] = b * z + c * (z ** 2 - 1) + e
            W[0, j] = b if b != 0 else c
        else:
            X[:, j] = e
        for (i, jj) in edges:
            if jj == j:
                w = rng.uniform(0.5, 1.0) * rng.choice([-1, 1])
                X[:, j] += w * X[:, i]
                W[i, j] = w
    cols = ["Z0"] + [f"X{j}" for j in xs]
    return pd.DataFrame(X, columns=cols), W


def hetero_common(seed):
    return _common_driver_frame(seed, "hetero")


def nonlin_common(seed):
    return _common_driver_frame(seed, "nolin")


def env_tabular(seed, n=1500, p=10, n_latent=2, n_shift=3, p_latent_shift=0.5, edges_per_node=1.0):
    """IT11-6 (caso HE1): SCM lineal gaussiano ER con latentes y 3 entornos del usuario.

    En los entornos 1 y 2 se desplaza la media de ``n_shift`` nodos observados al azar
    (±U(1, 2)) y, con probabilidad ``p_latent_shift``, la de un latente (modo de falla
    declarado). Gaussiano a propósito: LiNGAM no ayuda a orientar.

    Devuelve (df, W, pares_latentes, entornos (Series), nodos observados desplazados).
    """
    rng = np.random.default_rng(seed)
    order = rng.permutation(p)
    W = np.zeros((p, p))
    prob = min(1.0, 2 * edges_per_node / max(p - 1, 1))
    for a in range(p):
        for b in range(a + 1, p):
            if rng.random() < prob:
                W[order[a], order[b]] = rng.uniform(0.5, 1.5) * rng.choice([-1, 1])
    lat_children = []
    for _ in range(n_latent):
        ch = rng.choice(p, size=rng.integers(2, 4), replace=False)
        lat_children.append([(c, rng.uniform(0.7, 1.5) * rng.choice([-1, 1])) for c in ch])
    env = rng.integers(0, 3, n)
    shift_obs = np.zeros((3, p))
    shift_lat = np.zeros((3, n_latent))
    shifted = set()
    for e in (1, 2):
        for j in rng.choice(p, size=n_shift, replace=False):
            shift_obs[e, j] = rng.uniform(1.0, 2.0) * rng.choice([-1, 1])
            shifted.add(int(j))
        if n_latent and rng.random() < p_latent_shift:
            shift_lat[e, rng.integers(n_latent)] = rng.uniform(1.0, 2.0) * rng.choice([-1, 1])
    L = rng.standard_normal((n, n_latent)) + shift_lat[env]
    X = np.zeros((n, p))
    for j in order:
        x = rng.standard_normal(n) + shift_obs[env, j]
        for i in np.nonzero(W[:, j])[0]:
            x = x + W[i, j] * X[:, i]
        for li, chl in enumerate(lat_children):
            for c, w in chl:
                if c == j:
                    x = x + w * L[:, li]
        X[:, j] = x
    lat_pairs = set()
    for chl in lat_children:
        cs = [c for c, _ in chl]
        for a in range(len(cs)):
            for b in range(a + 1, len(cs)):
                lat_pairs.add(frozenset((cs[a], cs[b])))
    df = pd.DataFrame(X, columns=[f"X{i}" for i in range(p)])
    return df, W, lat_pairs, pd.Series(env.astype(str), name="entorno"), shifted
