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
           "var_break_flip", "ar1_independent"]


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


def var_hidden(seed, p=5, T=500, latent_var_change=None, change_at=0.5):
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
    X = simulate_var(sim, p + 1, T, seed, noise="t5", noise_scale=scale)[:, :p]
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
