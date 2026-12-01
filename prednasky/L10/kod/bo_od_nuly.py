"""Bayesovská optimalizace od nuly — celá metoda na jednu obrazovku.

Hledáme dávkovací režim z přednášky: dávku `d` (20–100 mg/m²) a interval
mezi cykly `T` (10–35 dní). Simulátor pacienta `skore` hraje drahou černou
skříňku: vrátí jedno číslo a my k němu přičteme šum měření.

Je to přesně běh ze slidu „Totéž ve dvou proměnných“: 4 startovní body
a 8 kroků, na konci změřeno 46,61 a doporučení modelu se skutečným skóre
42,08 (optimum je 42,13).

    cd prednasky/L10/kod && uv run python bo_od_nuly.py
"""

import numpy as np
from scipy.stats import norm

from spolecne import skore            # simulátor pacienta (bez šumu)

rng = np.random.default_rng(4)
SUM = 2.0                             # šum jednoho měření [body skóre]
DELKA, AMPLITUDA = 0.38, 43.0         # jádro: jak daleko dohlédnu, jak velké výkyvy čekám

# Kandidáti: mřížka 61 × 61 režimů (dávka, interval). Jen z nich se vybírá.
d, t = np.meshgrid(np.linspace(20, 100, 61), np.linspace(10, 35, 61), indexing="ij")
kandidati = np.column_stack([d.ravel(), t.ravel()])


def jadro(a, b):
    """Podobnost každého bodu z `a` s každým bodem z `b`."""
    a = (a - [20, 10]) / [80, 25]     # mg/m² a dny na společnou škálu 0–1
    b = (b - [20, 10]) / [80, 25]
    vzdalenost2 = ((a[:, None, :] - b[None, :, :]) ** 2).sum(axis=2)
    return AMPLITUDA**2 * np.exp(-vzdalenost2 / (2 * DELKA**2))


def model(X, y):
    """Gaussovský proces: odhad mu a nejistota sigma ve všech kandidátech."""
    K = jadro(X, X) + SUM**2 * np.eye(len(X))
    k = jadro(X, kandidati)
    mu = y.mean() + k.T @ np.linalg.solve(K, y - y.mean())
    sigma = np.sqrt(AMPLITUDA**2 - (k * np.linalg.solve(K, k)).sum(axis=0))
    return mu, sigma


# 1) čtyři startovní body rozházené po oblasti — ještě bez modelu
X = np.column_stack([rng.permutation([36.0, 52.0, 68.0, 84.0]),
                     rng.permutation([15.0, 20.0, 25.0, 30.0])])
y = skore(X[:, 0], X[:, 1]) + rng.normal(0, SUM, size=4)

for krok in range(1, 9):
    # 2) model z dosavadních měření
    mu, sigma = model(X, y)

    # 3) akvizice EI: o kolik čekám, že překonám dosud nejlepší měření
    z = (mu - y.max()) / sigma
    ei = (mu - y.max()) * norm.cdf(z) + sigma * norm.pdf(z)
    novy = kandidati[np.argmax(ei)]

    # 4) jedno drahé vyhodnocení a 5) doplnění dat
    y_novy = skore(*novy) + rng.normal(0, SUM)
    X = np.vstack([X, novy])
    y = np.append(y, y_novy)
    print(f"krok {krok}: d = {novy[0]:5.1f}, T = {novy[1]:4.1f}  ->  změřeno {y_novy:7.2f}")

# Doporučí se maximum modelu, ne nejlepší měření — to je nadhodnocené šumem.
mu, sigma = model(X, y)
doporuceni = kandidati[np.argmax(mu)]
nejlepsi = X[np.argmax(y)]
print(f"\nnejlepší měření:   d = {nejlepsi[0]:.1f}, T = {nejlepsi[1]:.1f}, "
      f"změřeno {y.max():.2f}, skutečně {skore(*nejlepsi):.2f}")
print(f"doporučení modelu: d = {doporuceni[0]:.1f}, T = {doporuceni[1]:.1f}, "
      f"skutečně {skore(*doporuceni):.2f}  (optimum 42,13)")
