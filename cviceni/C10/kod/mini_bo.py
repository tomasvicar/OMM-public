"""`mini_bo` – bayesovská optimalizace na padesáti řádcích.

Referenční implementace, ze které vychází hra „ty jsi akviziční funkce“
(`reporty/hra.html` má gaussovský proces přepsaný do JavaScriptu a
`hriste.py --zkontroluj` hlídá, že obojí počítá totéž).

Žádná třída, žádné rozhraní knihovny – jen tři funkce nad gaussovským
procesem:

    navrhni(x, y, rng)                   kde měřit dál
    bayesovska_optimalizace(f, ...)      celá smyčka: náhodný start, pak navrhni
    nejlepsi_z_modelu(x, y)              co nahlásit na konci

Gaussovský proces má RBF jádro s **pevnou** délkovou škálou pro každou osu
(`DELKA_JADRA`, v mg/m2 a ve dnech), pevnou amplitudou (`AMPLITUDA`) a zná
šum měření (`SIGMA_SUM`). Přednáška jádro odhaduje z dat; tady je pevné.

Jeden ukázkový běh na simulátoru pacienta:

    uv run python cviceni/C10/kod/mini_bo.py
"""

import numpy as np

from cerna_skrinka import MEZE, SIGMA_SUM, nahodne_body

DELKA_JADRA = np.array([30.4, 9.5])   # [mg/m2, dny] – pro každou osu zvlášť, nejsou srovnatelné
AMPLITUDA = 43.0                      # sm. odchylka apriorního rozdělení [body skóre]
KAPA = 2.0                            # kompromis průzkum/využití u UCB


# --- Gaussovský proces ----------------------------------------------------


def jadro_rbf(a, b):
    """k(x, x') = A^2 exp(-sum_i (x_i - x'_i)^2 / (2 l_i^2))"""
    d2 = (((a[:, None, :] - b[None, :, :]) / DELKA_JADRA) ** 2).sum(-1)
    return AMPLITUDA**2 * np.exp(-0.5 * d2)


def gp_posterior(x_data, y_data, x_dotaz):
    """Aposteriorní střední hodnota a směrodatná odchylka v bodech x_dotaz."""
    prumer = y_data.mean()
    kk = jadro_rbf(x_data, x_data) + (SIGMA_SUM**2 + 1e-8) * np.eye(len(x_data))
    ks = jadro_rbf(x_data, x_dotaz)
    alfa = np.linalg.solve(kk, y_data - prumer)
    v = np.linalg.solve(kk, ks)

    mu = prumer + ks.T @ alfa
    rozptyl = AMPLITUDA**2 - (ks * v).sum(0)
    return mu, np.sqrt(np.clip(rozptyl, 1e-12, None))


# --- Akviziční funkce (stejná jako ve hře a v notebooku) -----------------------------------------------------


def ucb(mu, sigma):
    """Horní mez spolehlivosti (upper confidence bound) – optimismus tváří v tvář nejistotě."""
    return mu + KAPA * sigma


# --- Smyčka ---------------------------------------------------------------


def navrhni(x, y, rng):
    """Kde měřit dál: argmax UCB přes 2000 náhodných kandidátů."""
    kandidati = nahodne_body(rng, 2000)
    mu, sigma = gp_posterior(x, y, kandidati)
    return kandidati[np.argmax(ucb(mu, sigma))]


def bayesovska_optimalizace(f, pocet_nahodnych=5, pocet_kroku=15, seed=0):
    """`pocet_nahodnych` náhodných bodů, pak `pocet_kroku`krát: navrhni, změř, přidej.

    `f(d, T)` je jedno drahé měření; rozpočet je `pocet_nahodnych + pocet_kroku`.
    Vrací změřené body (n, 2) a jejich hodnoty (n,).
    """
    rng = np.random.default_rng(seed)
    x = nahodne_body(rng, pocet_nahodnych)
    y = np.array([f(d, t) for d, t in x])
    for _ in range(pocet_kroku):
        bod = navrhni(x, y, rng)
        x, y = np.vstack([x, bod]), np.append(y, f(*bod))
    return x, y


def nejlepsi_z_modelu(x, y):
    """Bod, kde je STŘEDNÍ HODNOTA modelu největší – ten se hlásí.

    Nejlepší NAMĚŘENÝ bod, `x[np.argmax(y)]`, je nadsazený příznivým šumem.
    """
    dd, tt = np.linspace(*MEZE[0], 201), np.linspace(*MEZE[1], 201)
    mrizka = np.array([(d, t) for d in dd for t in tt])
    mu, _ = gp_posterior(x, y, mrizka)
    return mrizka[np.argmax(mu)]


# --- Ukázka ---------------------------------------------------------------


def main():
    import cerna_skrinka as cs

    rng = np.random.default_rng(0)
    x, y = bayesovska_optimalizace(lambda d, t: float(cs.zmer(d, t, rng)))
    namereny = x[np.argmax(y)]
    doporuceny = nejlepsi_z_modelu(x, y)
    mu, _ = gp_posterior(x, y, np.array([doporuceny]))

    print("mini_bo na simulátoru pacienta (rozpočet 20 vyhodnocení)")
    print("-" * 58)
    print(f"nejlepší měření:   {y.max():.2f} bodu "
          f"v (d, T) = ({namereny[0]:.1f}, {namereny[1]:.1f})")
    print(f"model říká:        {mu[0]:.2f} bodu "
          f"v (d, T) = ({doporuceny[0]:.1f}, {doporuceny[1]:.1f})")
    print(f"pravda:            {cs.SKORE_OPT:.2f} bodu "
          f"v ({cs.DAVKA_OPT:.0f}, {cs.INTERVAL_OPT:.0f})")
    print(f"skutečné skóre tam, kam ukazuje nejlepší měření: "
          f"{float(cs.skore(*namereny)):.2f}, kam ukazuje model: "
          f"{float(cs.skore(*doporuceny)):.2f}")


if __name__ == "__main__":
    main()
