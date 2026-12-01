"""Obrázky úvodu desáté přednášky — tři světy optimalizace.

Vzniknou tři malé obrázky pro slide „Kde jsme v předmětu“, každý kreslí tutéž
otázku („kde je nejlepší x?“) v jiné situaci:

* `svet-vzorec.svg`  — konvexní úloha se vzorcem: celá křivka je vidět,
  derivace ukazuje směr a v minimu je jistota;
* `svet-rychla.svg`  — rychlá černá skříňka: funkce vidět není, ale 160
  levných pokusů ji „ohmatají“;
* `svet-pomala.svg`  — pomalá černá skříňka: šest drahých měření, zbytek
  musí doplnit model s pásem nejistoty.

Krajina obou černých skříněk je **schematická** (dva kopce, ne simulátor
pacienta); model na třetím obrázku je ale opravdový gaussovský proces ze
`spolecne.gp_posterior`, ne ručně nakreslený pás.

Spouští se samostatně::

    cd prednasky/L10/kod && uv run python obrazky_blok0.py
"""

import numpy as np
import matplotlib.pyplot as plt

import spolecne as s

# Barvy tří světů — stejné na slidu 3, ve widgetu i na závěrečné mapě.
BARVA_VZOREC = s.MODRA
BARVA_RYCHLA = s.TYRKYSOVA
BARVA_POMALA = "#b36b00"
SEDA = "#8796a0"

ROZMER = (4.3, 1.85)
SEED_OBRAZKU = 3

# Šest drahých měření pomalé černé skříňky (poloha na ose x).
MERENI_X = np.array([0.05, 0.22, 0.38, 0.55, 0.85, 0.96])
DELKA_SCHEMA = 0.11       # délková škála jádra pro schematickou krajinu
AMPLITUDA_SCHEMA = 0.55
SUM_SCHEMA = 0.02


def krajina_schema(x):
    """Schematická krajina černé skříňky: nižší kopec vlevo, vyšší vpravo."""
    x = np.asarray(x, dtype=float)
    return (0.62 * np.exp(-((x - 0.25) / 0.11) ** 2)
            + 1.00 * np.exp(-((x - 0.70) / 0.085) ** 2)
            + 0.10 * np.sin(11.0 * x))


def _platno():
    fig, osa = plt.subplots(figsize=ROZMER)
    osa.set(xlim=(0, 1), ylim=(-0.62, 1.62), xticks=[], yticks=[])
    for strana in ("top", "right", "left"):
        osa.spines[strana].set_visible(False)
    osa.spines["bottom"].set_color("#b9c7cf")
    osa.set_xlabel(r"$x$", fontsize=11, color="#3d4a55", labelpad=1)
    return fig, osa


def svet_vzorec() -> None:
    """Konvexní funkce se vzorcem: vidím ji celou a derivace ukazuje směr."""
    fig, osa = _platno()
    x = np.linspace(0, 1, 300)

    def f(u):
        return 3.2 * (u - 0.58) ** 2 - 0.12

    osa.plot(x, f(x), color=BARVA_VZOREC, linewidth=2.8, zorder=3)

    # tečna v bodě vlevo od minima a šipka „z kopce“
    x0 = 0.20
    sklon = 6.4 * (x0 - 0.58)
    u = np.array([x0 - 0.13, x0 + 0.13])
    osa.plot(u, f(x0) + sklon * (u - x0), color=s.ORANZOVA, linewidth=2.2,
             zorder=4)
    osa.scatter([x0], [f(x0)], s=46, color=s.ORANZOVA, edgecolor="white",
                linewidth=1.2, zorder=5)
    osa.annotate("", xy=(0.46, 0.02), xytext=(0.30, 0.22),
                 arrowprops={"arrowstyle": "-|>", "color": s.ORANZOVA,
                             "linewidth": 2.0, "mutation_scale": 15})
    osa.text(0.04, 1.46, "derivace ukazuje směr", ha="left", va="center",
             fontsize=11, color="#9a6200", weight="bold")

    osa.scatter([0.58], [f(0.58)], s=260, marker="*", color="#1f9d55",
                edgecolor="white", linewidth=1.1, zorder=6)
    osa.text(0.58, -0.47, "optimum – a líp to nejde", ha="center",
             va="center", fontsize=11, color="#127040", weight="bold")
    osa.text(0.97, 1.46, "vidím celou křivku", ha="right", va="center",
             fontsize=11, color=BARVA_VZOREC, weight="bold")
    fig.tight_layout(pad=0.3)
    s.uloz(fig, "svet-vzorec")


def svet_rychla() -> None:
    """Rychlá černá skříňka: křivka není vidět, ale pokusů jsou stovky."""
    fig, osa = _platno()
    x = np.linspace(0, 1, 400)
    osa.plot(x, krajina_schema(x), color=SEDA, linewidth=1.4,
             linestyle=(0, (4, 3)), alpha=0.75, zorder=2)

    rng = np.random.default_rng(SEED_OBRAZKU)
    pokusy = rng.uniform(0.01, 0.99, 160)
    hodnoty = krajina_schema(pokusy)
    osa.scatter(pokusy, hodnoty, s=15, color=BARVA_RYCHLA, alpha=0.8,
                linewidth=0, zorder=3)
    nej = int(np.argmax(hodnoty))
    osa.scatter([pokusy[nej]], [hodnoty[nej]], s=230, marker="*",
                color=s.ORANZOVA, edgecolor="white", linewidth=1.1, zorder=6)
    osa.text(0.03, 1.46, "spousta levných pokusů", ha="left", va="center",
             fontsize=11, color=BARVA_RYCHLA, weight="bold")
    osa.text(0.98, -0.47, "nejlepší nalezený – bez záruky",
             ha="right", va="center", fontsize=11, color="#9a6200",
             weight="bold")
    fig.tight_layout(pad=0.3)
    s.uloz(fig, "svet-rychla")


def svet_pomala() -> None:
    """Pomalá černá skříňka: šest měření a gaussovský proces mezi nimi."""
    fig, osa = _platno()
    x = np.linspace(0, 1, 400)
    osa.plot(x, krajina_schema(x), color=SEDA, linewidth=1.4,
             linestyle=(0, (4, 3)), alpha=0.75, zorder=2)

    y = krajina_schema(MERENI_X)
    mu, sigma = s.gp_posterior(MERENI_X[:, None], y, x[:, None],
                               delka=DELKA_SCHEMA, amplituda=AMPLITUDA_SCHEMA,
                               sum_=SUM_SCHEMA)
    osa.fill_between(x, mu - 2 * sigma, mu + 2 * sigma, color=BARVA_POMALA,
                     alpha=0.20, linewidth=0, zorder=1)
    osa.plot(x, mu, color=BARVA_POMALA, linewidth=2.4, zorder=3)
    osa.scatter(MERENI_X, y, s=58, color=s.MODRA, edgecolor="white",
                linewidth=1.3, zorder=5)

    # kam by se zeptala akvizice UCB (kapa jako v celé přednášce)
    ucb = s.akvizice_ucb(mu, sigma)
    kam = float(x[int(np.argmax(ucb))])
    osa.text(kam, -0.47, "kam se zeptat teď?", ha="center", va="center",
             fontsize=11, color=s.CERVENA, weight="bold")
    osa.plot([kam, kam], [-0.33, 1.30], color=s.CERVENA, linewidth=1.6,
             linestyle=":", zorder=4)
    osa.text(0.03, 1.46, "šest drahých měření + model", ha="left",
             va="center", fontsize=11, color="#8a5200", weight="bold")
    fig.tight_layout(pad=0.3)
    s.uloz(fig, "svet-pomala")
    return kam


def main() -> None:
    svet_vzorec()
    svet_rychla()
    kam = svet_pomala()
    print(f"svet-pomala: UCB se pta v x = {kam:.3f} "
          f"(vyssi kopec schematu je v x = 0,70)")
    print("hotovo:", s.OUT)


if __name__ == "__main__":
    main()
