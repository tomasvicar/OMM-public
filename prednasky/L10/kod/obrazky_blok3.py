"""Obrázky k bloku 3 desáté přednášky: akviziční funkce.

Vytváří čtyři obrázky:

* `dva-extremy.svg` — dvě špatné strategie vedle sebe na témž modelu: čistě
  hladová (jdi do maxima střední hodnoty) utratí celý rozpočet na kopci, který
  už zná, čistě zvědavá (jdi do maxima nejistoty) prostor rovnoměrně zmapuje,
  ale nikdy neoptimalizuje;
* `akvizice-ei.svg` — model nahoře, očekávané zlepšení dole a jeho maximum;
* `ucb-kapa.gif` — jak se s rostoucím $\\kappa$ stěhuje bod vybraný akvizicí UCB
  od jistoty k neznámu; horní panel navíc ukazuje dva kandidáty A a B ze slidu
  (`KANDIDATI_1D`): PI a EI dají přednost dobře změřenému A, UCB s kappa = 2
  skoro neviděnému B. Na slidu ji zastupuje interaktivní widget se stejnými
  čísla (`_blok3.qmd`, prefix `l10b3-`); GIF zůstává jako záloha;
* `vnitrni-uloha.svg` — maximalizace akvizice je sama optimalizační úloha:
  gradientní výstup po křivce UCB (kappa = 2) z osmi náhodných startů, část
  skončí v lokálním maximu na okraji, nejlepší z nich je globální maximum.

Všechny tři obrázky jsou **řez krajinou při T = 21 dní**: v jednom rozměru je
vidět pás nejistoty, což je přesně to, o čem blok mluví. Řez má svoje vlastní
měřítko, takže má i vlastní hyperparametry jádra (`DELKA_1D`, `AMPLITUDA_1D`);
dvourozměrné hodnoty ze `spolecne.py` by v řezu daly model tak hladký, že by
z obrázku nebylo poznat vůbec nic.

Spouští se samostatně::

    cd prednasky/L10/kod && uv run python obrazky_blok3.py
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

import spolecne as s

STITEK = {"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 1.6}

# --- Řez krajinou při T = 21 dní ------------------------------------------

T_REZ = 21.0
DAVKY = np.linspace(*s.MEZE[0], 401)
BODY_1D = np.array([24.0, 32.0, 40.0, 88.0])   # tři měření na úbočí a jedno daleko
DELKA_1D = 0.18                          # délková škála jádra v řezu
AMPLITUDA_1D = 22.0                      # amplituda jádra v řezu [body skóre]
Y_MEZE = (-22.0, 70.0)


def _cesky(hodnota: float, desetin: int = 1) -> str:
    return f"{hodnota:.{desetin}f}".replace(".", ",")


def _model(body, hodnoty, osa=DAVKY):
    """Aposteriorní střední hodnota a nejistota modelu v řezu."""
    dolni, horni = s.MEZE[0]
    prevod = lambda x: ((np.asarray(x, float) - dolni) / (horni - dolni))[:, None]
    return s.gp_posterior(prevod(body), np.asarray(hodnoty, float), prevod(osa),
                          delka=DELKA_1D, amplituda=AMPLITUDA_1D)


def _zmer(body):
    """Skóre řezu v zadaných dávkách (bez šumu, aby byly obrázky stabilní)."""
    return s.skore(np.asarray(body, float), T_REZ)


def _kresli_model(osa_grafu, body, hodnoty, pas=True):
    """Skutečná funkce, měření a model s pásem nejistoty."""
    mu, sigma = _model(body, hodnoty)
    osa_grafu.plot(DAVKY, s.skore(DAVKY, T_REZ), color=s.MODRA, lw=1.6, ls=(0, (5, 3)),
                   label="skutečné skóre (neznámé)", zorder=3)
    if pas:
        osa_grafu.fill_between(DAVKY, mu - 2 * sigma, mu + 2 * sigma,
                               color=s.SVETLE_MODRA, alpha=0.95, lw=0,
                               label="pás nejistoty", zorder=1)
    osa_grafu.plot(DAVKY, mu, color=s.TYRKYSOVA, lw=2.2, label="model", zorder=4)
    osa_grafu.plot(body, hodnoty, "o", color=s.MODRA, ms=7, mec="white", mew=1.3,
                   label="měření", zorder=6)
    osa_grafu.set_xlim(*s.MEZE[0])
    osa_grafu.set_ylim(*Y_MEZE)
    osa_grafu.set_xlabel("dávka $d$ [mg/m²]")
    osa_grafu.grid(alpha=0.25, lw=0.6)
    return mu, sigma


def _optimum(osa_grafu, popis=True):
    """Svislá čára se skutečným optimem řezu."""
    osa_grafu.axvline(s.DAVKA_OPT, color=s.MODRA, lw=1.0, ls=":", zorder=2)
    if popis:
        osa_grafu.annotate("skutečné optimum", (s.DAVKA_OPT, Y_MEZE[1] - 4),
                           xytext=(s.DAVKA_OPT + 2, Y_MEZE[1] - 4), fontsize=8.5,
                           color=s.MODRA, va="top", bbox=STITEK)


# --- (1) dva extrémy -------------------------------------------------------

def _hladova_posloupnost(kroku=3):
    """Tři kroky čistě hladové strategie: vždy do maxima střední hodnoty."""
    body, hodnoty, vybrane = list(BODY_1D), list(_zmer(BODY_1D)), []
    for _ in range(kroku):
        mu, _ = _model(body, hodnoty)
        novy = float(DAVKY[int(np.argmax(mu))])
        vybrane.append(novy)
        body.append(novy)
        hodnoty.append(float(_zmer([novy])[0]))
    return np.array(body), np.array(hodnoty), vybrane


def _zvedava_posloupnost(kroku=3):
    """Tři kroky čistě zvědavé strategie: vždy do maxima nejistoty."""
    body, hodnoty, vybrane = list(BODY_1D), list(_zmer(BODY_1D)), []
    for _ in range(kroku):
        _, sigma = _model(body, hodnoty)
        novy = float(DAVKY[int(np.argmax(sigma))])
        vybrane.append(novy)
        body.append(novy)
        hodnoty.append(float(_zmer([novy])[0]))
    return np.array(body), np.array(hodnoty), vybrane


def dva_extremy() -> None:
    """Hladová a zvědavá strategie: model po třech dalších vyhodnoceních."""
    fig, osy = plt.subplots(1, 2, figsize=(10.0, 4.0), sharey=True)

    zadani = [
        (_hladova_posloupnost(), "Hladově",
         "pořád tentýž kopec"),
        (_zvedava_posloupnost(), "Zvědavě",
         "zase jen mřížka"),
    ]
    for osa_grafu, ((_, _, vybrane), nadpis, poznamka) in zip(osy, zadani):
        _kresli_model(osa_grafu, BODY_1D, _zmer(BODY_1D))
        _optimum(osa_grafu, popis=osa_grafu is osy[0])
        for poradi, x in enumerate(vybrane, start=1):
            y = float(_zmer([x])[0])
            osa_grafu.plot([x, x], [Y_MEZE[0] + 6.5, y], color=s.ORANZOVA, lw=1.2,
                           ls=(0, (2, 2)), zorder=5)
            osa_grafu.plot(x, y, "o", color=s.ORANZOVA, ms=12, mec="white",
                           mew=1.4, zorder=7, clip_on=False)
            osa_grafu.text(x, y, str(poradi), color="white", fontsize=8.5,
                           ha="center", va="center", zorder=8, weight="bold")
        osa_grafu.set_title(nadpis, fontsize=13.5, color=s.MODRA, pad=8, weight="bold")
        osa_grafu.text(0.5, 0.025, poznamka, transform=osa_grafu.transAxes,
                       ha="center", va="bottom", fontsize=12, color=s.CERVENA,
                       bbox=STITEK)

    osy[0].set_ylabel("skóre $S$ [body]")
    osy[0].legend(loc="lower left", fontsize=10, framealpha=0.92,
                  borderpad=0.5, handlelength=1.6, bbox_to_anchor=(0.0, 0.13))
    fig.tight_layout()
    s.uloz(fig, "dva-extremy")


# --- (2) očekávané zlepšení ------------------------------------------------

def akvizice_ei_obrazek() -> None:
    """Model nahoře, očekávané zlepšení dole, vyznačené maximum."""
    hodnoty = _zmer(BODY_1D)
    nejlepsi = float(hodnoty.max())
    fig, (nahore, dole) = plt.subplots(
        2, 1, figsize=(8.6, 5.4), sharex=True,
        gridspec_kw={"height_ratios": [2.0, 1.0], "hspace": 0.12})

    mu, sigma = _kresli_model(nahore, BODY_1D, hodnoty)
    nahore.set_xlabel("")
    nahore.axhline(nejlepsi, color=s.MODRA, lw=1.0, ls="-.", zorder=2)
    nahore.text(66, nejlepsi + 2.2, "dosud nejlepší měření $f^+$",
                fontsize=9, color=s.MODRA, bbox=STITEK)
    nahore.set_ylabel("skóre $S$ [body]")
    _optimum(nahore)
    nahore.legend(loc="upper left", fontsize=8.5, framealpha=0.92,
                  borderpad=0.5, handlelength=1.6)

    ei = s.akvizice_ei(mu, sigma, nejlepsi, xi=0.0)
    kde = float(DAVKY[int(np.argmax(ei))])
    dole.fill_between(DAVKY, 0, ei, color=s.ORANZOVA, alpha=0.35, lw=0)
    dole.plot(DAVKY, ei, color=s.ORANZOVA, lw=2.2)
    dole.plot(kde, ei.max(), "v", color=s.ORANZOVA, ms=11, mec="white", mew=1.2,
              zorder=6)
    dole.set_xlim(*s.MEZE[0])
    dole.set_ylim(0, ei.max() * 1.42)
    dole.set_ylabel("EI [body]")
    dole.set_xlabel("dávka $d$ [mg/m²]")
    dole.grid(alpha=0.25, lw=0.6)
    dole.annotate(f"sem se zeptej:\n$d = {_cesky(kde)}$", (kde, ei.max()),
                  xytext=(kde + 3.5, ei.max() * 1.04), fontsize=9.5, color=s.CERVENA,
                  bbox=STITEK)
    sipka = {"arrowstyle": "->", "color": s.MODRA, "lw": 1.0,
             "connectionstyle": "arc3,rad=-0.25"}
    for x, kam, popis in (
            (40.0, (22.0, ei.max() * 0.72),
             "u známého vrcholu\nje jistota,\nale málo prostoru"),
            (99.0, (94.0, ei.max() * 0.72),
             "v neznámu je prostor,\nale malá šance")):
        dole.annotate(popis, (x, float(np.interp(x, DAVKY, ei))), xytext=kam,
                      fontsize=8.5, color=s.MODRA, va="center",
                      ha="right" if x > 90 else "left", bbox=STITEK,
                      arrowprops=sipka)

    for osa_grafu in (nahore, dole):
        osa_grafu.axvline(kde, color=s.ORANZOVA, lw=1.1, ls=(0, (2, 2)), zorder=3)
    fig.align_ylabels()
    s.uloz(fig, "akvizice-ei")


# --- (3) UCB a vliv kappa --------------------------------------------------

KAPY = np.round(np.arange(0.0, 5.01, 0.25), 2)
KANDIDATI_1D = {"A": 48.0, "B": 72.0}   # dávky dvou kandidátů ze slidu


def tabulka_kandidatu(mu, sigma, hodnoty):
    """mu, sigma, PI, EI a UCB (kappa = 2) obou kandidátů v řezu."""
    nejlepsi = float(np.max(hodnoty))
    tabulka = {}
    for jmeno, davka in KANDIDATI_1D.items():
        i = int(np.argmin(np.abs(DAVKY - davka)))
        m, sg = float(mu[i]), float(sigma[i])
        tabulka[jmeno] = {"davka": davka, "mu": m, "sigma": sg,
                          "PI": float(s.akvizice_pi(m, sg, nejlepsi, xi=0.0)),
                          "EI": float(s.akvizice_ei(m, sg, nejlepsi, xi=0.0)),
                          "UCB": m + 2.0 * sg}
    return tabulka


def _oznac_kandidaty(osa_grafu, mu, sigma):
    """Dva pojmenovaní kandidáti: tečka v mu a úsečka plus minus jedno sigma."""
    for jmeno, davka in KANDIDATI_1D.items():
        i = int(np.argmin(np.abs(DAVKY - davka)))
        osa_grafu.errorbar(davka, mu[i], yerr=sigma[i], fmt="s", color=s.CERVENA,
                           ms=7, mec="white", mew=1.0, ecolor=s.CERVENA,
                           elinewidth=1.6, capsize=4, zorder=7)
        osa_grafu.annotate(f"{jmeno}: $\\mu\\approx{mu[i]:.0f}$, "
                           f"$\\sigma\\approx{sigma[i]:.0f}$",
                           (davka, mu[i] - sigma[i]), xytext=(0, -6),
                           textcoords="offset points", ha="center", va="top",
                           fontsize=8.5, color=s.CERVENA, weight="bold",
                           bbox=STITEK, zorder=8)


def _snimek_ucb(mu, sigma, hodnoty, index):
    """Jeden snímek animace: model, křivka UCB a vybraná dávka podle kappa."""
    kapa = float(KAPY[index])
    ucb = mu + kapa * sigma
    kde = float(DAVKY[int(np.argmax(ucb))])

    fig, (nahore, uprostred, dole) = plt.subplots(
        3, 1, figsize=(8.6, 6.4), sharex=False,
        gridspec_kw={"height_ratios": [2.1, 0.95, 0.95], "hspace": 0.52})
    _kresli_model(nahore, BODY_1D, hodnoty)
    _optimum(nahore, popis=False)
    _oznac_kandidaty(nahore, mu, sigma)
    nahore.axvline(kde, color=s.ORANZOVA, lw=1.2, ls=(0, (2, 2)), zorder=3)
    nahore.plot(kde, float(np.interp(kde, DAVKY, mu)), "v", color=s.ORANZOVA,
                ms=11, mec="white", mew=1.2, zorder=7)
    nahore.set_ylabel("skóre $S$ [body]")
    nahore.set_xlabel("")
    nahore.set_title(rf"$\kappa = {_cesky(kapa)}$   $\rightarrow$   "
                     rf"ptám se na $d = {_cesky(kde)}$ mg/m²",
                     fontsize=12.5, color=s.MODRA, pad=8)
    nahore.legend(loc="upper left", fontsize=8.5, framealpha=0.92,
                  borderpad=0.45, handlelength=1.6, ncol=2)

    uprostred.fill_between(DAVKY, ucb.min(), ucb, color=s.ORANZOVA, alpha=0.32,
                           lw=0)
    uprostred.plot(DAVKY, ucb, color=s.ORANZOVA, lw=2.0)
    uprostred.plot(kde, float(ucb.max()), "v", color=s.ORANZOVA, ms=10,
                   mec="white", mew=1.2, zorder=6)
    uprostred.axvline(kde, color=s.ORANZOVA, lw=1.2, ls=(0, (2, 2)), zorder=3)
    uprostred.set_xlim(*s.MEZE[0])
    uprostred.set_ylim(ucb.min(), ucb.min() + (ucb.max() - ucb.min()) * 1.22 + 1)
    uprostred.set_ylabel(r"UCB [body]")
    uprostred.set_xlabel("dávka $d$ [mg/m²]")
    uprostred.grid(alpha=0.25, lw=0.6)

    vybrane = [float(DAVKY[int(np.argmax(mu + k * sigma))]) for k in KAPY]
    dole.plot(KAPY[:index + 1], vybrane[:index + 1], color=s.ORANZOVA, lw=2.2)
    dole.plot(kapa, kde, "o", color=s.ORANZOVA, ms=8, mec="white", mew=1.2)
    dole.axhline(s.DAVKA_OPT, color=s.MODRA, lw=1.0, ls=":")
    dole.text(2.5, 50.0, "skutečné optimum", fontsize=8.5, color=s.MODRA,
              ha="center", va="center", bbox=STITEK)
    dole.set_xlim(KAPY[0], KAPY[-1])
    dole.set_ylim(38.0, 72.0)
    dole.set_xlabel(r"$\kappa$")
    dole.set_ylabel("vybraná dávka\n$d$ [mg/m²]")
    dole.grid(alpha=0.25, lw=0.6)
    dole.text(0.06, 69.0, "hladová volba", fontsize=9, color=s.MODRA,
              va="center", bbox=STITEK)
    dole.text(4.94, 69.0, "zvědavá volba", fontsize=9, color=s.MODRA, ha="right",
              va="center", bbox=STITEK)
    fig.tight_layout()
    return fig


def ucb_kapa() -> None:
    """Animace: rostoucí kappa stěhuje vybraný bod od jistoty k neznámu."""
    hodnoty = _zmer(BODY_1D)
    mu, sigma = _model(BODY_1D, hodnoty)
    posledni = len(KAPY) - 1
    poradi = [posledni] + list(range(len(KAPY)))
    doby = [1400] + [170] * posledni + [2600]
    s.uloz_gif([_snimek_ucb(mu, sigma, hodnoty, i) for i in poradi], doby,
               "ucb-kapa")
    # Slide cituje A a B: PI i EI musí dát přednost A, UCB s kappa = 2 musí B.
    tabulka = tabulka_kandidatu(mu, sigma, hodnoty)
    a, b = tabulka["A"], tabulka["B"]
    assert a["mu"] > b["mu"] and a["sigma"] < b["sigma"]
    assert a["PI"] > b["PI"] and a["EI"] > b["EI"] and b["UCB"] > a["UCB"], tabulka
    for jmeno, radek in tabulka.items():
        print(f"  kandidat {jmeno} (d = {radek['davka']:.0f}): mu = {radek['mu']:.1f}, "
              f"sigma = {radek['sigma']:.1f}, PI = {radek['PI']:.2f}, "
              f"EI = {radek['EI']:.2f}, UCB(kapa=2) = {radek['UCB']:.1f}")
    vybrane = {float(k): float(DAVKY[int(np.argmax(mu + k * sigma))])
               for k in (0.0, 1.0, 2.0, 3.0, 5.0)}
    ei = s.akvizice_ei(mu, sigma, float(hodnoty.max()), xi=0.0)
    print(f"  UCB vybere podle kappa: {vybrane}")
    print(f"  EI vybere d = {float(DAVKY[int(np.argmax(ei))]):.1f}, max EI = {ei.max():.2f}")


# --- (4) vnitřní úloha: gradient z mnoha startů -----------------------------

def vnitrni_uloha() -> None:
    """Gradientní výstup po křivce UCB z osmi startů; nejlepší konec vyhrává."""
    hodnoty = _zmer(BODY_1D)
    mu, sigma = _model(BODY_1D, hodnoty)
    ucb = mu + s.KAPA_UCB * sigma
    sklon = np.gradient(ucb, DAVKY)
    starty = np.sort(np.random.default_rng(s.SEED).uniform(*s.MEZE[0], 8))

    fig, osa = plt.subplots(figsize=(9.6, 3.3))
    osa.fill_between(DAVKY, ucb.min() - 3, ucb, color=s.ORANZOVA, alpha=0.25, lw=0)
    osa.plot(DAVKY, ucb, color=s.ORANZOVA, lw=2.4, zorder=3)
    konce = []
    for x0 in starty:
        x, cesta = float(x0), [float(x0)]
        for _ in range(400):   # výstup s pevným krokem, ořezaný na meze
            x = float(np.clip(x + 1.5 * np.interp(x, DAVKY, sklon), *s.MEZE[0]))
            cesta.append(x)
        cesta = np.array(cesta)
        konce.append(x)
        usek = np.linspace(x0, x, 60)
        osa.plot(usek, np.interp(usek, DAVKY, ucb) + 1.2, color=s.MODRA, lw=1.6,
                 alpha=0.6, zorder=4)
        if abs(x - x0) > 2.5:
            osa.annotate("", (usek[-1], np.interp(usek[-1], DAVKY, ucb) + 1.2),
                         xytext=(usek[-8], np.interp(usek[-8], DAVKY, ucb) + 1.2),
                         arrowprops={"arrowstyle": "-|>", "color": s.MODRA, "lw": 1.4,
                                     "alpha": 0.8}, zorder=4)
        osa.plot(x0, np.interp(x0, DAVKY, ucb), "o", color="white", mec=s.MODRA,
                 mew=1.6, ms=8, zorder=5)
    konce = np.array(konce)
    for x in np.unique(np.round(konce, 1)):
        osa.plot(x, np.interp(x, DAVKY, ucb), "o", color=s.MODRA, ms=9, mec="white",
                 mew=1.2, zorder=6, clip_on=False)
    nej = float(konce[int(np.argmax(np.interp(konce, DAVKY, ucb)))])
    vrchol = float(np.interp(nej, DAVKY, ucb))
    osa.plot(nej, vrchol + 3.2, "v", color=s.CERVENA, ms=12, mec="white", zorder=7)
    osa.annotate("nejlepší ze všech konců = globální maximum",
                 (nej, vrchol + 4.5), xytext=(nej - 32, vrchol + 6.5), fontsize=10.5,
                 color=s.CERVENA, weight="bold", bbox=STITEK, va="bottom")
    okraj = float(np.interp(s.MEZE[0][1], DAVKY, ucb))
    osa.annotate("lokální maximum\nna okraji", (s.MEZE[0][1], okraj),
                 xytext=(86.0, okraj + 14), fontsize=10, color=s.MODRA, ha="center",
                 bbox=STITEK, arrowprops={"arrowstyle": "->", "color": s.MODRA, "lw": 1.0})
    osa.plot([], [], "o", color="white", mec=s.MODRA, mew=1.6, ms=8, label="start")
    osa.plot([], [], "o", color=s.MODRA, ms=8, label="konec gradientního výstupu")
    osa.legend(loc="lower left", fontsize=10, framealpha=0.95, ncol=2)
    osa.set_xlim(*s.MEZE[0])
    osa.set_ylim(ucb.min() - 3, vrchol + 16)
    osa.set_xlabel("dávka $d$ [mg/m²]", fontsize=11)
    osa.set_ylabel("UCB ($\\kappa = 2$)", fontsize=11)
    osa.grid(alpha=0.25, lw=0.6)
    fig.tight_layout()
    s.uloz(fig, "vnitrni-uloha")
    print(f"  vnitrni uloha: starty {np.round(starty, 1)}, konce {np.round(konce, 1)}, "
          f"nejlepsi {nej:.1f}")


def main() -> None:
    dva_extremy()
    akvizice_ei_obrazek()
    ucb_kapa()
    vnitrni_uloha()


if __name__ == "__main__":
    main()
