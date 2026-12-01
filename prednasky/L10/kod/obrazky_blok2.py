"""Obrázky druhého bloku desáté přednášky — surogátní model.

Vzniknou:

* `smycka-bo.svg`      — schéma smyčky bayesovské optimalizace;
* `model-body-nejistota.svg` — jeden panel k výkladu: tři měření, odhad modelu
  a pás nejistoty, který je u dat úzký a v neprozkoumané půlce se rozevře;
* `nestaci-krivka.svg` — jedna křivka proti svazku stejně rozumných křivek;
* `gp-vzorky.svg`      — deset křivek z apriorního a deset z aposteriorního
  rozdělení po šesti měřeních: co znamená „rozdělení nad funkcemi“ (z AUI);
* `co-z-modelu.svg`    — stejná místa měření, jiné naměřené hodnoty: jiné
  μ, ale **totéž** σ (nejistota závisí jen na tom, kde se měřilo);
* `gp-zuzovani.gif`    — jak se pás nejistoty zužuje s přibývajícími měřeními;
* `jadro-delka.gif`    — vliv délkové škály jádra na vzorky i na model.

Oba GIFy v letošní verzi slidů nahradily interaktivní widgety (klikání
měření a posuvník délkové škály, JS port gaussovského procesu přímo
v `index.qmd`); generují se dál jako statická záloha a pro komentář.
Funkce `kontrola_widgetu()` vypíše výchozí data widgetů a hodnoty modelu,
proti kterým se JS port ověřuje.

Vše se kreslí na **jednorozměrném řezu** hlavního příkladu: skóre režimu jako
funkce dávky `d` při pevném intervalu `T = 21` dní. Řez má vrchol v `d = 60`
mg/m² (skóre 42,13) a je tedy tentýž kopec, po kterém se leze ve zbytku
přednášky — jen viděný z boku.

Spouští se samostatně::

    cd prednasky/L10/kod && uv run python obrazky_blok2.py
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

import spolecne as s

plt.rcParams["figure.max_open_warning"] = 0   # snímky animací zavírá uloz_gif

# --- jednorozměrný řez krajinou ---------------------------------------------

INTERVAL_REZU = 21.0          # [dny] — řez vede přesně vrcholem krajiny
D_MIN, D_MAX = s.MEZE[0]
PRIOR_STREDNI = 15.0          # apriorní přesvědčení „skóre je někde kolem“
MERENI = (84.0, 36.0, 52.0, 68.0, 28.0, 60.0)   # pořadí, ve kterém přibývají
MERENI_KRIVKA = (24.0, 33.0, 42.0, 52.0)        # čtyři body, vpravo neprozkoumáno


def _cislo(hodnota, mist=2):
    """Číslo do matematiky s desetinnou čárkou podle zvyklostí přednášek."""
    return f"{hodnota:.{mist}f}".replace(".", "{,}")


def _mrizka(n=241):
    """Hustá mřížka dávek a skutečné (neznámé) skóre na ní."""
    d = np.linspace(D_MIN, D_MAX, n)
    return d, s.skore(d, INTERVAL_REZU)


def _na_krychli(d):
    """Přeškálování dávky na [0, 1] — stejné jako u dvourozměrné úlohy."""
    return (np.asarray(d, dtype=float).reshape(-1, 1) - D_MIN) / (D_MAX - D_MIN)


def _data(pocet, seed=4, davky=MERENI):
    """Prvních `pocet` měření: dávka a zašuměná odezva pacienta."""
    rng = np.random.default_rng(seed)
    davky = np.array(davky, dtype=float)
    hodnoty = s.skore(davky, INTERVAL_REZU) + rng.normal(0.0, s.SIGMA_SUM,
                                                         size=davky.size)
    return davky[:pocet], hodnoty[:pocet]


def _kovariance(davky, hodnoty, d_dotaz, delka=s.DELKA_JADRA,
                amplituda=s.AMPLITUDA, prumer=PRIOR_STREDNI):
    """Aposteriorní střední hodnota a **celá** kovariance (na vzorky křivek)."""
    xs = _na_krychli(d_dotaz)
    if len(davky) == 0:
        stred = np.full(len(xs), prumer)
        return stred, s.jadro_rbf(xs, xs, delka, amplituda)

    xd = _na_krychli(davky)
    kk = s.jadro_rbf(xd, xd, delka, amplituda)
    kk = kk + (s.SIGMA_SUM**2 + 1e-8) * np.eye(len(xd))
    ks = s.jadro_rbf(xd, xs, delka, amplituda)
    reseni = np.linalg.solve(kk, np.column_stack([np.asarray(hodnoty) - prumer, ks]))
    stred = prumer + ks.T @ reseni[:, 0]
    kov = s.jadro_rbf(xs, xs, delka, amplituda) - ks.T @ reseni[:, 1:]
    return stred, kov


def _model(davky, hodnoty, d_dotaz, delka=s.DELKA_JADRA, amplituda=s.AMPLITUDA):
    """Dvojice (mu, sigma) — přesně to, co z modelu potřebuje zbytek přednášky."""
    stred, kov = _kovariance(davky, hodnoty, d_dotaz, delka, amplituda)
    return stred, np.sqrt(np.clip(np.diag(kov), 1e-12, None))


def _vzorky(davky, hodnoty, d_dotaz, pocet, seed, delka=s.DELKA_JADRA,
            amplituda=s.AMPLITUDA):
    """Náhodné křivky z rozdělení nad funkcemi (apriorního i aposteriorního)."""
    stred, kov = _kovariance(davky, hodnoty, d_dotaz, delka, amplituda)
    kov = kov + 1e-6 * np.eye(len(stred))
    rng = np.random.default_rng(seed)
    return rng.multivariate_normal(stred, kov, size=pocet, method="eigh")


# --- 1b · co z modelu koukám ------------------------------------------------

MERENI_KOSTKA = (28.0, 40.0, 52.0)   # jen levá půlka; vpravo model tápe


def model_v_kostce() -> None:
    """Jeden panel na vysvětlování: měření, střední hodnota a pás nejistoty."""
    d, pravda = _mrizka()
    davky, hodnoty = _data(len(MERENI_KOSTKA), davky=MERENI_KOSTKA)
    mu, sigma = _model(davky, hodnoty, d)

    fig, osa = plt.subplots(figsize=(7.4, 3.65))
    osa.fill_between(d, mu - 2 * sigma, mu + 2 * sigma, color=s.SVETLE_MODRA,
                     alpha=0.85, zorder=1,
                     label="nejistota modelu $\\pm 2\\sigma$")
    osa.plot(d, pravda, "--", color="#5c6b76", linewidth=1.8, zorder=3,
             label="skutečné skóre (to algoritmus nevidí)")
    osa.plot(d, mu, color=s.TYRKYSOVA, linewidth=2.8, zorder=4,
             label="odhad modelu $\\mu(d)$")
    osa.scatter(davky, hodnoty, s=95, color=s.MODRA, edgecolor="white",
                linewidth=1.5, zorder=5, label="drahá vyhodnocení")

    i_dira = int(np.argmin(np.abs(d - 92.0)))
    osa.annotate("tady jsem neměřil —\npás se rozevře",
                 xy=(92.0, mu[i_dira] + 2 * sigma[i_dira]),
                 xytext=(99.0, 146.0), ha="right", va="top", fontsize=11.5,
                 color=s.ORANZOVA, weight="bold", linespacing=1.3,
                 bbox={"facecolor": "white", "edgecolor": "none", "pad": 2.0},
                 arrowprops={"arrowstyle": "-|>", "color": s.ORANZOVA,
                             "lw": 1.9})
    i_mereni = int(np.argmin(np.abs(d - 40.0)))
    osa.annotate("u měření\nsi je model jistý",
                 xy=(40.0, mu[i_mereni] - 2 * sigma[i_mereni]),
                 xytext=(33.0, -44.0), ha="center", fontsize=11.5,
                 color=s.MODRA, weight="bold", linespacing=1.3,
                 bbox={"facecolor": "white", "edgecolor": "none", "pad": 2.0},
                 arrowprops={"arrowstyle": "-|>", "color": s.MODRA, "lw": 1.9})

    osa.set(xlabel="dávka $d$ [mg/m$^2$]", ylabel="skóre režimu",
            xlim=(D_MIN, D_MAX), ylim=(-70, 152))
    osa.set_title("model po třech vyhodnoceních (řez při $T$ = 21 dní)",
                  fontsize=13, color=s.MODRA)
    osa.legend(loc="upper left", fontsize=10.0, framealpha=0.94, ncol=1,
               columnspacing=0.9, handlelength=1.5)
    osa.tick_params(labelsize=10)
    osa.grid(alpha=0.2)
    fig.tight_layout()
    s.uloz(fig, "model-body-nejistota")


# --- 1 · smyčka bayesovské optimalizace --------------------------------------

def smycka_bo() -> None:
    """Diagram: model → kam se zeptat → drahé vyhodnocení → doplň data."""
    fig, osa = plt.subplots(figsize=(12.8, 3.75))
    osa.set(xlim=(0, 16.4), ylim=(0.72, 4.92))
    osa.axis("off")

    def kraslice(stred, sirka, vyska, nadpis, popis, vypln, obrys, silny=False):
        x, y = stred
        osa.add_patch(FancyBboxPatch(
            (x - sirka / 2, y - vyska / 2), sirka, vyska,
            boxstyle="round,pad=0.03,rounding_size=0.18",
            facecolor=vypln, edgecolor=obrys, linewidth=2.8 if silny else 1.8,
            zorder=3,
        ))
        osa.text(x, y + 0.24, nadpis, ha="center", va="center",
                 fontsize=16 if silny else 15, weight="bold", color=obrys,
                 zorder=5)
        osa.text(x, y - 0.30, popis, ha="center", va="center", fontsize=14,
                 color="#3d4a55", linespacing=1.3, zorder=5)

    def sipka(z, do, barva="#5c6b76", sila=2.2):
        osa.add_patch(FancyArrowPatch(
            z, do, arrowstyle="-|>", mutation_scale=18, linewidth=sila,
            color=barva, zorder=4, shrinkA=0, shrinkB=0))

    y_horni, y_zpet = 3.55, 1.55
    x1, x2, x3, x4 = 2.05, 6.15, 10.25, 14.35

    def cim_to_je(x, popisek, barva):
        """Nad každý box: co za tím v praxi konkrétně stojí."""
        osa.text(x, y_horni + 0.98, popisek, ha="center", va="center",
                 fontsize=13, style="italic", color=barva, zorder=6)

    cim_to_je(x1, "gaussovský proces", s.TYRKYSOVA)
    cim_to_je(x2, "akviziční funkce", "#9a6200")
    cim_to_je(x3, "simulátor, pacient", s.MODRA)
    cim_to_je(x4, "tabulka měření", "#5c6b76")

    kraslice((x1, y_horni), 3.5, 1.36, "surogátní model",
             "odhad $\\bf{i}$ nejistota", "#d5eff0", s.TYRKYSOVA,
             silny=True)
    kraslice((x2, y_horni), 3.5, 1.36, "kam se zeptat",
             "podle obojího", "#fdefd4", "#9a6200",
             silny=True)
    kraslice((x3, y_horni), 3.5, 1.36, "drahé vyhodnocení",
             "tady se platí", s.SVETLE_MODRA,
             s.MODRA)
    kraslice((x4, y_horni), 3.5, 1.36, "doplň data",
             "bod a jeho skóre", s.SEDIVA, "#5c6b76")

    sipka((x1 + 1.75, y_horni), (x2 - 1.75, y_horni))
    sipka((x2 + 1.75, y_horni), (x3 - 1.75, y_horni))
    sipka((x3 + 1.75, y_horni), (x4 - 1.75, y_horni))

    # zpětná hrana: doplněná data zpřesní model
    y_bok = y_horni - 0.68
    osa.plot([x4, x4], [y_bok, y_zpet], color=s.TYRKYSOVA, linewidth=2.6,
             zorder=4, solid_capstyle="round")
    osa.plot([x4, x1], [y_zpet, y_zpet], color=s.TYRKYSOVA, linewidth=2.6,
             zorder=4, solid_capstyle="round")
    sipka((x1, y_zpet), (x1, y_bok - 0.02), barva=s.TYRKYSOVA, sila=2.6)
    osa.text((x1 + x4) / 2, y_zpet, "zpřesni model a ptej se znovu",
             ha="center", va="center", fontsize=15, weight="bold",
             color=s.TYRKYSOVA, zorder=6,
             bbox={"facecolor": "white", "edgecolor": "none", "pad": 3.0})

    fig.tight_layout()
    s.uloz(fig, "smycka-bo")


# --- 2 · nestačí proložit křivku ---------------------------------------------

def nestaci_krivka() -> None:
    """Vlevo jedna křivka a její falešné maximum, vpravo svazek rovnocenných."""
    d, pravda = _mrizka()
    davky, hodnoty = _data(len(MERENI_KRIVKA), davky=MERENI_KRIVKA)

    fig, osy = plt.subplots(1, 2, figsize=(12.6, 4.7), sharey=True)
    stred, _ = _model(davky, hodnoty, d)
    vzorky = _vzorky(davky, hodnoty, d, pocet=5, seed=12)
    leva, prava = osy

    for osa in osy:
        osa.axvspan(davky.max(), D_MAX, color=s.SEDIVA, zorder=0)
        osa.scatter(davky, hodnoty, s=115, color=s.MODRA, zorder=9,
                    edgecolor="white", linewidth=1.4, label="čtyři drahá měření")
        osa.set(xlim=(D_MIN, D_MAX), ylim=(-42, 74), xlabel="dávka $d$ [mg/m²]")
        osa.grid(alpha=0.2)
        osa.tick_params(labelsize=10)
        osa.text(76.0, 70.0, "sem jsme se nikdy nezeptali", ha="center",
                 va="top", fontsize=11, color="#5c6b76", zorder=9)

    leva.plot(d, pravda, color=s.MODRA, linewidth=1.6, linestyle="--", zorder=4,
              label="skutečné skóre (neznáme)")
    leva.plot(d, stred, color=s.TYRKYSOVA, linewidth=2.8, zorder=6,
              label="jediná proložená křivka")
    vrchol = int(np.argmax(stred))
    leva.scatter([d[vrchol]], [stred[vrchol]], s=210, marker="*",
                 color=s.CERVENA, zorder=10)
    leva.annotate("maximum modelu:\nsem a nikam jinam",
                  xy=(d[vrchol], stred[vrchol] + 1.5),
                  xytext=(30.0, 62.0), fontsize=11.5, ha="center",
                  color=s.CERVENA, weight="bold",
                  arrowprops=dict(arrowstyle="-|>", color=s.CERVENA, lw=1.8))
    leva.annotate("skutečný vrchol\n$d = 60$, $S = 42{,}13$",
                  xy=(s.DAVKA_OPT, s.SKORE_OPT - 1.5), xytext=(72.0, 16.0),
                  fontsize=11.5, ha="center", color=s.MODRA,
                  arrowprops=dict(arrowstyle="-|>", color=s.MODRA, lw=1.6))
    leva.set(ylabel="skóre $S$ [body]")
    leva.set_title("Jedna křivka: jedna odpověď a žádná pochybnost",
                   fontsize=12.5, color=s.MODRA)
    leva.legend(loc="lower left", fontsize=10, framealpha=0.93)

    for i, krivka in enumerate(vzorky):
        prava.plot(d, krivka, color=s.TYRKYSOVA, linewidth=1.9, alpha=0.85,
                   zorder=5,
                   label="stejně dobrá vysvětlení dat" if i == 0 else None)
    prava.set_title("Týmiž body prochází nekonečně mnoho křivek",
                    fontsize=12.5, color=s.MODRA)
    prava.legend(loc="lower left", fontsize=10, framealpha=0.93)

    fig.tight_layout()
    s.uloz(fig, "nestaci-krivka")


# --- 3 · zužování pásu nejistoty ---------------------------------------------

def _snimek_zuzovani(d, pravda, pocet):
    """Jeden snímek: model po `pocet` měřeních, pás nejistoty a tři vzorky."""
    davky, hodnoty = _data(pocet)
    stred, sigma = _model(davky, hodnoty, d)
    vzorky = _vzorky(davky, hodnoty, d, pocet=3, seed=100 + pocet)

    fig, osa = plt.subplots(figsize=(10.4, 5.0))
    osa.fill_between(d, stred - 2 * sigma, stred + 2 * sigma,
                     color=s.SVETLE_MODRA, zorder=2,
                     label="pás nejistoty $\\mu \\pm 2\\sigma$")
    for i, krivka in enumerate(vzorky):
        osa.plot(d, krivka, color=s.TYRKYSOVA, linewidth=1.2, alpha=0.55,
                 zorder=3, label="vzorky z rozdělení" if i == 0 else None)
    osa.plot(d, stred, color=s.TYRKYSOVA, linewidth=2.8, zorder=5,
             label="střední hodnota $\\mu(d)$")
    osa.plot(d, pravda, color=s.MODRA, linewidth=1.8, linestyle="--", zorder=4,
             label="skutečné skóre (neznáme)")
    if pocet:
        osa.scatter(davky, hodnoty, s=110, color=s.MODRA, zorder=8,
                    edgecolor="white", linewidth=1.4, label="drahá měření")

    if pocet == 0:
        nadpis = "apriorní rozdělení — zatím ani jedno měření"
    elif pocet == 1:
        nadpis = "po prvním měření"
    else:
        nadpis = f"po {pocet} měřeních"
    if pocet == len(MERENI):
        nadpis += " — pás je úzký tam, kde se ptáme"
    osa.set(xlim=(D_MIN, D_MAX), ylim=(-78, 108),
            xlabel="dávka $d$ [mg/m²]   (interval $T = 21$ dní)",
            ylabel="skóre $S$ [body]")
    osa.set_title(nadpis, fontsize=13.5, color=s.MODRA)
    osa.grid(alpha=0.2)
    osa.tick_params(labelsize=10)
    osa.legend(loc="lower left", fontsize=9.5, framealpha=0.93, ncol=2)
    fig.tight_layout()
    return fig


def gp_zuzovani() -> None:
    """Animace: z apriorního rozdělení se šesti měřeními stane úzký svazek."""
    d, pravda = _mrizka()
    pocty = list(range(len(MERENI) + 1))
    poradi = [pocty[-1]] + pocty
    snimky = [_snimek_zuzovani(d, pravda, k) for k in poradi]
    doby = [2600] + [1500] + [1200] * (len(pocty) - 2) + [3400]
    s.uloz_gif(snimky, doby, "gp-zuzovani", dpi=104)


def gp_vzorky() -> None:
    """Statický protějšek animace: deset křivek před daty a deset po nich."""
    d, pravda = _mrizka()
    pocet_krivek = 10
    fig, osy = plt.subplots(1, 2, figsize=(12.4, 4.7), sharey=True)
    panely = ((0, "bez dat: deset křivek, které model připouští"),
              (len(MERENI), f"po {len(MERENI)} měřeních: deset křivek, "
                            "které jim pořád vyhovují"))
    rozptyl = {}
    for osa, (pocet, nadpis) in zip(osy, panely):
        davky, hodnoty = _data(pocet)
        stred, sigma = _model(davky, hodnoty, d)
        vzorky = _vzorky(davky, hodnoty, d, pocet=pocet_krivek, seed=200 + pocet)
        rozptyl[pocet] = (vzorky, sigma, davky)
        osa.fill_between(d, stred - 2 * sigma, stred + 2 * sigma,
                         color=s.SVETLE_MODRA, zorder=2,
                         label="pás nejistoty $\\mu \\pm 2\\sigma$")
        for i, krivka in enumerate(vzorky):
            osa.plot(d, krivka, color=s.TYRKYSOVA, linewidth=1.3, alpha=0.6,
                     zorder=3,
                     label=f"{pocet_krivek} vzorků z rozdělení" if i == 0 else None)
        osa.plot(d, stred, color=s.TYRKYSOVA, linewidth=2.8, zorder=5,
                 label="střední hodnota $\\mu(d)$")
        osa.plot(d, pravda, color=s.MODRA, linewidth=1.8, linestyle="--",
                 zorder=4, label="skutečné skóre (neznáme)")
        if pocet:
            osa.scatter(davky, hodnoty, s=110, color=s.MODRA, zorder=8,
                        edgecolor="white", linewidth=1.4, label="drahá měření")
        osa.set(xlim=(D_MIN, D_MAX), ylim=(-78, 108),
                xlabel="dávka $d$ [mg/m²]   (interval $T = 21$ dní)")
        osa.set_title(nadpis, fontsize=12.5, color=s.MODRA)
        osa.grid(alpha=0.2)
        osa.tick_params(labelsize=10)
        osa.legend(loc="lower left", fontsize=9, framealpha=0.93, ncol=2)
    osy[0].set_ylabel("skóre $S$ [body]")

    # Pojistky: data křivky opravdu přišpendlí — v naměřených dávkách se deset
    # aposteriorních křivek rozchází mnohem méně než deset apriorních a pás
    # je v průměru výrazně užší.
    apr_vzorky, apr_sigma, _ = rozptyl[0]
    apo_vzorky, apo_sigma, davky = rozptyl[len(MERENI)]
    idx = [int(np.argmin(np.abs(d - x))) for x in davky]
    assert (apo_vzorky[:, idx].std(axis=0).max()
            < 0.3 * apr_vzorky[:, idx].std(axis=0).min())
    assert apo_sigma.mean() < 0.5 * apr_sigma.mean()
    fig.tight_layout()
    s.uloz(fig, "gp-vzorky")


# --- 3b · co z modelu vypadne: y je jen v mu ----------------------------------

MERENI_CO = (30.0, 44.0, 58.0)      # tatáž tři místa pro obě sady výsledků
JINE_HODNOTY = (38.0, 8.0, 30.0)    # vymyšlený „jiný pacient“: jiná čísla


def co_z_modelu() -> None:
    """Nahoře dvě různé sady výsledků na týchž místech, dole jejich sigma.

    Obrázek nese větu ze slidu: data $\\mathbf y$ jsou jen ve vzorci pro
    $\\mu$, takže $\\sigma$ je pro obě sady **totožné** (ověřeno `assert`em).
    """
    d, pravda = _mrizka()
    davky, nase = _data(len(MERENI_CO), davky=MERENI_CO)
    jine = np.array(JINE_HODNOTY)
    mu_a, sig_a = _model(davky, nase, d)
    mu_b, sig_b = _model(davky, jine, d)
    assert np.allclose(sig_a, sig_b)

    fig, (nahore, dole) = plt.subplots(
        2, 1, figsize=(7.4, 5.3), sharex=True,
        gridspec_kw={"height_ratios": [2.2, 1.0], "hspace": 0.12})
    for mu, sig, y, barva, popis in (
            (mu_a, sig_a, nase, s.TYRKYSOVA, "naměřeno"),
            (mu_b, sig_b, jine, s.ORANZOVA, "kdyby vyšlo jinak")):
        nahore.fill_between(d, mu - 2 * sig, mu + 2 * sig, color=barva,
                            alpha=0.13, zorder=1)
        nahore.plot(d, mu, color=barva, linewidth=2.6, zorder=4,
                    label=f"$\\mu(d)$: {popis}")
        nahore.scatter(davky, y, s=90, color=barva, edgecolor="white",
                       linewidth=1.4, zorder=6)
    nahore.set(xlim=(D_MIN, D_MAX), ylim=(-80, 115), ylabel="skóre $S$ [body]")
    nahore.set_title("stejná místa měření, jiné výsledky → jiné $\\mu$",
                     fontsize=12.5, color=s.MODRA)
    nahore.legend(loc="lower left", fontsize=10, framealpha=0.94)
    nahore.grid(alpha=0.2)
    nahore.tick_params(labelsize=10)

    dole.plot(d, sig_a, color=s.MODRA, linewidth=2.6, zorder=4)
    dole.plot(d, sig_b, color=s.ORANZOVA, linewidth=1.6, linestyle=(0, (5, 4)),
              zorder=5)
    for x in davky:
        dole.axvline(x, color="#9fb3bd", linewidth=1.0, linestyle=":", zorder=1)
    dole.text(37.0, 44.0, "obě $\\sigma$ splývají: závisí jen na tom, kde",
              ha="left", va="top", fontsize=10.5, color=s.MODRA,
              linespacing=1.3,
              bbox={"facecolor": "white", "edgecolor": "none", "pad": 2.0})
    dole.set(xlim=(D_MIN, D_MAX), ylim=(0, 48), ylabel="$\\sigma(d)$",
             xlabel="dávka $d$ [mg/m²]   (interval $T = 21$ dní)")
    dole.grid(alpha=0.2)
    dole.tick_params(labelsize=10)
    fig.subplots_adjust(left=0.11, right=0.98, top=0.93, bottom=0.11)
    s.uloz(fig, "co-z-modelu")


# --- kontrola JS portu widgetů --------------------------------------------------

def kontrola_widgetu() -> dict:
    """Výchozí data widgetů a referenční mu, sigma pro kontrolu JS portu.

    Widgety ve slidech počítají gaussovský proces v prohlížeči. Aby dávaly
    stejná čísla jako Python, porovnávají se s `spolecne.gp_posterior`
    (prior mean 15, jako ve všech obrázcích bloku) v pár dávkách.
    """
    davky, hodnoty = _data(len(MERENI))
    dotaz = np.array([20.0, 33.0, 47.5, 60.0, 76.0, 92.0, 100.0])
    vysledek = {"davky": davky.tolist(), "hodnoty": hodnoty.tolist(),
                "dotaz": dotaz.tolist(), "modely": {}}
    for pocet, delka in ((3, s.DELKA_JADRA), (6, s.DELKA_JADRA), (6, 0.1),
                         (6, 2.0)):
        mu, sig = s.gp_posterior(_na_krychli(davky[:pocet]), hodnoty[:pocet],
                                 _na_krychli(dotaz), delka=delka,
                                 prumer=PRIOR_STREDNI)
        mu2, sig2 = _model(davky[:pocet], hodnoty[:pocet], dotaz, delka=delka)
        assert np.allclose(mu, mu2) and np.allclose(sig, sig2, atol=1e-6)
        vysledek["modely"][f"{pocet}@{delka}"] = (mu.tolist(), sig.tolist())
    return vysledek


# --- 4 · délková škála jádra --------------------------------------------------

DELKY = (0.10, 0.20, s.DELKA_JADRA, 0.80, 2.00)

POZNAMKA = {
    0.10: "dohlédne jen pár mg/m² — mezi body si přestane věřit",
    0.20: "pořád opatrný: pás se mezi měřeními nadouvá",
    s.DELKA_JADRA: "odhadnuto z dat: pás sedne na kopec a drží se ho",
    0.80: "hladší, než funkce doopravdy je — vrchol se zaobluje",
    2.00: "připouští jen skoro přímky: vrchol vyhladí, a ještě si věří",
}


def _snimek_delky(d, pravda, delka):
    """Nahoře vzorky z apriorního rozdělení, dole model nad týmiž daty."""
    davky, hodnoty = _data(len(MERENI))
    fig, osy = plt.subplots(2, 1, figsize=(7.6, 5.6), sharex=True, sharey=True)

    apriorni = _vzorky([], [], d, pocet=4, seed=7, delka=delka)
    for krivka in apriorni:
        osy[0].plot(d, krivka, color=s.TYRKYSOVA, linewidth=1.9, alpha=0.85)
    osy[0].set_title("apriorní vzorky: jak klikaté funkce připouštím",
                     fontsize=12.5, color=s.MODRA)

    stred, sigma = _model(davky, hodnoty, d, delka=delka)
    osy[1].fill_between(d, stred - 2 * sigma, stred + 2 * sigma,
                        color=s.SVETLE_MODRA, zorder=2,
                        label="pás nejistoty $\\mu \\pm 2\\sigma$")
    osy[1].plot(d, stred, color=s.TYRKYSOVA, linewidth=2.8, zorder=5,
                label="střední hodnota $\\mu(d)$")
    osy[1].plot(d, pravda, color=s.MODRA, linewidth=1.8, linestyle="--",
                zorder=4, label="skutečné skóre")
    osy[1].scatter(davky, hodnoty, s=100, color=s.MODRA, zorder=8,
                   edgecolor="white", linewidth=1.4, label="měření")
    osy[1].set_title("týž model nad šesti měřeními", fontsize=12.5,
                     color=s.MODRA)
    osy[1].legend(loc="lower left", fontsize=9.5, framealpha=0.93, ncol=2)
    osy[1].set(xlabel="dávka $d$ [mg/m²]")

    for osa in osy:
        osa.set(xlim=(D_MIN, D_MAX), ylim=(-88, 118),
                ylabel="skóre $S$ [body]")
        osa.grid(alpha=0.2)
        osa.tick_params(labelsize=10)

    fig.suptitle(f"délková škála $\\ell = {_cislo(delka)}$", y=0.998,
                 fontsize=15.5, color=s.MODRA, weight="bold")
    fig.text(0.5, 0.932, POZNAMKA[delka], ha="center", va="center",
             fontsize=11.5, color="#3d4a55")
    fig.tight_layout(rect=(0, 0, 1, 0.898))
    return fig


def jadro_delka() -> None:
    """Animace: krátká škála vidí kousek, dlouhá vyhladí i to, co tam je."""
    d, pravda = _mrizka()
    poradi = [s.DELKA_JADRA] + list(DELKY) + [s.DELKA_JADRA]
    snimky = [_snimek_delky(d, pravda, delka) for delka in poradi]
    doby = [2600] + [1600] * len(DELKY) + [3400]
    s.uloz_gif(snimky, doby, "jadro-delka", dpi=100)


def main() -> None:
    smycka_bo()
    model_v_kostce()
    nestaci_krivka()
    gp_vzorky()
    co_z_modelu()
    gp_zuzovani()
    jadro_delka()
    print("výchozí měření widgetů (T = 21, seed 4):")
    for davka, hodnota in zip(*_data(len(MERENI))):
        print(f"  d = {davka:5.1f}   y = {hodnota:.6f}")
    print("hotovo:", s.OUT)


if __name__ == "__main__":
    main()
