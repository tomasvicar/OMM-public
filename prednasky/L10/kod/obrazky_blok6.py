"""Obrázky bloku „6 · Praxe“ a závěru desáté přednášky.

Vzniknou:

* `optuna-historie.svg`     — **opravdový běh** z `optuna_hyperparametry.py`:
  přesnost třiceti pokusů se schodovou křivkou nejlepšího dosud a pod tím
  důležitost hyperparametrů (fANOVA);
* `logaritmicka-skala.svg`  — proč se rychlost učení vzorkuje logaritmicky:
  300 bodů rovnoměrně v η a rovnoměrně v log η;
* `mapa-predmetu.svg`       — mapa metod celého semestru: co o funkci vím
  (svisle) proti tomu, kolik vyhodnocení metoda spotřebuje (vodorovně).

Studie Optuny trvá minutu a půl až několik minut (devadesát tréninků malé
sítě), proto se její výsledek ukládá vedle skriptu do `optuna-studie.json`.
Studie je deterministická (pevný seed sampleru i tréninku), takže JSON je jen
zrychlení, ne zdroj pravdy: když se soubor smaže, spočítá se znovu a musí
vyjít stejně. **Po změně `optuna_hyperparametry.py` JSON smaž.**

Polohy metod na vodorovné ose mapy jsou **řádové, orientační** — desítky,
tisíce, statisíce — ne změřené hodnoty. Změřené jsou jen tři rozpočty black
boxu z projektu (300, 4 000 a 20 000 vyhodnocení).

Spouští se samostatně::

    cd prednasky/L10/kod && uv run python obrazky_blok6.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

import spolecne as s

STITEK = {"facecolor": "white", "edgecolor": "none", "alpha": 0.9, "pad": 2.0}
SEDA_TMAVA = "#4b5a64"
SEDA_CARA = "#b9c7cf"

# Barvy tří světů — stejné jako v `obrazky_blok0.py` a ve widgetech.
BARVA_VZOREC = s.MODRA
BARVA_RYCHLA = s.TYRKYSOVA
BARVA_POMALA = "#9a6200"


def cislo(hodnota: float, mist: int = 2) -> str:
    """Číslo s desetinnou čárkou, jak se v češtině patří."""
    return f"{hodnota:.{mist}f}".replace(".", ",")


# =============================================================================
# 1 · Historie opravdové studie Optuny
# =============================================================================

STUDIE_JSON = Path(__file__).resolve().parent / "optuna-studie.json"

CESKY_NAZEV = {
    "eta": "rychlost učení",
    "reg": "regularizace",
    "sirka": "šířka vrstvy",
    "vrstev": "počet vrstev",
    "davka": "velikost dávky",
    "optim": "optimizer",
}


def studie_do_json() -> dict:
    """Pustí ladění a uloží jeho výsledek do JSON vedle skriptu."""
    import optuna
    import optuna_hyperparametry as oh

    # Totéž, co dělá `optuna_hyperparametry.py` po spuštění: TPE s pevným seedem.
    studie = optuna.create_study(direction="maximize",
                                 sampler=optuna.samplers.TPESampler(seed=oh.SEED))
    studie.optimize(oh.ucel, n_trials=oh.POCET_POKUSU)
    dulezitost = optuna.importance.get_param_importances(
        studie, evaluator=optuna.importance.FanovaImportanceEvaluator(seed=oh.SEED))
    data = {
        # sampler, který Optuna zvolí, když jí žádný neřekneme
        "vychozi_sampler": type(optuna.create_study().sampler).__name__,
        "presnosti": [float(p.value) for p in studie.trials],
        "pokusy": [{k: (float(v) if isinstance(v, float) else v)
                    for k, v in p.params.items()} for p in studie.trials],
        "nejlepsi_pokus": int(studie.best_trial.number) + 1,   # slidy číslují od 1
        "nejlepsi_hodnota": float(studie.best_value),
        "nejlepsi_parametry": {k: (float(v) if isinstance(v, float) else v)
                               for k, v in studie.best_params.items()},
        "dulezitost": {k: float(v) for k, v in dulezitost.items()},
    }
    STUDIE_JSON.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n",
                           encoding="utf-8")
    return data


def nacti_studii() -> dict:
    if STUDIE_JSON.exists():
        return json.loads(STUDIE_JSON.read_text(encoding="utf-8"))
    print("  (optuna-studie.json chybí, pouštím ladění — pár minut)")
    return studie_do_json()


def optuna_historie() -> dict:
    """Historie ladění a důležitost parametrů — z opravdového běhu Optuny."""
    data = nacti_studii()
    hodnoty = np.array(data["presnosti"])
    poradi = np.arange(1, len(hodnoty) + 1)
    bezici_max = np.maximum.accumulate(hodnoty)
    i_nej = data["nejlepsi_pokus"]
    nej = data["nejlepsi_hodnota"]
    assert data["vychozi_sampler"] == "TPESampler", data["vychozi_sampler"]
    assert int(np.argmax(hodnoty)) + 1 == i_nej
    # po nejlepším pokusu už se schodová křivka nesmí pohnout
    assert np.all(bezici_max[i_nej - 1:] == nej)

    # Obrázek stojí na slidu vedle výpisu kódu, takže je na výšku.
    fig, (horni, dolni) = plt.subplots(
        2, 1, figsize=(6.4, 5.7),
        gridspec_kw={"height_ratios": [1.3, 1.0], "hspace": 0.50})

    horni.scatter(poradi, hodnoty, s=40, color=s.TYRKYSOVA, zorder=4,
                  edgecolor="white", linewidth=0.7,
                  label="jeden pokus = 3 tréninky")
    horni.step(poradi, bezici_max, where="post", color=s.MODRA,
               linewidth=2.3, zorder=3, label="nejlepší dosud")
    horni.scatter([i_nej], [nej], s=190, marker="*", color=s.CERVENA,
                  edgecolor="white", linewidth=0.8, zorder=6)
    dno = float(hodnoty.min())
    horni.annotate(f"pokus {i_nej}:  {cislo(nej, 3)}",
                   xy=(i_nej, nej),
                   xytext=(i_nej + 3.2, nej - 0.58 * (nej - dno)),
                   fontsize=12.5, color=s.CERVENA, weight="bold",
                   bbox=STITEK,
                   arrowprops={"arrowstyle": "->", "color": s.CERVENA,
                               "linewidth": 1.2})
    horni.set_xlabel("pořadí pokusu", fontsize=12.5, color=s.MODRA)
    horni.set_ylabel("přesnost křížové validace", fontsize=12.5,
                     color=s.MODRA)
    horni.set_title("historie optimalizace", fontsize=14.5, color=s.MODRA,
                    loc="left")
    horni.set_xlim(0, len(hodnoty) + 1)
    horni.yaxis.set_major_formatter(lambda v, _: cislo(v))
    horni.grid(alpha=0.2, zorder=0)
    horni.legend(fontsize=11, loc="lower right", framealpha=0.92)

    vahy = sorted(data["dulezitost"].items(), key=lambda par: par[1])
    jmena = [CESKY_NAZEV[k] for k, _ in vahy]
    cisla = [v for _, v in vahy]
    barvy = [s.CERVENA if v == max(cisla) else s.ORANZOVA for v in cisla]
    dolni.barh(jmena, cisla, color=barvy, height=0.62, zorder=3)
    for i, v in enumerate(cisla):
        dolni.text(v + 0.012, i, cislo(v), va="center", fontsize=11.5,
                   color=SEDA_TMAVA)
    dolni.set_xlim(0, max(cisla) * 1.22)
    dolni.set_xlabel("podíl na rozptylu výsledku (fANOVA)", fontsize=12.5,
                     color=s.MODRA)
    dolni.set_title("důležitost hyperparametrů", fontsize=14.5,
                    color=s.MODRA, loc="left")
    dolni.xaxis.set_major_formatter(lambda v, _: cislo(v, 1))
    dolni.grid(alpha=0.2, axis="x", zorder=0)
    dolni.tick_params(labelsize=11.5)
    horni.tick_params(labelsize=11)

    for osa in (horni, dolni):
        for strana in ("top", "right"):
            osa.spines[strana].set_visible(False)

    s.uloz(fig, "optuna-historie")
    return data


# =============================================================================
# 2 · Logaritmická škála rychlosti učení
# =============================================================================

ETA_MIN, ETA_MAX = 1e-4, 1e-1     # tři dekády
POCET_VZORKU = 300
SEED_SKALY = 3


def _podily_v_dekadach(vzorky):
    """Podíl vzorků v každé ze tří dekád, odspodu."""
    hrany = np.array([1e-4, 1e-3, 1e-2, 1e-1])
    pocty, _ = np.histogram(vzorky, bins=hrany)
    return pocty / len(vzorky)


def logaritmicka_skala() -> tuple:
    """Rovnoměrně v η proti rovnoměrně v log η: kam body doopravdy padnou."""
    # Přesná hodnota ze slidu: podíl lineárně rovnoměrného rozdělení nad 0,01
    # je (0,1 − 0,01) / (0,1 − 0,0001) = 0,9009.
    podil_horni = (ETA_MAX - 1e-2) / (ETA_MAX - ETA_MIN)
    assert round(podil_horni, 3) == 0.901, podil_horni

    # Body nejsou losované, ale položené na kvantily obou rozdělení: obrázek
    # pak ukazuje přesně podíl ze slidu, ne odchylku jednoho losování.
    # Náhodný je jen svislý rozptyl bodů.
    kvantily = (np.arange(POCET_VZORKU) + 0.5) / POCET_VZORKU
    linearne = ETA_MIN + kvantily * (ETA_MAX - ETA_MIN)
    logaritmicky = 10.0 ** (math.log10(ETA_MIN) + kvantily
                            * (math.log10(ETA_MAX) - math.log10(ETA_MIN)))
    podily_lin = _podily_v_dekadach(linearne)
    podily_log = _podily_v_dekadach(logaritmicky)
    assert round(float(podily_lin[2]), 2) == 0.90, podily_lin
    assert list(np.round(podily_log, 4)) == [0.3333, 0.3333, 0.3333]

    rng = np.random.default_rng(SEED_SKALY)
    fig, osy = plt.subplots(2, 1, figsize=(7.6, 3.9), sharex=True)
    hrany = [1e-4, 1e-3, 1e-2, 1e-1]

    for osa, vzorky, podily, nadpis, barva in (
            (osy[0], linearne, podily_lin,
             r"rovnoměrně v $\eta$", s.CERVENA),
            (osy[1], logaritmicky, podily_log,
             r"rovnoměrně v $\log_{10}\eta$   (log=True)", s.TYRKYSOVA)):
        for i in range(3):
            if i % 2 == 0:
                osa.axvspan(hrany[i], hrany[i + 1], color=s.SEDIVA, zorder=0)
            osa.text(math.sqrt(hrany[i] * hrany[i + 1]), 0.80,
                     f"{100 * podily[i]:.0f} %", ha="center", va="center",
                     fontsize=14, color=s.MODRA, fontweight="bold")
        osa.scatter(vzorky, rng.uniform(0.05, 0.45, POCET_VZORKU), s=10,
                    color=barva, alpha=0.65, zorder=3)
        osa.set(xscale="log", xlim=(ETA_MIN, ETA_MAX), ylim=(0, 1), yticks=[])
        osa.set_title(nadpis, fontsize=13.5, color=s.MODRA, pad=5, loc="left")
        for strana in ("top", "left", "right"):
            osa.spines[strana].set_visible(False)
        osa.spines["bottom"].set_color(SEDA_CARA)
        osa.tick_params(labelsize=11.5)

    osy[1].set_xlabel(r"rychlost učení $\eta$   (300 bodů, tři dekády)",
                      fontsize=12.5, color=s.MODRA)
    fig.tight_layout()
    s.uloz(fig, "logaritmicka-skala")
    return podily_lin, podily_log


# =============================================================================
# 3 · Mapa metod celého semestru
# =============================================================================

# Rozpočty black boxu z projektu (cviceni/projekt-2026, schváleno 3. 11.):
# 300 / 4 000 / 20 000 vyhodnocení pro funkce se 2 / 20 / 2 000 proměnnými.
ROZPOCTY_PROJEKTU = (300, 4000, 20000)


def mapa_predmetu() -> None:
    """Mapa: co o funkci vím (svisle) × kolik vyhodnocení metoda spotřebuje."""
    fig, osa = plt.subplots(figsize=(11.9, 3.55))
    x0, x1 = 0.55, 6.45            # log10 počtu vyhodnocení
    osa.set(xlim=(x0, x1), ylim=(0, 10))

    # tři pásy „co o funkci vím“
    pasy = ((7.05, 10.0, "#f3f8fc"), (4.55, 7.05, "#fafcfd"), (0.0, 4.55, "#f6f7f5"))
    for dole, nahore, barva in pasy:
        osa.axhspan(dole, nahore, color=barva, zorder=0)
    for y in (4.55, 7.05):
        osa.axhline(y, color=SEDA_CARA, linewidth=1.0, zorder=1)

    osa.set_yticks([8.5, 5.8, 2.6])
    osa.set_yticklabels(["vzorec\na konvexita", "vzorec\na derivace",
                         "jen hodnoty\n(černá skříňka)"],
                        fontsize=11.5, color=s.MODRA, weight="bold",
                        linespacing=1.25)
    osa.tick_params(axis="y", length=0, pad=8)
    osa.set_xticks([1, 2, 3, 4, 5, 6])
    osa.set_xticklabels(["10", "100", "1 000", "10 000", "100 000",
                         "1 000 000"], fontsize=11)
    osa.set_xlabel("kolik vyhodnocení funkce metoda spotřebuje (řádově)",
                   fontsize=12, color=s.MODRA, labelpad=4)
    osa.set_ylabel("co o funkci vím", fontsize=12, color=s.MODRA, labelpad=6)
    for strana in ("top", "right", "left"):
        osa.spines[strana].set_visible(False)
    osa.spines["bottom"].set_color(SEDA_CARA)
    for x in (1, 2, 3, 4, 5, 6):
        osa.axvline(x, color="#e3eaee", linewidth=0.8, zorder=1)

    def krabice(xa, xb, ya, yb, nadpis, radky, vypln, obrys, silny=False,
                velikost=12.0):
        osa.add_patch(FancyBboxPatch(
            (xa, ya), xb - xa, yb - ya,
            boxstyle="round,pad=0.0,rounding_size=0.12",
            facecolor=vypln, edgecolor=obrys,
            linewidth=3.0 if silny else 1.8, zorder=3,
            mutation_aspect=(10 / (x1 - x0)) * 0.55))
        stred = 0.5 * (xa + xb)
        n = len(radky)
        krok = 0.78
        vrch = 0.5 * (ya + yb) + 0.5 * n * krok
        osa.text(stred, vrch, nadpis, ha="center", va="center",
                 fontsize=velikost, weight="bold", color=obrys, zorder=5)
        for i, radek in enumerate(radky):
            osa.text(stred, vrch - (i + 1) * krok - 0.06, radek, ha="center",
                     va="center", fontsize=10.3, color="#2f3b45", zorder=5)

    # svět 1 · konvexní úloha se vzorcem
    krabice(0.72, 2.62, 7.32, 9.74,
            "solvery: simplex, QP",
            ["přednášky 1–3 · KKT a dualita", "jistota globálního optima"],
            s.SVETLE_MODRA, BARVA_VZOREC)
    krabice(1.05, 3.55, 4.95, 6.70,
            "gradientní sestup, Newtonova metoda",
            ["přednáška 4 · bez konvexity jen lokální minimum"],
            "#eaf1f7", BARVA_VZOREC, velikost=11.5)

    # svět 3 · pomalá černá skříňka (dnešek)
    krabice(0.72, 2.50, 1.25, 4.20,
            "bayesovská optimalizace",
            ["gaussovský proces + EI, UCB", "TPE (Optuna) · dnešek"],
            "#fdefd4", BARVA_POMALA, silny=True, velikost=12.6)

    # svět 2 · rychlá černá skříňka
    krabice(2.86, 6.40, 1.25, 4.20,
            "heuristiky, genetické algoritmy, roje",
            ["přednáška 5: Nelder–Mead · hill climbing · tabu search · SA · CRS · ES",
             "přednášky 6–9: genetické algoritmy · TSP · mravenci ACO · roj PSO"],
            "#d5eff0", BARVA_RYCHLA)

    # rozpočty black boxu z projektu
    for rozpocet in ROZPOCTY_PROJEKTU:
        osa.scatter([math.log10(rozpocet)], [0.55], s=95, marker="D",
                    color=s.CERVENA, edgecolor="white", linewidth=1.0,
                    zorder=6, clip_on=False)
    osa.text(math.log10(ROZPOCTY_PROJEKTU[-1]) + 0.13, 0.55,
             "rozpočty black boxu z projektu: 300 · 4 000 · 20 000",
             ha="left", va="center", fontsize=10.5, color=s.CERVENA,
             weight="bold", zorder=6)

    # hlavní sdělení: úhlopříčka a výjimka vlevo dole
    osa.text(4.95, 8.55, "čím méně o funkci vím,\ntím víc vyhodnocení potřebuju…",
             ha="center", va="center", fontsize=12, color=SEDA_TMAVA,
             style="italic", linespacing=1.3, zorder=6)
    osa.add_patch(FancyArrowPatch((4.95, 7.45), (4.95, 4.45),
                                  arrowstyle="-|>", mutation_scale=18,
                                  linewidth=2.2, color=SEDA_TMAVA, zorder=6))
    osa.text(0.60, 0.55, "…nebo je musím vybírat chytře", ha="left",
             va="center", fontsize=10.5, color=BARVA_POMALA, style="italic",
             weight="bold", zorder=6)

    fig.tight_layout(pad=0.4)
    s.uloz(fig, "mapa-predmetu")


def main() -> None:
    data = optuna_historie()
    print(f"optuna: nejlepsi pokus {data['nejlepsi_pokus']}, "
          f"presnost {data['nejlepsi_hodnota']:.4f}, "
          f"vychozi sampler {data['vychozi_sampler']}")
    for klic, hodnota in data["nejlepsi_parametry"].items():
        print(f"   {klic:<8} {hodnota:.5g}" if isinstance(hodnota, float)
              else f"   {klic:<8} {hodnota}")
    for klic, hodnota in data["dulezitost"].items():
        print(f"   dulezitost {klic:<8} {hodnota:.3f}")
    podily_lin, podily_log = logaritmicka_skala()
    print("logaritmicka skala: podily v dekadach linearne",
          np.round(podily_lin, 3), "logaritmicky", np.round(podily_log, 3))
    mapa_predmetu()
    print("hotovo:", s.OUT)


if __name__ == "__main__":
    main()
