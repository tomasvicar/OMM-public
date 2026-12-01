"""Simulátor pacienta jako drahá černá skříňka – společný pro celé cvičení.

Je to **kopie** simulátoru z desáté přednášky
(`prednasky/L10/kod/spolecne.py`), a to záměrně: notebooky běží v Colabu,
kde zbytek repozitáře není, takže se simulátor musí vejít do notebooku.
Aby se kopie od originálu neodchýlila, umí se s přednáškou porovnat:

    uv run python cviceni/C10/kod/cerna_skrinka.py

Vypíše referenční čísla a – je-li přednáška po ruce – ověří, že skóre na
husté mřížce souhlasí s originálem na 1e-12.

Co simulátor dělá: dostane dávku na cyklus `d` [mg/m2] a interval mezi cykly
`T` [dny] a vrátí **jedno zašuměné číslo**. Žádná derivace, žádný vzorec.
Optimum je (60 mg/m2, 21 dní) se skóre 42,13 bodu; to ví jen vyučující,
studenti ne. Simulátor je hračka, ne farmakologický model.
"""

import numpy as np

# --- Závazné konstanty (opsané z přednášky, neměnit) ----------------------

K = 0.55        # jak rychle saturuje účinek s dávkovou intenzitou
D0 = 85.0       # práh akutní toxicity [mg/m2]
W = 6.0         # šířka prahu [mg/m2]
ALFA = 40.0     # váha akutní toxicity
RO = 0.05       # váha repopulace nádoru při dlouhé pauze
T_REF = 14.0    # od jakého intervalu se repopulace projeví [dny]

DAVKA_OPT = 60.0      # d* [mg/m2]
INTERVAL_OPT = 21.0   # T* [dny]

MEZE = ((20.0, 100.0), (10.0, 35.0))   # (d_min, d_max), (T_min, T_max)
DOLNI, HORNI = np.array(MEZE).T        # rohy oblasti
SIGMA_SUM = 2.0                        # směrodatná odchylka odezvy pacienta


def _dopocitej_konstanty():
    """BETA a GAMA takové, aby gradient skóre v bodě (60, 21) byl nulový."""
    d, t = DAVKA_OPT, INTERVAL_OPT
    inten = d / t
    sklon_ucinku = 100.0 * K * np.exp(-K * inten)
    sig = 1.0 / (1.0 + np.exp(-(d - D0) / W))
    sig_derivace = sig * (1.0 - sig) / W

    p = t * ALFA * sig_derivace
    beta = (sklon_ucinku - p) / (2.0 * inten)
    gama = (p * d + 2.0 * RO * (t - T_REF) * t**2) / 21.0
    return beta, gama


BETA, GAMA = _dopocitej_konstanty()   # 1,6312 a 20,7136


def skore(davka, interval):
    """Skutečné (nezašuměné) skóre režimu – co by dalo nekonečně mnoho pacientů."""
    davka = np.asarray(davka, dtype=float)
    interval = np.asarray(interval, dtype=float)
    inten = davka / interval
    ucinek = 100.0 * (1.0 - np.exp(-K * inten))
    akutni = ALFA / (1.0 + np.exp(-(davka - D0) / W))
    kumulativni = BETA * inten**2
    zatez = GAMA * (21.0 / interval)
    regrust = RO * np.maximum(0.0, interval - T_REF) ** 2
    return ucinek - akutni - kumulativni - zatez - regrust


SKORE_OPT = float(skore(DAVKA_OPT, INTERVAL_OPT))   # 42,13


def zmer(davka, interval, rng):
    """Jedno **drahé** vyhodnocení: skóre plus odezva jednoho pacienta.

    Ve skutečnosti by tenhle řádek byl dvacetiminutová simulace nebo týden
    měření; tady trvá milisekundu, ale bereme ho jako drahý – počítáme,
    kolikrát se zavolal.
    """
    return skore(davka, interval) + rng.normal(0.0, SIGMA_SUM, size=np.shape(davka))


def nahodne_body(rng, pocet):
    """`pocet` rovnoměrně náhodných bodů uvnitř mezí, tvar (pocet, 2)."""
    return DOLNI + rng.random((pocet, 2)) * (HORNI - DOLNI)


# --- Porovnání s přednáškou -----------------------------------------------


def _porovnej_s_prednaskou():
    """Ověří, že kopie počítá totéž co originál z přednášky."""
    import importlib.util
    from pathlib import Path

    cesta = (Path(__file__).resolve().parents[3]
             / "prednasky" / "L10" / "kod" / "spolecne.py")
    if not cesta.exists():
        return f"přeskočeno – {cesta} tu není (Colab?)"

    spec = importlib.util.spec_from_file_location("_prednaska", cesta)
    modul = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modul)

    dd = np.linspace(*MEZE[0], 97)
    tt = np.linspace(*MEZE[1], 89)
    mrizka_d, mrizka_t = np.meshgrid(dd, tt, indexing="ij")
    odchylka = float(np.abs(skore(mrizka_d, mrizka_t)
                            - modul.skore(mrizka_d, mrizka_t)).max())
    assert odchylka < 1e-12, f"kopie se od přednášky odchýlila o {odchylka}"
    for jmeno in ("K", "D0", "W", "ALFA", "RO", "T_REF", "SIGMA_SUM", "MEZE"):
        assert getattr(modul, jmeno) == globals()[jmeno], f"konstanta {jmeno} se liší"
    return f"OK – největší odchylka od přednášky {odchylka:.1e}"


def main():
    print("Simulátor pacienta – referenční čísla")
    print("-" * 38)
    print(f"BETA = {BETA:.4f}, GAMA = {GAMA:.4f}")
    print(f"optimum (d*, T*) = ({DAVKA_OPT:.0f} mg/m2, {INTERVAL_OPT:.0f} dní)")
    print(f"skóre v optimu = {SKORE_OPT:.4f} bodu")

    h = 1e-5
    gradient = np.array([
        (skore(DAVKA_OPT + h, INTERVAL_OPT) - skore(DAVKA_OPT - h, INTERVAL_OPT)) / (2 * h),
        (skore(DAVKA_OPT, INTERVAL_OPT + h) - skore(DAVKA_OPT, INTERVAL_OPT - h)) / (2 * h),
    ])
    print(f"gradient v optimu = {gradient} (musí být nula)")
    assert np.allclose(gradient, 0.0, atol=1e-6), "optimum není stacionární bod"

    dd = np.linspace(*MEZE[0], 801)
    tt = np.linspace(*MEZE[1], 801)
    mrizka = skore(dd[:, None], tt[None, :])
    i = np.unravel_index(np.argmax(mrizka), mrizka.shape)
    print(f"maximum na jemné mřížce: d = {dd[i[0]]:.3f}, T = {tt[i[1]]:.3f}, "
          f"S = {mrizka[i]:.4f}")
    print(f"rozsah skóre v oblasti: {mrizka.min():.1f} až {mrizka.max():.1f}")

    rng = np.random.default_rng(0)
    vzorek = zmer(np.full(10_000, DAVKA_OPT), np.full(10_000, INTERVAL_OPT), rng)
    print(f"šum: 10 000 měření v optimu má průměr {vzorek.mean():.3f} "
          f"a sm. odchylku {vzorek.std():.3f} (čekáme {SKORE_OPT:.2f} a {SIGMA_SUM})")
    # Kontrolují se oba momenty: průměr chytí posunutý simulátor, směrodatná
    # odchylka simulátor, který šum zapomněl přičíst.
    assert abs(vzorek.mean() - SKORE_OPT) < 0.1, "šum posouvá průměr"
    assert abs(vzorek.std() - SIGMA_SUM) < 0.1, "šum má špatnou šířku"

    print("\nShoda s přednáškou:", _porovnej_s_prednaskou())


if __name__ == "__main__":
    main()
