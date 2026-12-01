"""Vytvoří všechny ilustrace desáté přednášky.

Spuštění:

    cd prednasky/L10/kod && uv run python generuj_obrazky.py

Obrázky jsou kvůli přehlednosti rozdělené po blocích přednášky do souborů
``obrazky_blok0.py`` až ``obrazky_blok6.py``; tenhle skript je jen spustí
všechny za sebou. Společnou paletu, cestu k výstupu, simulátor pacienta,
gaussovský proces i akviziční funkce drží ``spolecne.py``; závazná čísla
hlavního příkladu tiskne ``pacient_simulator.py``.

Nastavením proměnné prostředí ``OMM_NAHLEDY`` na adresář se vedle SVG uloží
i rastrové náhledy pro rychlou vizuální kontrolu; do repozitáře nepatří.
"""

import runpy

BLOKY = (
    ("obrazky_blok0", "tři světy: kde jsme v předmětu"),
    ("obrazky_blok1", "drahá černá skříňka, mřížka a náhoda"),
    ("obrazky_blok2", "surogátní model a gaussovský proces"),
    ("obrazky_blok3", "akviziční funkce"),
    ("obrazky_blok4", "celá smyčka a síla metody"),
    ("obrazky_blok5", "TPE"),
    ("obrazky_blok6", "Optuna, logaritmická škála a mapa předmětu"),
)


def main() -> None:
    for jmeno, popis in BLOKY:
        print(f"→ {jmeno}: {popis}")
        runpy.run_module(jmeno, run_name="__main__")


if __name__ == "__main__":
    main()
