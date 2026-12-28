"""Split-aware, zero-leakage content generators for Text, ALL 55 Greek symbols, and 2D Math.

Upgraded for real-world multi-line document & formula screenshots:
  - Text corpus mixes rich split-disjoint Norwegian/English prose phrases (1-4 words, up to ~28 chars)
    WITH combinatorially generated pronounceable pseudo-words & character sequences, forcing the
    Transformer OCR decoder to read character-by-character rather than memorizing a word list.
  - Greek corpus systematically covers ALL 55 Greek symbols across all 8 styles & sizes.
  - Math corpus covers all 6 categories including parenthesized polynomial integrals like
    `\\int (3x^{2} - 4x + 5) dx`, Unicode math minus (`−`), and classic KaTeX/LaTeX mixed
    upright-digit / italic-variable typography.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from .math_renderer import (
    BigOp,
    Checkbox,
    CopyIcon,
    Frac,
    Integral,
    MathNode,
    Matrix,
    Script,
    Seq,
    Sqrt,
    Sym,
    Vector,
)
from .symbols import (
    ALL_GREEK_SYMBOLS,
    GREEK_LOWER,
    GREEK_MATH_VARIANTS,
    GREEK_UPPER_DISTINCT,
    GREEK_UPPER_HOMOGLYPHS,
    MATH_UNICODE_SYMBOLS,
)


@dataclass(frozen=True)
class GeneratedContent:
    """A single generated content item (either plain text/Greek or a 2D MathNode)."""

    target_text: str
    math_node: Optional[MathNode] = None
    content_group: str = ""  # used for leakage verification


# ---------------------------------------------------------------------------
# Split-partitioned Text Corpus (Rich Norwegian + English + Pseudo-Words)
# ---------------------------------------------------------------------------

_BASE_WORDS: Tuple[str, ...] = (
    # Core Norwegian prose, short 1-2 letter function words, and exercise phrasing
    "i", "å", "er", "ha", "si", "se", "gå", "få", "ta", "gi", "to", "tre", "fire", "fem", "seks",
    "syv", "ni", "ti", "her", "har", "du", "en", "et", "den", "det", "de", "vi", "jeg", "deg", "meg", "seg",
    "skal", "vil", "kan", "må", "bør", "får", "gjør", "gir", "tar", "ser", "vet", "tror",
    "hvis", "eller", "og", "men", "for", "med", "som", "på", "av", "til", "fra", "om",
    "ikke", "mer", "mest", "også", "da", "når", "så", "inn", "ut", "opp", "ned", "ved",
    "før", "først", "etter", "selv", "alle", "annen", "annet", "andre", "helt", "bare",
    "kun", "hver", "hvert", "mye", "litt", "stor", "større", "liten", "mindre", "ny", "god",
    "bedre", "best", "lett", "lettere", "vanskelig", "vanskeligere", "spesiell", "spesielt",
    "norsk", "stil", "tema", "ifra", "innen", "blant", "mellom", "gjennom", "under", "over",
    "oppgave", "oppgaven", "oppgaver", "beregn", "regn", "finn", "vis", "vise", "løs", "løse",
    "løsning", "løsningen", "løsningsforslag", "løsningsforslaget", "steg", "eksempel",
    "substitusjon", "delvis", "integrasjon", "integral", "integralet", "integraler",
    "integraloppgave", "ubestemt", "ubestemte", "bestemt", "bestemte", "derivert", "deriverte",
    "antiderivert", "funksjon", "funksjonen", "funksjoner", "ligning", "ligningen", "ulikhet",
    "polynom", "polynomet", "uttrykk", "uttrykket", "verdi", "verdien", "verdier", "grense",
    "grenseverdi", "rekke", "rekken", "følge", "sum", "summen", "produkt", "produktet",
    "kvotient", "faktor", "faktorer", "primtall", "heltall", "desimal", "prosent", "forhold",
    "andel", "nivå", "konstant", "variabel", "parameter", "koeffisient", "eksponent", "rot",
    "matrise", "matrisen", "matrisene", "matriser", "matriseproduktet", "grunnleggende",
    "regning", "gitt", "legg", "merke", "blir", "like", "tilhørende", "vektor", "vektoren",
    "vektorer", "brøk", "brøken", "teller", "nevner", "determinant", "determinanten",
    "invers", "inverse", "transponert", "egenverdi", "egenverdier", "egenverdiene",
    "egenvektor", "egenvektorer", "egenvektorene", "finn", "inn", "mann", "tillegg", "samme",
    "skalarprodukt", "kryssprodukt", "norm", "lengde", "vinkel", "radius", "diameter",
    "areal", "omkrets", "volum", "flate", "kurve", "graf", "punkt", "linje", "plan", "rom",
    "akse", "koordinat", "origo", "tangent", "normal", "stigningstall", "bunn", "topp",
    "analyse", "beregning", "fysikk", "kjemi", "matte", "matematikk", "statistikk", "logikk",
    "sannsynlighet", "varians", "avvik", "snitt", "median", "utvalg", "fordeling", "strata",
    "trening", "test", "verifisering", "validering", "modell", "modellen", "skala", "skrift",
    "kursiv", "understrek", "fet", "tall", "formel", "formelen", "bevis", "teorem", "lemma",
    "setning", "regel", "metode", "metoden", "bruk", "forenkle", "utled", "forklar", "sjekk",
    "sammenlign", "resultat", "resultatet", "feil", "feilrate", "presisjon", "kvalitet",
    "rapport", "tabell", "figur", "kapittel", "avsnitt", "tittel", "notat", "svar", "svaret",
    "kraft", "energi", "fart", "hastighet", "akselerasjon", "spenning", "strøm", "motstand",
    "frekvens", "bølge", "bølger", "lys", "varme", "trykk", "tetthet", "masse", "vekt",
    "årsak", "økning", "ærlighet", "høyde", "bredde", "dybde", "størrelse", "værdata",
    "støynivå", "læring", "øvelse", "åpning", "særpreg", "kjøring", "mønster", "optisk",
    "tegn", "lesing", "bilde", "bildet", "piksel", "filter", "nettverk", "lag", "system",
    "kjerne", "prøve", "kontroll", "status", "datasett", "splitt", "vektet", "balanse",
    "klasse", "gruppe", "indeks", "nøkkel", "signal", "støy", "kilde", "nord", "sør",
    "øst", "vest", "høst", "vår", "vinter", "sommer", "blå", "grønn", "rød", "gul", "hvit",
    "svart", "grå", "klar", "enkel", "dobbel", "trippel", "global", "lokal", "eksakt",
    "tilnærmet", "stabil", "rask", "sikker", "åpen", "fri", "lisens", "standard", "versjon",
    "æther", "øre", "ångström", "føre", "løp", "måler", "måling", "søk", "rør", "kø",
    "blåbær", "sjåfør", "miljø", "skjermbilde", "utklipp", "tekst", "linjer", "avsnittet",
    # General everyday Norwegian prose vocabulary rich in double consonants (ll/nn/mm/tt/pp/rr/ss/dd/ff),
    # confusable clusters (ld/nd/ill/lil/erer), and æ/ø/å (strictly hash-split 70/15/15 across splits)
    "kopp", "koppen", "kaffe", "kaffetrakteren", "morgen", "morgenen", "kveld", "kvelden",
    "natt", "natten", "dagen", "dagens", "uken", "tiden", "pause", "pausen", "pusterom",
    "telefon", "telefonen", "melding", "meldingen", "meldinger", "endring", "endringer",
    "begynne", "begynner", "kreve", "krever", "finnes", "kjenne", "kjenner", "vinne", "vinner",
    "sende", "sender", "holde", "holder", "stille", "lille", "spille", "spiller", "falle", "faller",
    "kalle", "kaller", "telle", "teller", "fullt", "rolle", "rollen", "kjøkken", "kjøkkenbenken",
    "benken", "bordet", "rommet", "sommer", "stemme", "stemmen", "gammel", "gamle", "himmel",
    "kommer", "komme", "velkjent", "velkjente", "lune", "duft", "duften", "lyd", "lyden",
    "bobler", "etterfulgt", "fungere", "fungerer", "vurdere", "vurderer", "generere", "genererer",
    "studere", "studerer", "variere", "varierer", "definere", "definerer", "leverer", "noterer",
    "slags", "myk", "myke", "overgang", "inngang", "utgang", "tilgang", "gang", "søvn", "drøm",
    "virkelighet", "mulighet", "sikkerhet", "oppmerksomhet", "påminnelse", "opplevelse",
    "bevegelse", "forståelse", "forbindelse", "beskrivelse", "utvikling", "forklaring",
    "varme", "kalde", "kaldt", "slurk", "slurken", "senker", "løfter", "trekker", "trekke",
    "rekker", "setter", "legger", "åpner", "lukker", "skriver", "leser", "tenker", "føler",
    "hører", "skuldrene", "skulder", "millimeter", "centimeter", "kilometer", "sekund", "minutt",
    "egentlig", "vanlig", "rolig", "tidlig", "mulig", "tydelig", "plutselig", "naturlig", "særlig",
    "travel", "travelt", "arbeid", "arbeidet", "regnvær", "solskinn", "frihelg", "helg", "ferie",
    "ritual", "ritualet", "pust", "pusten", "vindu", "vinduet", "rundt", "par", "alt", "byr", "brer",
    "plinge", "ringer", "koker", "smaker", "farger", "skygger", "tanker", "ord", "ordene",
    # English scientific & general terms covering Q, W, X, Z, J, C densely
    "quantum", "wave", "matrix", "vector", "zero", "exact", "quartz", "journal", "flux",
    "zone", "query", "widget", "pixel", "focus", "zoom", "batch", "epoch", "loss", "score",
    "metric", "split", "valid", "check", "train", "quick", "jump", "box", "axis", "grid",
    "peak", "sync", "complex", "convex", "jacobian", "kernel", "zipper", "oxygen", "carbon",
    "joule", "watt", "hertz", "newton", "pascal", "kelvin", "weber", "tesla", "python",
    "script", "window", "screen", "image", "tensor", "layer", "graph", "value", "alpha",
    "omega", "sigma", "delta", "gamma", "theta", "lambda", "epsilon", "integral", "derivative",
    # Extended Norwegian prose, academic STEM, tables, boxes & web UI vocabulary
    "tabell", "tabellen", "tabeller", "kolonne", "kolonner", "rad", "rader", "celle", "celler",
    "rute", "ruten", "ruter", "ramme", "rammen", "boks", "boksen", "felt", "feltet", "skjema",
    "kopier", "kopiere", "kopiert", "lim", "lime", "utklippstavle", "kode", "koden", "kodeblokk",
    "knapp", "knappen", "ikon", "ikonet", "lenke", "nettside", "nettleser", "fane", "vinduer",
    "navn", "enhet", "enheter", "dato", "tid", "tidspunkt", "totalt", "gjennomsnitt",
    "avstand", "eksempler", "eksemplet", "definisjon", "definisjonen", "egenskap", "egenskaper",
    "betingelse", "betingelser", "antakelse", "konklusjon", "sammenheng", "proporsjonal",
    "kontinuerlig", "deriverbar", "integrerbar", "konvergerer", "divergerer", "ortogonal",
    "symmetrisk", "lineær", "lineære", "kvadratisk", "eksponentiell", "logaritmisk",
    "trigonometrisk", "partiell", "partielle", "differensial", "tilnærming", "feilmargin",
    "usikkerhet", "målefeil", "temperatur", "bølgelengde", "amplitude", "fase", "impedans",
    "induktans", "kapasitans", "elektron", "proton", "foton", "atom", "molekyl", "reaksjon",
    "likevekt", "konsentrasjon", "entropi", "entalpi", "trykkfall", "strømning", "friksjon",
    "moment", "impuls", "banefart", "gravitasjon", "potensial", "feltlinjer", "fluks",
    "sirkulasjon", "divergens", "rotasjon", "gradient", "laplacian", "vektorrom", "underrom",
    "basis", "dimensjon", "rang", "projeksjon", "speiling", "transformasjon", "server", "klient",
    "database", "spørring", "forespørsel", "respons", "grensesnitt", "komponent", "modul",
    "pakke", "bibliotek", "konfigurasjon", "dokumentasjon", "installasjon", "implementasjon",
    "optimalisering", "evaluering", "arkitektur", "algoritme", "struktur", "register", "minne",
    "prosessor", "liste", "punktliste", "overskrift", "bunntekst", "marg", "spalte", "linjeskift",
    "bokstav", "tegnsett", "kommando", "terminal", "verktøy", "prosjekt", "mappe", "filnavn",
    "bruker", "passord", "sertifikat", "kryptering", "sikkerhetskopi", "oppdatering", "utgivelse",
    "endringslogg", "feilmelding", "advarsel", "informasjon", "bekreftelse", "fullført", "venter",
    "aktiv", "inaktiv", "vellykket", "mislykket", "ferdig", "åpne", "lukke", "lagre",
    "slett", "rediger", "fjern", "velg", "filtrer", "sorter", "eksporter",
    "importer", "opprett", "bekreft", "avbryt", "tilbake", "neste", "forrige", "hjelp", "meny",
    "innstillinger", "oversikt", "detaljer", "sammendrag", "historikk", "logg",
    "hendelse", "oppgaveliste", "sjekkliste", "krav", "mål", "framgang", "leveranse",
    "forskjell", "likhet", "sammenligning", "fordel", "ulempe", "løsninger", "problemer",
    "spørsmål", "kommentar", "merknad", "henvisning", "kildekode", "eksempelkode", "syntaks",
    "kommandoer", "argumenter", "parametere", "returverdi", "unntak", "feilhåndtering",
    "ytelse", "hastigheter", "kapasitet", "forbruk", "kostnad", "budsjett", "inntekt", "utgift",
    "antall", "mengde", "lengder", "bredder", "høyder", "arealer", "volumer",
    "tidssone", "kalender", "måned", "januar", "februar", "mars", "april", "juni", "juli",
    "august", "september", "oktober", "november", "desember", "mandag", "tirsdag", "onsdag",
    "torsdag", "fredag", "lørdag", "søndag", "norge", "oslo", "bergen", "trondheim", "tromsø",
    "stavanger", "universitet", "skole", "student", "lærer", "forelesning", "eksamen", "pensum",
    "kapitler", "sider", "bøker", "artikkel", "rapporten", "forskning", "eksperiment", "hypotese",
    "observasjon", "konklusjoner", "metodikk", "datagrunnlag", "resultater", "diskusjon",
    # Extended English prose, UI, tables, and STEM vocabulary
    "table", "column", "row", "cell", "header", "footer", "border", "frame", "card", "panel",
    "copy", "paste", "clipboard", "button", "icon", "badge", "label", "input", "output", "form",
    "checkbox", "checked", "empty", "active", "pending", "done", "error", "warning",
    "success", "failed", "total", "average", "mean", "percent", "ratio", "range",
    "count", "name", "type", "unit", "date", "time", "size", "width", "height", "depth",
    "speed", "force", "mass", "energy", "power", "voltage", "current", "charge", "field",
    "angle", "phase", "frequency", "period", "length", "area", "volume", "density",
    "pressure", "entropy", "function", "variable", "constant", "theorem", "proof",
    "solution", "example", "exercise", "problem", "method", "result", "summary", "overview",
    "section", "chapter", "figure", "equation", "formula", "symbol", "greek", "number", "string",
    "array", "object", "module", "package", "library", "command", "config",
    "default", "custom", "release", "update", "install", "build", "debug", "profile",
)

_UNIQUE_WORDS: Tuple[str, ...] = tuple(dict.fromkeys(_BASE_WORDS))

# Norwegian/Latin syllable tables for generating combinatorially rich unseen pseudo-words
# (prevents decoder word-dictionary memorization and forces true character-by-character OCR!)
_ONSETS = (
    "", "b", "bl", "br", "c", "d", "dr", "f", "fl", "fr", "g", "gl", "gr", "h", "j",
    "k", "kl", "kn", "kr", "kv", "l", "m", "n", "p", "pl", "pr", "q", "r", "s", "sk",
    "sl", "sm", "sn", "sp", "st", "str", "sv", "t", "tr", "tv", "v", "w", "x", "z",
)
_VOWELS = ("a", "e", "i", "o", "u", "y", "æ", "ø", "å", "e", "i", "o", "ø", "å", "ei", "au", "øy")
_CODAS = (
    "", "", "", "d", "f", "g", "k", "l", "ld", "lt", "ll", "m", "mm", "n", "nn", "nd", "ng", "nk", "ns",
    "nt", "p", "pp", "r", "rr", "rd", "rk", "rl", "rm", "rn", "rs", "rt", "s", "ss", "sk", "st", "t", "tt", "v", "x", "z",
)
# Explicit double-consonant & visually confusable Norwegian medial clusters (forces stroke-level OCR!)
_DOUBLE_MEDIALS = (
    "ll", "ll", "nn", "nn", "mm", "mm", "tt", "pp", "kk", "rr", "ss", "dd", "ff",
    "ld", "nd", "rd", "lm", "rm", "lt", "nt", "ng", "nk", "mp", "st", "sk",
)
_NO_SUFFIXES = (
    "", "", "", "e", "er", "en", "et", "ene", "ing", "inger", "else", "het", "lig", "erer", "ert", "te", "de",
)


def _hash_bucket(key: str) -> int:
    """Deterministic bucket in [0, 99] from SHA-256."""
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") % 100


def _split_matches_hash(key: str, split: str) -> bool:
    """Partition universe strictly into 70% train / 15% val / 15% test by content hash."""
    b = _hash_bucket(key)
    if split == "train":
        return b < 70
    if split == "val":
        return 70 <= b < 85
    if split == "test":
        return b >= 85
    raise ValueError(f"Unknown split: {split!r}")


def _words_for_split(split: str) -> List[str]:
    words = [w for w in _UNIQUE_WORDS if _split_matches_hash(f"word:{w}", split)]
    if not words:
        raise RuntimeError(f"No words assigned to split {split!r}")
    return words


_SPLIT_WORDS: Dict[str, List[str]] = {
    s: _words_for_split(s) for s in ("train", "val", "test")
}

_SPLIT_NUM_OFFSET = {"train": (10, 699), "val": (700, 849), "test": (850, 999)}
_SPLIT_DEC_TENTHS = {"train": [1, 2, 3, 4, 6, 7], "val": [5, 8], "test": [0, 9]}


def _make_pseudo_word(rng: random.Random, min_syl: int = 1, max_syl: int = 3) -> str:
    # ~50% of pseudo-words explicitly exercise double consonants (ll, nn, mm, tt, pp, dd, ff)
    # and confusable clusters (ill/lil, inn/imm, ld/nd, -erer, -else, ø/o, æ/e, å/a)
    if rng.random() < 0.50:
        onset = rng.choice(_ONSETS)
        v1 = rng.choice(("a", "e", "i", "i", "o", "u", "ø", "å", "æ"))
        med = rng.choice(_DOUBLE_MEDIALS)
        if rng.random() < 0.35:
            # Explicit narrow-stroke contrast: ill, lil, inn, imm, omm, ell, ull, all
            core = onset + rng.choice(("ill", "lil", "inn", "imm", "omm", "ell", "enn", "ull", "all", "eld", "ind"))
        else:
            core = onset + v1 + med
        suf = rng.choice(_NO_SUFFIXES)
        word = core + (suf if suf else rng.choice(("e", "er", "en", "et", "t", "")))
    else:
        n_syl = rng.randint(min_syl, max_syl)
        parts = [rng.choice(_ONSETS) + rng.choice(_VOWELS) + rng.choice(_CODAS) for _ in range(n_syl)]
        word = "".join(parts)
    if rng.random() < 0.25 and word:
        word = word[0].upper() + word[1:]
    return word[:14] if word else "ab"


def _maybe_punct(word: str, rng: random.Random) -> str:
    r = rng.random()
    if r < 0.08:
        return word + ","
    if r < 0.14:
        return word + "."
    if r < 0.19:
        return word + ":"
    if r < 0.23:
        return word + "?"
    if r < 0.26:
        return word + "!"
    if r < 0.30:
        return "(" + word
    if r < 0.34:
        return word + ")"
    if r < 0.37:
        return word + ")!"
    return word


def _build_raw_text_candidate(split: str, rng: random.Random, idx: int) -> str:
    words = _SPLIT_WORDS[split]
    lo, hi = _SPLIT_NUM_OFFSET[split]
    dec_pool = _SPLIT_DEC_TENTHS[split]

    def _pick_word(cap_prob: float = 0.28) -> str:
        w = words[rng.randrange(len(words))]
        if rng.random() < cap_prob:
            w = w[0].upper() + w[1:]
        return w

    pattern = idx % 12

    if pattern in (0, 1, 2):
        # Realistic 2-4 word Norwegian/English prose phrase (10-26 chars, matching line chunks!)
        target_words = rng.randint(2, 4)
        chosen: List[str] = []
        total_len = 0
        for wi in range(target_words):
            w = _pick_word(cap_prob=0.55 if wi == 0 else 0.08)
            if wi == target_words - 1:
                w = _maybe_punct(w, rng)
            elif rng.random() < 0.18:
                w = w + rng.choice([",", "."])
            if total_len + len(w) + (1 if chosen else 0) > 26 and chosen:
                break
            chosen.append(w)
            total_len += len(w) + (1 if len(chosen) > 1 else 0)
        return " ".join(chosen)

    if pattern == 3:
        # Mixed real + pseudo-word 2-3 word phrase (forces character reading in prose context!)
        w1 = _pick_word(cap_prob=0.45)
        w2 = _make_pseudo_word(rng, 2, 3)
        if rng.random() < 0.45:
            w3 = _maybe_punct(_pick_word(cap_prob=0.05), rng)
            cand = f"{w1} {w2} {w3}"
            if len(cand) <= 26:
                return cand
        return f"{w1} {_maybe_punct(w2, rng)}"[:26]

    if pattern == 4:
        # Pure pronounceable pseudo-words / multi-word pseudo-phrases (anti-memorization!)
        n_w = rng.choice([1, 2, 2, 3])
        toks = [_make_pseudo_word(rng, 1, 3) for _ in range(n_w)]
        if rng.random() < 0.40:
            toks[-1] = _maybe_punct(toks[-1], rng)
        return " ".join(toks)[:25]

    if pattern in (5, 10):
        # Short preposition/2-letter spacing (`i <word>`, `å <word>`, `en <word>`), en-dash, quotes, or dense clusters
        sub_p = rng.randrange(6)
        w1 = _pick_word(cap_prob=0.35)
        w2 = _pick_word(cap_prob=0.05) if rng.random() < 0.72 else _make_pseudo_word(rng, 1, 2).lower()
        if sub_p == 0:
            prep = rng.choice(["i", "i", "å", "å", "en", "et", "Si", "ta", "gi", "se", "om", "er", "av"])
            if rng.random() < 0.55 and len(w1) + len(w2) <= 19:
                return f"{w1} {prep} {_maybe_punct(w2, rng)}"[:26]
            return f"{prep} {w2} {_maybe_punct(w1.lower(), rng)}"[:26]
        if sub_p == 1:
            dash = "–" if rng.random() < 0.72 else "-"
            w3 = _pick_word(cap_prob=0.0)
            cand = f"{w1} {dash} {w2} {w3}"
            return (cand if len(cand) <= 26 else f"{w1} {dash} {w2}")[:26]
        if sub_p == 2:
            short = rng.choice(["før", "for", "Før", "For", "og før", "og for", "på", "så", "når", "hør", "tilhørende"])
            return f"{short} {w2} {_maybe_punct(w1.lower(), rng)}"[:26]
        if sub_p == 3:
            cluster = rng.choice(["ppm", "ppn", "omm", "onn", "rks", "rsk", "mm", "nn", "ll", "ld", "nd", "rn"])
            stem = rng.choice(["o", "u", "a", "i", "e"]) + cluster + rng.choice(["erk", "som", "ing", "else", "er", "en", "et"])
            return f"{w1[:10]} {stem[:13]}"[:26]
        if sub_p == 4:
            q = rng.choice(('"', "'"))
            return f"{q}{w1[:10]}{q} {w2[:10]}"[:25]
        w = _pick_word(cap_prob=0.55)
        if rng.random() < 0.35:
            w = w + "-" + _pick_word(cap_prob=0.0)[:8]
        return _maybe_punct(w, rng)[:24]

    if pattern == 6:
        # Parenthesized short phrase or sentence ending (like "(for eksempel" or "steg for steg?")
        w1 = _pick_word(cap_prob=0.2)
        w2 = _pick_word(cap_prob=0.1)
        style_p = rng.randrange(3)
        if style_p == 0:
            return f"({w1} {w2})"[:25]
        if style_p == 1:
            return f"({w1} {w2}"[:25]
        return f"{w1} {w2}{rng.choice(['?', '!', ':', ';'])}"[:25]

    if pattern in (7, 11):
        # Realistic table cells, numbers, Norwegian decimal commas (`94,5 %`), units, dates & code identifiers
        n = rng.randint(lo, hi)
        if rng.random() < 0.22:
            d_rep = str(rng.randint(1, 9))
            d_other = str(rng.randint(0, 9))
            n_cand = int(d_rep + d_rep + d_other) if rng.random() < 0.5 else int(d_other + d_rep + d_rep)
            if lo <= n_cand <= hi:
                n = n_cand
        sub_n = rng.randrange(5)
        d = rng.choice(dec_pool)
        if sub_n == 0:
            sep = "," if rng.random() < 0.50 else "."
            unit = rng.choice(["m", "s", "kg", "Hz", "V", "N", "%", "cm", "nm", "m/s", "kWh", "ms", "kr"])
            return f"{n}{sep}{d} {unit}"
        if sub_n == 1:
            w1 = _pick_word(0.0)[:8]
            w2 = _pick_word(0.0)[:7]
            if rng.random() < 0.55:
                return f"{w1}_{w2}"[:20]
            return f"{rng.choice(['ID', 'REF', 'NO', 'VER'])}-{n}"
        if sub_n == 2:
            mo = rng.randint(1, 12)
            dy = rng.randint(1, 28)
            if split == "train":
                yr = rng.randint(2015, 2024)
            elif split == "val":
                yr = 2025
            else:
                yr = 2026
            return f"{yr}-{mo:02d}-{dy:02d}"
        if sub_n == 3:
            w1 = _pick_word(0.75)
            if rng.random() < 0.45:
                return f"{w1[:12]}: {n}"
            return w1[:18]
        return f"{_pick_word(0.5)} {n}"[:24]

    if pattern == 8:
        # Inline numeric/algebraic expressions & brackets
        n1 = rng.randint(lo, hi)
        n2 = rng.randint(1, 9)
        op = rng.choice(["+", "-", "=", "/"])
        if rng.random() < 0.5:
            return f"({n1} {op} {n2})"
        return f"[{_pick_word(0.4)[:10]}, {n1}]"

    # Pattern 9: Random mixed-case alphanumeric + Norwegian characters ensuring uniform glyph coverage
    alpha = "ABCDEFGHIJKLMNOPQRSTUVWXYZÆØÅabcdefghijklmnopqrstuvwxyzæøå0123456789"
    length = rng.randint(6, 15)
    raw = "".join(rng.choice(alpha) for _ in range(length))
    if rng.random() < 0.4:
        mid = length // 2
        raw = raw[:mid] + " " + raw[mid:]
    return raw


_COPY_ICON_VARIANTS = (
    "sheets_br",
    "sheets_tr",
    "sheets_lines",
    "clipboard",
    "clipboard_lines",
    "clipboard_sheet",
)
_CHECKBOX_EMPTY_VARIANTS = ("empty", "rounded")
_CHECKBOX_CHECKED_VARIANTS = ("check", "filled_check", "cross")
_RICH_INLINE_GREEK = (
    "α", "β", "γ", "δ", "ε", "ϵ", "ζ", "η", "θ", "λ", "μ", "ν", "ξ",
    "π", "ρ", "σ", "τ", "φ", "ϕ", "χ", "ψ", "ω", "Δ", "Θ", "Λ", "Π", "Σ", "Φ", "Ψ", "Ω",
)


def _make_random_copy_icon(rng: random.Random) -> CopyIcon:
    return CopyIcon(
        variant=rng.choice(_COPY_ICON_VARIANTS),
        with_button=(rng.random() < 0.35),
        stroke_scale=rng.uniform(0.80, 1.32),
        shade=rng.randint(155, 255),
    )


def _make_random_checkbox(rng: random.Random, checked: Optional[bool] = None) -> Checkbox:
    is_chk = (rng.random() < 0.50) if checked is None else checked
    var = rng.choice(_CHECKBOX_CHECKED_VARIANTS if is_chk else _CHECKBOX_EMPTY_VARIANTS)
    return Checkbox(checked=is_chk, variant=var, stroke_scale=rng.uniform(0.85, 1.25))


def _build_inline_math_prose_node(split: str, rng: random.Random) -> MathNode:
    """Build realistic mixed-font prose + inline KaTeX math + Greek + checkboxes + web `[COPY]` icons."""
    words = _SPLIT_WORDS[split]
    w1 = words[rng.randrange(len(words))]
    w2 = words[rng.randrange(len(words))]
    m1 = rng.choice(["A", "B", "C", "M", "P", "Q"])
    m2 = rng.choice(["B", "A", "C", "M", "N"])
    if m2 == m1:
        m2 = "B" if m1 != "B" else "A"
    g = rng.choice(_RICH_INLINE_GREEK)
    g2 = rng.choice(_RICH_INLINE_GREEK)
    kf = "KaTeX"
    mf: Optional[str] = kf if rng.random() < 0.72 else None
    kind = rng.randrange(24)

    if kind == 0:
        conj = rng.choice(["og", "eller", "med"])
        dot = Sym("·", latex=r"\cdot", force_font=kf, force_italic=False)
        return Seq(
            (
                Sym(m1, force_font=kf, force_italic=True),
                dot,
                Sym(m2, force_font=kf, force_italic=True),
                Sym(conj),
                Sym(m2, force_font=kf, force_italic=True),
                dot,
                Sym(m1, force_font=kf, force_italic=True),
            ),
            spacing_ratio=0.14,
        )
    if kind == 1:
        tail = rng.choice(["og den", "og", "for", "er"])
        det_node = Seq(
            (
                Sym("det", latex=r"\det", force_font=kf, force_italic=False),
                Sym("(", force_font=kf, force_italic=False),
                Sym(m1, force_font=kf, force_italic=True),
                Sym(")", force_font=kf, force_italic=False),
            ),
            spacing_ratio=0.02,
            latex_sep="",
        )
        return Seq((det_node, Sym(tail)), spacing_ratio=0.18)
    if kind == 2:
        exp = rng.choice(["-1", "T", "2"])
        exp_disp = "−1" if exp == "-1" else exp
        mat_pow = Script(
            Sym(m1, force_font=kf, force_italic=True),
            sup=Sym(exp_disp, latex=exp, force_font=kf, force_italic=(exp == "T")),
        )
        punct = rng.choice([".", ",", ""])
        lead = f"{w1} {w2}" if len(w1) + len(w2) <= 15 else w1
        return Seq((Sym(lead), mat_pow), spacing_ratio=0.15) if not punct else Seq(
            (Sym(lead), Seq((mat_pow, Sym(punct)), spacing_ratio=0.02, latex_sep="")), spacing_ratio=0.16
        )
    if kind == 3:
        conj = rng.choice(["og", "for", "av", "til", "med", "ved"])
        return Seq((Sym(w1[:11]), Sym(g, force_font=mf, force_italic=(mf == kf)), Sym(conj), Sym(w2[:10])), spacing_ratio=0.16)
    if kind == 4:
        marker_type = rng.randrange(4)
        if marker_type == 0:
            marker = f"{rng.randint(1, 12)}."
        elif marker_type == 1:
            marker = f"{rng.choice(['a', 'b', 'c', 'd', 'e'])})"
        elif marker_type == 2:
            marker = f"({rng.randint(1, 9)})"
        else:
            marker = f"{rng.choice(['i', 'ii', 'iii', 'iv'])}."
        if rng.random() < 0.30:
            return Sym(marker)
        cap = w1[0].upper() + w1[1:]
        if rng.random() < 0.45 and len(cap) + len(w2) <= 16:
            return Sym(f"{marker} {cap} {w2}")
        return Sym(f"{marker} {cap}")
    if kind == 5:
        bullet = rng.choice(["•", "•", "•", "-", "*"])
        if rng.random() < 0.25:
            return Sym(bullet)
        cap = w1[0].upper() + w1[1:]
        if rng.random() < 0.50 and len(cap) + len(w2) <= 17:
            return Sym(f"{bullet} {cap} {w2}")
        return Sym(f"{bullet} {cap}")
    if kind == 6:
        d1 = rng.choice(["2", "3", "4", "n"])
        d2 = rng.choice(["2", "3", "4", "m"])
        return Sym(f"{w1} ({d1}×{d2})")
    if kind == 7:
        v = rng.choice(["t", "t", "x", "x", "y", "s", "u", "θ"])
        lo = rng.choice(["0", "0", "1", "-1", "a", "2"])
        hi = rng.choice(["π", "π", "2π", "1", "2", "3", "4", "b", "n", "∞"])
        conj = rng.choice(["til", "til", "og", "mot"])
        punct = rng.choice([":", ":", ".", ",", ""])
        lead = rng.choice(["", "", "fra", "for", "mellom"])
        lo_disp = f"−{lo[1:]}" if lo.startswith("-") else lo
        lo_node = Sym(lo_disp, latex=lo, force_font=kf, force_italic=lo.isalpha())
        if hi == "2π":
            hi_node: MathNode = Seq(
                (Sym("2", force_font=kf, force_italic=False), Sym("π", force_font=kf, force_italic=True)),
                spacing_ratio=0.02,
                latex_sep="",
            )
        elif hi == "∞":
            hi_node = Sym("∞", latex=r"\infty", force_font=kf, force_italic=False)
        else:
            hi_node = Sym(hi, force_font=kf, force_italic=(hi.isalpha() or hi in ("π", "α", "β")))
        eq1 = Seq(
            (Sym(v, force_font=kf, force_italic=True), Sym("=", force_font=kf, force_italic=False), lo_node),
            spacing_ratio=0.14,
        )
        eq2_core = Seq(
            (Sym(v, force_font=kf, force_italic=True), Sym("=", force_font=kf, force_italic=False), hi_node),
            spacing_ratio=0.14,
        )
        eq2: MathNode = (
            Seq((eq2_core, Sym(punct)), spacing_ratio=0.03, latex_sep="") if punct else eq2_core
        )
        if lead:
            return Seq((Sym(lead), eq1, Sym(conj), eq2), spacing_ratio=0.16)
        return Seq((eq1, Sym(conj), eq2), spacing_ratio=0.16)
    if kind == 8:
        sub_c = rng.randrange(3)
        if sub_c == 0:
            rel = rng.choice(["≥", "≤", "="])
            bound = rng.choice(["0", "1", "2"])
            p1 = Seq((Sym("x", force_font=kf, force_italic=True), Sym(rel, force_font=kf, force_italic=False), Sym(bound, force_font=kf, force_italic=False)), spacing_ratio=0.12)
            p2 = Seq((Sym("y", force_font=kf, force_italic=True), Sym(rel, force_font=kf, force_italic=False), Sym(bound, force_font=kf, force_italic=False)), spacing_ratio=0.12)
            p1c = Seq((p1, Sym(",", force_font=kf, force_italic=False)), spacing_ratio=0.02, latex_sep="")
            if rng.random() < 0.55:
                p2c = Seq((p2, Sym(",", force_font=kf, force_italic=False)), spacing_ratio=0.02, latex_sep="")
                p3 = Seq((Sym("z", force_font=kf, force_italic=True), Sym(rel, force_font=kf, force_italic=False), Sym(bound, force_font=kf, force_italic=False)), spacing_ratio=0.12)
                return Seq((p1c, p2c, p3), spacing_ratio=0.18)
            return Seq((p1c, p2), spacing_ratio=0.18)
        if sub_c == 1:
            sym_v = rng.choice(["R", "r", "k", "n", "t", "x", g])
            val = rng.choice(["1", "2", "3", "4", "π", "0"])
            eq_n = Seq(
                (Sym(sym_v, force_font=mf, force_italic=(mf == kf)), Sym("=", force_font=mf, force_italic=False), Sym(val, force_font=mf, force_italic=(val == "π" and mf == kf))),
                spacing_ratio=0.14,
            )
            return Seq((Sym(w1[:10]), eq_n, Sym(rng.choice(["og", "for", "i", "med"]))), spacing_ratio=0.16)
        v1, v2 = rng.choice([("x", "y"), ("y", "z"), ("x", "z")])
        rhs = str(rng.randint(1, 9))
        eq_p = Seq(
            (Sym(v1, force_font=kf, force_italic=True), Sym("+", force_font=kf, force_italic=False), Sym(v2, force_font=kf, force_italic=True), Sym("=", force_font=kf, force_italic=False), Sym(rhs, force_font=kf, force_italic=False)),
            spacing_ratio=0.12,
        )
        return Seq((Sym(rng.choice(["planet", "linjen", "der", "for"])), eq_p), spacing_ratio=0.16)
    if kind == 9:
        v = rng.choice(["t", "x", "s", "y", "θ"])
        fn = rng.choice(["A", "B", "M", "F", "f", "g", "φ", "ψ"])
        fn_call = Seq(
            (Sym(fn, force_font=mf, force_italic=(mf == kf)), Sym("(", force_font=mf, force_italic=False), Sym(v, force_font=mf, force_italic=(mf == kf)), Sym(")", force_font=mf, force_italic=False)),
            spacing_ratio=0.02,
            latex_sep="",
        )
        return Seq((Sym(w1[:11]), fn_call, Sym(rng.choice(["for", "og", "på", "ved"]))), spacing_ratio=0.16)
    if kind == 10:
        c1 = rng.choice(["", "2", "3", "4", "5"])
        c2 = rng.choice(["", "2", "3", "4"])
        op = _minus_sym(rng) if rng.random() < 0.55 else Sym("+", force_font=kf, force_italic=False)
        t1 = Seq((Sym(c1, force_font=kf, force_italic=False), Sym(m1, force_font=kf, force_italic=True)), spacing_ratio=0.02, latex_sep="") if c1 else Sym(m1, force_font=kf, force_italic=True)
        t2 = Seq((Sym(c2, force_font=kf, force_italic=False), Sym(m2, force_font=kf, force_italic=True)), spacing_ratio=0.02, latex_sep="") if c2 else Sym(m2, force_font=kf, force_italic=True)
        return Seq((t1, op, t2), spacing_ratio=0.14)
    if kind in (11, 12):
        # Rich mixed prose + Greek equations / relations / physics values
        sub_g = rng.randrange(4)
        if sub_g == 0:
            val = rng.choice(["0", "1", "2", "45°", "90°", "0.05", "3.14", "π"])
            eq_g = Seq(
                (Sym(g, force_font=mf, force_italic=(mf == kf)), Sym("=", force_font=mf, force_italic=False), Sym(val, force_font=mf, force_italic=(val == "π" and mf == kf))),
                spacing_ratio=0.12,
            )
            return Seq((Sym(w1[:11]), eq_g), spacing_ratio=0.16)
        if sub_g == 1:
            op = rng.choice(["+", "-", "·"])
            op_node = Sym("·", latex=r"\cdot", force_font=mf, force_italic=False) if op == "·" else (_minus_sym(rng) if op == "-" else Sym("+", force_font=mf, force_italic=False))
            rhs = rng.choice(["π", "0", "1", "2π", g2])
            eq_g = Seq(
                (Sym(g, force_font=mf, force_italic=(mf == kf)), op_node, Sym(g2, force_font=mf, force_italic=(mf == kf)), Sym("=", force_font=mf, force_italic=False), Sym(rhs, force_font=mf, force_italic=(rhs in _RICH_INLINE_GREEK and mf == kf))),
                spacing_ratio=0.10,
            )
            return Seq((Sym(rng.choice(["der", "når", "gitt", "hvis", w1[:8]])), eq_g), spacing_ratio=0.16)
        if sub_g == 2:
            return Seq(
                (Sym(w1[:9]), Sym(g, force_font=mf, force_italic=(mf == kf)), Sym(rng.choice(["og", "til", "med"])), Sym(g2, force_font=mf, force_italic=(mf == kf))),
                spacing_ratio=0.15,
            )
        if rng.random() < 0.5:
            p1 = Seq((Sym(g, force_font=mf, force_italic=(mf == kf)), Sym(rng.choice(["≥", "≤", "≠", "≈"]), force_font=mf, force_italic=False), Sym("0", force_font=mf, force_italic=False)), spacing_ratio=0.10)
            return Seq((Sym(rng.choice(["for", "når", "hvis", w1[:8]])), p1, Sym(w2[:8])), spacing_ratio=0.15)
        dx_n = Seq((Sym("Δ", force_font=mf, force_italic=False), Sym(rng.choice(["x", "t", "y", g]), force_font=mf, force_italic=(mf == kf))), spacing_ratio=0.02, latex_sep="")
        return Seq((dx_n, Sym("→", latex=r"\to", force_font=mf, force_italic=False), Sym("0", force_font=mf, force_italic=False), Sym(rng.choice(["gir", "for", w1[:8]]))), spacing_ratio=0.14)
    if kind in (13, 14):
        # Mixed prose + inline subscripts & superscripts (`punktet x_{0} = 2`, `e^{-λt}`, `leddet a_{n}`, `i R^{3}`)
        sub_s = rng.randrange(4)
        if sub_s == 0:
            base = rng.choice(["x", "v", "t", "a", "p", "α", "λ", "ψ", "σ"])
            sub_v = rng.choice(["0", "1", "2", "n", "k", "i", "m"])
            sc = Script(Sym(base, force_font=mf, force_italic=(mf == kf)), sub=Sym(sub_v, force_font=mf, force_italic=(sub_v.isalpha() and mf == kf)))
            return Seq((Sym(w1[:10]), sc, Sym(rng.choice(["og", "er", "for", w2[:8]]))), spacing_ratio=0.15)
        if sub_s == 1:
            gv = rng.choice(["λ", "α", "ω", "2", "3"])
            tv = rng.choice(["t", "x"])
            neg = rng.random() < 0.55
            sup_items = (_minus_sym(rng), Sym(gv, force_font=kf, force_italic=(gv in _RICH_INLINE_GREEK)), Sym(tv, force_font=kf, force_italic=True)) if neg else (Sym(gv, force_font=kf, force_italic=(gv in _RICH_INLINE_GREEK)), Sym(tv, force_font=kf, force_italic=True))
            exp_n = Script(Sym("e", force_font=kf, force_italic=True), sup=Seq(sup_items, spacing_ratio=0.02, latex_sep=""))
            return Seq((Sym(w1[:11]), exp_n, Sym(rng.choice(["for", "ved", "når"]))), spacing_ratio=0.15)
        if sub_s == 2:
            base = rng.choice(["x", "y", "t", "R", "c", "r", g])
            pw = rng.choice(["2", "3", "n", "-1"])
            pw_disp = "−1" if pw == "-1" else pw
            sc = Script(Sym(base, force_font=mf, force_italic=(mf == kf)), sup=Sym(pw_disp, latex=pw, force_font=mf, force_italic=(pw == "n" and mf == kf)))
            return Seq((Sym(w1[:10]), sc, Sym(rng.choice(["og", "i", "med", w2[:8]]))), spacing_ratio=0.15)
        lhs = Script(Sym(rng.choice(["x", "λ", "α", "a", "k"]), force_font=kf, force_italic=True), sub=Sym(rng.choice(["0", "1", "2", "n"]), force_font=kf, force_italic=False))
        rhs = Sym(rng.choice(["0", "1", "2", "π", g]), force_font=kf, force_italic=False)
        return Seq((Sym(w1[:9]), lhs, Sym("=", force_font=kf, force_italic=False), rhs), spacing_ratio=0.14)
    if kind == 15:
        # Mixed prose + inline fraction or partial derivative
        sub_f = rng.randrange(3)
        if sub_f == 0:
            fr = Frac(Sym(rng.choice(["1", "2", "3", g]), force_font=kf, force_italic=False), Sym(rng.choice(["2", "3", "4", "π", "n"]), force_font=kf, force_italic=False))
            return Seq((Sym(w1[:10]), fr, Sym(rng.choice(["og", "av", "for", w2[:7]]))), spacing_ratio=0.16)
        if sub_f == 1:
            v1, v2 = rng.choice([("y", "x"), ("f", "x"), ("u", "t"), ("s", "t")])
            fr = Frac(Sym(f"d{v1}", force_font=kf, force_italic=True), Sym(f"d{v2}", force_font=kf, force_italic=True))
            return Seq((Sym(rng.choice(["der", "gitt", "finn", w1[:8]])), fr), spacing_ratio=0.16)
        fr = Frac(
            Seq((Sym("∂", latex=r"\partial", force_font=kf, force_italic=False), Sym(rng.choice(["f", "u", "φ"]), force_font=kf, force_italic=True)), spacing_ratio=0.04),
            Seq((Sym("∂", latex=r"\partial", force_font=kf, force_italic=False), Sym(rng.choice(["x", "y", "t"]), force_font=kf, force_italic=True)), spacing_ratio=0.04),
        )
        return Seq((Sym(w1[:9]), fr), spacing_ratio=0.16)
    if kind == 16:
        # Mixed prose + inline square root, trig, or log
        sub_r = rng.randrange(3)
        if sub_r == 0:
            rad = Sym(rng.choice(["2", "3", "x", "n", "π"]), force_font=kf, force_italic=False)
            return Seq((Sym(w1[:10]), Sqrt(rad), Sym(rng.choice(["og", "for", w2[:7]]))), spacing_ratio=0.15)
        if sub_r == 1:
            disp, ltx = rng.choice((("sin", r"\sin"), ("cos", r"\cos"), ("tan", r"\tan"), ("ln", r"\ln")))
            arg = rng.choice(["θ", "α", "φ", "ω", "x", "t"])
            call = Seq((Sym(disp, latex=ltx, force_font=kf, force_italic=False), Sym("(", force_font=kf, force_italic=False), Sym(arg, force_font=kf, force_italic=True), Sym(")", force_font=kf, force_italic=False)), spacing_ratio=0.02, latex_sep="")
            return Seq((Sym(w1[:10]), call, Sym(rng.choice(["og", "for", "ved"]))), spacing_ratio=0.15)
        rad2 = Seq((Script(Sym("x", force_font=kf, force_italic=True), sup=Sym("2", force_font=kf, force_italic=False)), Sym("+", force_font=kf, force_italic=False), Script(Sym("y", force_font=kf, force_italic=True), sup=Sym("2", force_font=kf, force_italic=False))), spacing_ratio=0.10)
        return Seq((Sym(w1[:8]), Sqrt(rad2)), spacing_ratio=0.15)
    if kind == 17:
        # Mixed prose + inline vector / nabla / hat
        sub_v = rng.randrange(3)
        if sub_v == 0:
            vf = Vector(Sym(rng.choice(["F", "E", "B", "v", "u", "r"]), force_font=kf, force_italic=True), "vec")
            return Seq((Sym(w1[:10]), vf, Sym(rng.choice(["langs", "på", "og", "ved"])), Sym(rng.choice(["C", "S", "V", w2[:6]]))), spacing_ratio=0.15)
        if sub_v == 1:
            hn = Vector(Sym(rng.choice(["n", "i", "j", "k", "u"]), force_font=kf, force_italic=True), "hat")
            return Seq((Sym(w1[:10]), hn, Sym(rng.choice(["og", "på", "for"])), Sym(w2[:7])), spacing_ratio=0.15)
        nab = Seq((Sym("∇", latex=r"\nabla", force_font=kf, force_italic=False), Sym(rng.choice(["f", "φ", "ψ", "T"]), force_font=kf, force_italic=True)), spacing_ratio=0.08)
        return Seq((Sym(w1[:10]), nab, Sym(rng.choice(["i", "ved", "for"]))), spacing_ratio=0.15)
    if kind == 18:
        # Mixed prose + inline set theory / relations / integral / sum
        sub_q = rng.randrange(4)
        if sub_q == 0:
            x = rng.choice(["x", "y", "n", "k", g])
            s = rng.choice(["R", "N", "Z", "A", "S", "Ω"])
            return Seq((Sym(rng.choice(["for alle", "der", "hvis", w1[:8]])), Sym(x, force_font=mf, force_italic=(mf == kf)), Sym("∈", force_font=mf, force_italic=False), Sym(s, force_font=mf, force_italic=False)), spacing_ratio=0.14)
        if sub_q == 1:
            x = rng.choice(["n", "x", "t", "k"])
            return Seq((Sym(rng.choice(["når", "for", "grense", w1[:8]])), Sym(x, force_font=kf, force_italic=True), Sym("→", latex=r"\to", force_font=kf, force_italic=False), Sym("∞", latex=r"\infty", force_font=kf, force_italic=False)), spacing_ratio=0.14)
        if sub_q == 2:
            rel = rng.choice(["≤", "≥", "≠", "≈", "⊂", "⊆"])
            return Seq((Sym(w1[:9]), Sym(rng.choice(["x", "a", "A", g]), force_font=mf, force_italic=(mf == kf)), Sym(rel, force_font=mf, force_italic=False), Sym(rng.choice(["b", "B", "0", "1", g2]), force_font=mf, force_italic=False)), spacing_ratio=0.14)
        if rng.random() < 0.5:
            ig = Integral("int", body=Seq((Sym("f(x)", force_font=kf, force_italic=True), Sym("dx", force_font=kf, force_italic=True)), spacing_ratio=0.12))
            return Seq((Sym(rng.choice(["beregn", "finn", "løs", w1[:8]])), ig), spacing_ratio=0.16)
        sm = BigOp("sum", lower=Sym("i=1"), upper=Sym("n"), body=Script(Sym(rng.choice(["a", "x", g]), force_font=kf, force_italic=True), sub=Sym("i", force_font=kf, force_italic=True)))
        return Seq((Sym(rng.choice(["sum", "rekke", "beregn", w1[:8]])), sm), spacing_ratio=0.16)
    if kind in (19, 20):
        # Inline square checkbox / box ('rute') -> ASCII `[ ]` / `[x]` with prose, Greek, or math!
        chk = _make_random_checkbox(rng)
        cap = w1[0].upper() + w1[1:]
        sub_cb = rng.randrange(4)
        if sub_cb == 0:
            return Seq((chk, Sym(f"{cap} {w2}"[:20])), spacing_ratio=0.22)
        if sub_cb == 1:
            return Seq((chk, Sym(cap[:14])), spacing_ratio=0.22)
        if sub_cb == 2:
            return Seq((chk, Sym(cap[:11]), Sym(g, force_font=mf, force_italic=(mf == kf))), spacing_ratio=0.18)
        eq_cb = Seq((Script(Sym(rng.choice(["x", "t", "y"]), force_font=kf, force_italic=True), sup=Sym("2", force_font=kf, force_italic=False)), Sym("=", force_font=kf, force_italic=False), Sym(str(rng.randint(0, 9)), force_font=kf, force_italic=False)), spacing_ratio=0.10)
        return Seq((chk, Sym(cap[:8]), eq_cb), spacing_ratio=0.16)

    # Variants 21, 22, 23: Web Copy-Paste Icons (`CopyIcon`) -> `[COPY]` across all 6 authentic web styles!
    c_icon = _make_random_copy_icon(rng)
    sub_cp = rng.randrange(5)
    cap = w1[0].upper() + w1[1:]
    if sub_cp == 0:
        lbl = rng.choice(["Copy", "Kopier", "Copy code", "Kopier kode", cap[:12], f"{cap[:10]} {w2[:8]}"])
        return Seq((c_icon, Sym(lbl)), spacing_ratio=0.20)
    if sub_cp == 1:
        lang = rng.choice(["python", "bash", "json", "sql", "LaTeX", "html", "css", "code", cap[:12]])
        return Seq((Sym(lang), c_icon), spacing_ratio=0.24)
    if sub_cp == 2:
        val = str(rng.randint(1, 99))
        eq_cp = Seq((Sym(rng.choice(["x", "y", "f", g]), force_font=mf, force_italic=(mf == kf)), Sym("=", force_font=mf, force_italic=False), Sym(val, force_font=mf, force_italic=False)), spacing_ratio=0.12)
        return Seq((eq_cp, c_icon), spacing_ratio=0.22)
    if sub_cp == 3:
        return Seq((Sym(f"{cap[:10]} {w2[:8]}"), c_icon), spacing_ratio=0.22)
    return Seq((c_icon, Sym(cap[:10]), Sym(g, force_font=mf, force_italic=(mf == kf))), spacing_ratio=0.18)


_CORE_TRAIN_LIST_MARKERS = frozenset({
    "1.", "2.", "3.", "4.", "5.", "•", "-", "*", "a)", "b)", "c)",
    "[COPY]", "[ ]", "[x]",
})
_CORE_TRAIN_LIST_SORTED = tuple(sorted(_CORE_TRAIN_LIST_MARKERS))


def generate_text_content(split: str, rng: random.Random, idx: int, max_attempts: int = 35) -> GeneratedContent:
    """Generate a split-disjoint Latin + Norwegian + lists + inline-math + Greek + checkbox + `[COPY]` sample."""
    # ~40% of text samples cover mixed prose + inline KaTeX math + Greek, lists, checkboxes `[ ]`/`[x]`, & web `[COPY]`
    if idx % 10 in (2, 5, 7, 9):
        # Guarantee standalone core list markers, checkboxes (`[ ]`, `[x]`), & web `[COPY]` icons appear in train ONLY
        # (preserves 0% cross-split target leakage while val/test evaluate them with unseen split-disjoint text!)
        if split == "train" and (idx % 20 in (2, 12)):
            slot = (idx // 10) % (len(_CORE_TRAIN_LIST_SORTED) + 4)
            if slot >= len(_CORE_TRAIN_LIST_SORTED):
                marker = ("[COPY]", "[COPY]", "[ ]", "[x]")[slot - len(_CORE_TRAIN_LIST_SORTED)]
            else:
                marker = _CORE_TRAIN_LIST_SORTED[slot]
            if marker == "[COPY]":
                node: MathNode = _make_random_copy_icon(rng)
            elif marker == "[ ]":
                node = _make_random_checkbox(rng, checked=False)
            elif marker == "[x]":
                node = _make_random_checkbox(rng, checked=True)
            else:
                node = Sym(marker)
            return GeneratedContent(target_text=marker, math_node=node, content_group=f"text:{marker}")

        for _ in range(max_attempts):
            node = _build_inline_math_prose_node(split, rng)
            ltx = node.to_latex()
            if ltx in _CORE_TRAIN_LIST_MARKERS:
                if split == "train":
                    return GeneratedContent(target_text=ltx, math_node=node, content_group=f"text:{ltx}")
                continue
            if _split_matches_hash(f"text_full:{ltx}", split):
                return GeneratedContent(target_text=ltx, math_node=node, content_group=f"text:{ltx}")

    chosen = ""
    for _ in range(max_attempts):
        cand = _build_raw_text_candidate(split, rng, idx)
        if _split_matches_hash(f"text_full:{cand}", split):
            chosen = cand
            break
    if not chosen:
        # Deterministic split-tagged fallback guaranteeing zero overlap across splits
        lo, hi = _SPLIT_NUM_OFFSET[split]
        chosen = f"{_make_pseudo_word(rng, 2, 3)} {rng.randint(lo, hi)}"
    return GeneratedContent(target_text=chosen, math_node=None, content_group=f"text:{chosen}")


# ---------------------------------------------------------------------------
# Complete Greek Symbols Corpus (ALL 55 Greek Symbols + Subscripts/Expressions)
# ---------------------------------------------------------------------------

_GREEK_HOMOGLYPH_MAP: Dict[str, str] = dict(GREEK_UPPER_HOMOGLYPHS)
# Full subscript/superscript inventories shared across splits; whole Greek expressions are
# hash-partitioned (70/15/15) so every digit/index/sign is learned in train with zero expression leakage!
_GREEK_ALL_SUBS: Tuple[str, ...] = (
    "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "i", "j", "k", "m", "n", "p", "q",
)
_GREEK_ALL_SUPS: Tuple[str, ...] = (
    "2", "3", "4", "5", "n", "k", "m", "p", "+", "-", "*",
)


def _build_greek_candidate(sym: str, mode: int, rng: random.Random) -> GeneratedContent:
    if sym in _GREEK_HOMOGLYPH_MAP:
        partner = _GREEK_HOMOGLYPH_MAP[sym]
        if mode == 0:
            text = f"{sym}{partner}"
            return GeneratedContent(target_text=text, math_node=None, content_group=f"greek:{text}")
        if mode == 1:
            g2 = rng.choice(GREEK_LOWER)
            text = f"{sym}{partner} + {g2}"
            return GeneratedContent(target_text=text, math_node=None, content_group=f"greek:{text}")
        if mode == 2:
            sub = rng.choice(_GREEK_ALL_SUBS)
            node = Seq((Sym(f"{sym}{partner}"), Sym("="), Script(Sym(partner), sub=Sym(sub))))
            return GeneratedContent(target_text=node.to_latex(), math_node=node, content_group=f"greek:{node.to_latex()}")
        if mode == 3:
            g2 = rng.choice(GREEK_UPPER_DISTINCT)
            text = f"{g2}({sym}{partner})"
            return GeneratedContent(target_text=text, math_node=None, content_group=f"greek:{text}")
        sub = rng.choice(_GREEK_ALL_SUBS)
        sup = rng.choice(_GREEK_ALL_SUPS)
        node = Seq((Sym(sym), Script(Sym(partner), sub=Sym(sub), sup=Sym(sup))))
        return GeneratedContent(target_text=node.to_latex(), math_node=node, content_group=f"greek:{node.to_latex()}")

    if mode == 0:
        if rng.random() < 0.35:
            text = sym
        else:
            g2 = rng.choice(GREEK_LOWER)
            text = f"{sym}, {g2}"
        return GeneratedContent(target_text=text, math_node=None, content_group=f"greek:{text}")
    if mode == 1:
        g2 = rng.choice(GREEK_LOWER)
        g3 = rng.choice(GREEK_UPPER_DISTINCT + GREEK_MATH_VARIANTS)
        text = f"{sym} {g2} {g3}"
        return GeneratedContent(target_text=text, math_node=None, content_group=f"greek:{text}")
    if mode == 2:
        sub = rng.choice(_GREEK_ALL_SUBS)
        node = Script(Sym(sym), sub=Sym(sub))
        return GeneratedContent(target_text=node.to_latex(), math_node=node, content_group=f"greek:{node.to_latex()}")
    if mode == 3:
        sup = rng.choice(_GREEK_ALL_SUPS)
        g2 = rng.choice(GREEK_LOWER)
        op = rng.choice(["+", "-", "=", "≈", "≤"])
        node = Seq((Script(Sym(sym), sup=Sym(sup)), Sym(op), Sym(g2)))
        return GeneratedContent(target_text=node.to_latex(), math_node=node, content_group=f"greek:{node.to_latex()}")

    g2 = rng.choice(GREEK_LOWER)
    sub = rng.choice(_GREEK_ALL_SUBS)
    node = Seq((Sym(f"{sym}({g2})"), Sym("="), Script(Sym(g2), sub=Sym(sub))))
    return GeneratedContent(target_text=node.to_latex(), math_node=node, content_group=f"greek:{node.to_latex()}")


def generate_greek_content(split: str, rng: random.Random, idx: int, max_attempts: int = 35) -> GeneratedContent:
    """Generate split-disjoint Greek symbol expressions covering ALL 55 Greek symbols systematically."""
    sym = ALL_GREEK_SYMBOLS[idx % len(ALL_GREEK_SYMBOLS)]
    mode = (idx // len(ALL_GREEK_SYMBOLS) + rng.randrange(5)) % 5

    # Single bare symbols (mode == 0) are allowed across splits to ensure standalone glyph recognition;
    # all multi-symbol / scripted Greek expressions are strictly hash-partitioned 70/15/15 (zero leakage!)
    if mode == 0 and sym not in _GREEK_HOMOGLYPH_MAP and rng.random() < 0.25:
        return GeneratedContent(target_text=sym, math_node=None, content_group=f"greek:{sym}")

    for _ in range(max_attempts):
        cand = _build_greek_candidate(sym, mode, rng)
        if len(cand.target_text) <= 2 and mode == 0:
            return cand
        if _split_matches_hash(f"greek_expr:{cand.target_text}", split):
            return cand

    # Fallback: try across modes with full hash check
    for alt_mode in (1, 2, 3, 4):
        for _ in range(15):
            cand = _build_greek_candidate(sym, alt_mode, rng)
            if _split_matches_hash(f"greek_expr:{cand.target_text}", split):
                return cand
    return _build_greek_candidate(sym, mode, rng)


# ---------------------------------------------------------------------------
# 2D Mathematical Expression Generators (6 Subcategories, Split-Disjoint)
# ---------------------------------------------------------------------------

_VARS = ("x", "x", "x", "y", "z", "t", "u", "v", "s", "r")
_POLY_VARS = ("x", "x", "x", "x", "s", "s", "t", "y", "u")
_GREEK_VARS = ("α", "β", "γ", "θ", "λ", "μ", "ω", "φ", "τ", "σ")
_COEFFS = ("2", "3", "4", "5", "6", "7", "8", "9", "a", "b", "c", "k", "n", "m")
_TRIG = (("sin", r"\sin"), ("cos", r"\cos"), ("tan", r"\tan"), ("exp", r"\exp"), ("ln", r"\ln"))


def _minus_sym(rng: random.Random) -> Sym:
    """Render either Unicode math minus '−' (KaTeX/LaTeX style) or '-' while normalizing LaTeX to '-'."""
    return Sym("−" if rng.random() < 0.65 else "-", latex="-")


def _var_sym(name: str, katex_mixed: bool) -> Sym:
    """Optionally italicize variable while leaving digits/operators upright (classic KaTeX/LaTeX look)."""
    return Sym(name, force_italic=True if katex_mixed else None)


def _num_sym(val: str, katex_mixed: bool) -> Sym:
    return Sym(val, force_italic=False if katex_mixed else None)


def _build_polynomial_expr(v: str, rng: random.Random, katex_mixed: bool) -> MathNode:
    """Build parenthesized polynomial like `(3x^{2} - 4x + 5)` matching real textbook/KaTeX tasks."""
    # Ensure dense exposure to visually confusable digits (3, 9, 4, 5, 8) and balanced + / -
    a = str(rng.choice([2, 3, 3, 4, 5, 6, 7, 8, 9]))
    b = str(rng.choice([2, 3, 4, 4, 5, 6, 7, 8, 9]))
    c = str(rng.choice([1, 2, 3, 4, 5, 5, 6, 7, 8, 9]))
    op1 = _minus_sym(rng) if rng.random() < 0.50 else Sym("+")
    op2 = _minus_sym(rng) if rng.random() < 0.45 else Sym("+")
    p_hi = rng.choice(["2", "2", "3"])

    term1 = Seq(
        (_num_sym(a, katex_mixed), Script(_var_sym(v, katex_mixed), sup=_num_sym(p_hi, katex_mixed))),
        spacing_ratio=0.02,
        latex_sep="",
    )
    # Include hard-contrast x vs s terms in ~25% of polynomials so the visual encoder separates italic x and s sharply
    v2 = ("s" if v == "x" else "x") if (v in ("x", "s") and rng.random() < 0.25) else v
    term2 = Seq(
        (_num_sym(b, katex_mixed), _var_sym(v2, katex_mixed)),
        spacing_ratio=0.02,
        latex_sep="",
    )
    term3 = _num_sym(c, katex_mixed)

    if rng.random() < 0.78:
        inner = Seq((term1, op1, term2, op2, term3), spacing_ratio=0.14)
    else:
        inner = Seq((term1, op1, term3), spacing_ratio=0.14)
    return Seq(
        (_num_sym("(", katex_mixed), inner, _num_sym(")", katex_mixed)),
        spacing_ratio=0.03,
        latex_sep="",
    )


def _fn_call_node(fn: str, var: str, katex_mixed: bool, upright_fn: bool = False, fn_latex: Optional[str] = None) -> MathNode:
    """Build crisp KaTeX-authentic function call like `A(t)`, `f(x)`, or `\\cos(t)`."""
    fn_sym = Sym(fn, latex=fn_latex, force_italic=False if (upright_fn or katex_mixed and upright_fn) else (True if katex_mixed else None))
    return Seq(
        (fn_sym, _num_sym("(", katex_mixed), _var_sym(var, katex_mixed), _num_sym(")", katex_mixed)),
        spacing_ratio=0.02,
        latex_sep="",
    )


def _build_limit_node(val: str, katex_mixed: bool) -> MathNode:
    if val == "∞":
        return Sym("∞", latex=r"\infty", force_italic=False if katex_mixed else None)
    if val == "-∞":
        return Sym("−∞", latex=r"-\infty", force_italic=False if katex_mixed else None)
    if val == "2π":
        return Seq((_num_sym("2", katex_mixed), Sym("π", force_italic=True if katex_mixed else None)), spacing_ratio=0.02, latex_sep="")
    if val.startswith("-") and val[1:].isdigit():
        return Sym(f"−{val[1:]}", latex=val, force_italic=False if katex_mixed else None)
    if val.isdigit():
        return _num_sym(val, katex_mixed)
    return Sym(val, force_italic=True if katex_mixed else None)


def _build_integral_node(rng: random.Random) -> MathNode:
    v = rng.choice(_POLY_VARS)
    c = rng.choice(_COEFFS)
    katex_mixed = rng.random() < 0.65
    variant = rng.randrange(14)

    if variant in (0, 1):
        # Indefinite parenthesized polynomial integral: \int (3x^{2} - 4x + 5) dx  (and s-contrast!)
        poly = _build_polynomial_expr(v, rng, katex_mixed=katex_mixed)
        diff = _var_sym(f"d{v}", katex_mixed)
        body = Seq((poly, diff), spacing_ratio=0.16)
        return Integral("int", body=body)
    if variant == 2:
        # Definite parenthesized polynomial integral: \int_{0}^{2} (3x^{2} - 4x + 5) dx
        lo = rng.choice(["0", "1", "-1", "a"])
        hi = rng.choice(["1", "2", "3", "b", "π"])
        poly = _build_polynomial_expr(v, rng, katex_mixed=katex_mixed)
        body = Seq((poly, _var_sym(f"d{v}", katex_mixed)), spacing_ratio=0.16)
        return Integral("int", lower=_build_limit_node(lo, katex_mixed), upper=_build_limit_node(hi, katex_mixed), body=body)
    if variant == 3:
        # Definite power integral: \int_{a}^{b} x^{n} dx
        lo = rng.choice(["0", "1", "a", "-1"])
        hi = rng.choice(["1", "2", "b", "π", "n"])
        p = rng.choice(["2", "3", "n", "k"])
        body = Seq((Script(_var_sym(v, katex_mixed), sup=_num_sym(p, katex_mixed) if p.isdigit() else _var_sym(p, katex_mixed)), _var_sym(f"d{v}", katex_mixed)))
        return Integral("int", lower=_build_limit_node(lo, katex_mixed), upper=_build_limit_node(hi, katex_mixed), body=body)
    if variant == 4:
        # Indefinite function integral: \int f(x) dx or \int A(t) dt
        fn = rng.choice(["f", "g", "h", "p", "A", "B", "M"])
        body = Seq((_fn_call_node(fn, v, katex_mixed), _var_sym(f"d{v}", katex_mixed)), spacing_ratio=0.16)
        return Integral("int", body=body)
    if variant == 5:
        # Trig / log definite integral: \int_{0}^{π} \sin(x) dx
        disp, ltx = rng.choice(_TRIG)
        lo = rng.choice(["0", "1", "a"])
        hi = rng.choice(["π", "2π", "b", "∞"])
        body = Seq((_fn_call_node(disp, v, katex_mixed, upright_fn=True, fn_latex=ltx), _var_sym(f"d{v}", katex_mixed)), spacing_ratio=0.14)
        return Integral("int", lower=_build_limit_node(lo, katex_mixed), upper=_build_limit_node(hi, katex_mixed), body=body)
    if variant == 6:
        # Gaussian / exponential integral: \int_{-\infty}^{\infty} e^{-x^{2}} dx
        exp_node = Script(_var_sym("e", katex_mixed), sup=Seq((_minus_sym(rng), Script(_var_sym(v, katex_mixed), sup=_num_sym("2", katex_mixed))), spacing_ratio=0.04, latex_sep=""))
        body = Seq((exp_node, _var_sym(f"d{v}", katex_mixed)))
        return Integral(
            "int",
            lower=_build_limit_node("-∞", katex_mixed),
            upper=_build_limit_node("∞", katex_mixed),
            body=body,
        )
    if variant == 7:
        # Closed line/contour integral (with circle): \oint_{C} f(z) dz, \oint_{\partial S} \vec{F} \cdot d\vec{r}
        below = rng.random() < 0.45
        comp = True if rng.random() < 0.45 else None
        if rng.random() < 0.40:
            surf = rng.choice(["S", "D", "Σ", "M"])
            lower_n: MathNode = Seq((Sym("∂", latex=r"\partial"), Sym(surf)), spacing_ratio=0.04, latex_sep=" ")
        else:
            lower_n = Sym(rng.choice(["C", "Γ", "γ", "L", "K"]))
        sub_c = rng.randrange(3)
        if sub_c == 0:
            body = Seq((Sym(f"{rng.choice(['f', 'g', 'h'])}({rng.choice(['z', 's', 'r'])})"), Sym(rng.choice(["dz", "ds"]))))
        elif sub_c == 1:
            vf = rng.choice(["F", "E", "B", "v", "A", "H"])
            dr = rng.choice(["r", "l", "s"])
            body = Seq((Vector(Sym(vf), "vec"), Sym("·", latex=r"\cdot"), Seq((Sym("d"), Vector(Sym(dr), "vec")), spacing_ratio=0.04, latex_sep="")))
        else:
            p, q = rng.choice([("P", "Q"), ("M", "N"), ("f", "g")])
            body = Seq((Sym("("), Sym(f"{p} dx"), Sym("+"), Sym(f"{q} dy"), Sym(")")), spacing_ratio=0.08)
        return Integral("oint", lower=lower_n, body=body, limits_below=below, composite=comp)
    if variant in (8, 9, 10):
        # Named definite matrix / function integral: e.g. `I = \int_{0}^{π} A(t) dt`, `J = \int_{a}^{b} f(x) dx`
        lhs = rng.choice(["I", "I", "I", "J", "V", "A", "K", "S"])
        fn = rng.choice(["A", "A", "B", "M", "F", "G", "f", "g", "h", "u"])
        tv = rng.choice(["t", "t", "x", "s", "u"])
        lo = rng.choice(["0", "0", "1", "-1", "a"])
        hi = rng.choice(["π", "π", "2π", "1", "2", "b", "n", "∞"])
        integ = Integral(
            "int",
            lower=_build_limit_node(lo, katex_mixed),
            upper=_build_limit_node(hi, katex_mixed),
            body=Seq((_fn_call_node(fn, tv, katex_mixed), _var_sym(f"d{tv}", katex_mixed)), spacing_ratio=0.16),
        )
        return Seq((_var_sym(lhs, katex_mixed), _num_sym("=", katex_mixed), integ), spacing_ratio=0.16)
    if variant == 11:
        # Unnamed definite matrix / function integral: `\int_{0}^{π} A(t) dt`, `\int_{a}^{b} M(s) ds`
        fn = rng.choice(["A", "B", "M", "F", "f", "g", "p"])
        tv = rng.choice(["t", "t", "x", "s", "u"])
        lo = rng.choice(["0", "1", "a", "-1"])
        hi = rng.choice(["π", "2π", "1", "2", "b", "∞"])
        return Integral(
            "int",
            lower=_build_limit_node(lo, katex_mixed),
            upper=_build_limit_node(hi, katex_mixed),
            body=Seq((_fn_call_node(fn, tv, katex_mixed), _var_sym(f"d{tv}", katex_mixed)), spacing_ratio=0.16),
        )
    if variant == 12:
        # Named definite trig / exponential / fraction integral: `I = \int_{0}^{π} \cos(t) dt`, `I = \int_{0}^{1} e^{3t} dt`
        lhs = rng.choice(["I", "I", "J", "K"])
        tv = rng.choice(["t", "x", "u"])
        lo = rng.choice(["0", "1", "a"])
        hi = rng.choice(["π", "1", "2", "b", "∞"])
        sub_k = rng.randrange(3)
        if sub_k == 0:
            disp, ltx = rng.choice(_TRIG)
            expr: MathNode = _fn_call_node(disp, tv, katex_mixed, upright_fn=True, fn_latex=ltx)
        elif sub_k == 1:
            k = rng.choice(["2", "3", "-2", ""])
            sup_n: MathNode = (
                Seq((_build_limit_node(k, katex_mixed), _var_sym(tv, katex_mixed)), spacing_ratio=0.02, latex_sep="")
                if k
                else _var_sym(tv, katex_mixed)
            )
            expr = Script(_var_sym("e", katex_mixed), sup=sup_n)
        else:
            m = str(rng.randint(1, 5))
            den = Seq((_var_sym(tv, katex_mixed), _num_sym("+", katex_mixed), _num_sym(m, katex_mixed)), spacing_ratio=0.06, latex_sep="")
            expr = Frac(_num_sym("1", katex_mixed), den)
        integ = Integral(
            "int",
            lower=_build_limit_node(lo, katex_mixed),
            upper=_build_limit_node(hi, katex_mixed),
            body=Seq((expr, _var_sym(f"d{tv}", katex_mixed)), spacing_ratio=0.16),
        )
        return Seq((_var_sym(lhs, katex_mixed), _num_sym("=", katex_mixed), integ), spacing_ratio=0.16)

    # Integral of a fraction: \int_{1}^{n} \frac{1}{x} dx or \int_{0}^{2} \frac{1}{t+1} dt
    lo = rng.choice(["1", "a", "0"])
    hi = rng.choice(["b", "n", "π", c])
    if rng.random() < 0.5:
        den_f: MathNode = Seq((_var_sym(v, katex_mixed), _num_sym("+", katex_mixed), _num_sym(str(rng.randint(1, 4)), katex_mixed)), spacing_ratio=0.06, latex_sep="")
    else:
        den_f = _var_sym(v, katex_mixed)
    body = Seq((Frac(_num_sym("1", katex_mixed), den_f), _var_sym(f"d{v}", katex_mixed)))
    return Integral("int", lower=_build_limit_node(lo, katex_mixed), upper=_build_limit_node(hi, katex_mixed), body=body)


def _build_double_integral_node(rng: random.Random) -> MathNode:
    """Build multiple integrals: double (∬), triple (∭), quadruple (⨌), n-fold (∫⋯∫),
    iterated 2D/3D integrals, and closed surface/volume integrals with circle (∯, ∰)."""
    variant = rng.randrange(11)
    dom = rng.choice(["D", "R", "S", "Ω", "G", "Σ"])
    vol = rng.choice(["V", "E", "Ω", "B", "W", "U"])
    fn = rng.choice(["f", "g", "h", "u", "φ", "ρ", "σ"])
    katex_mixed = rng.random() < 0.45
    below = rng.random() < 0.45
    comp = True if rng.random() < 0.50 else None

    if variant == 0:
        body = Seq((Sym(f"{fn}(x,y)"), _var_sym("dx", katex_mixed), _var_sym("dy", katex_mixed)))
        return Integral("iint", lower=Sym(dom), body=body, limits_below=below, composite=comp)
    if variant == 1:
        a = rng.choice(["2", "3", "n"])
        b = rng.choice(["2", "3", "m"])
        body = Seq((Script(_var_sym("x", katex_mixed), sup=Sym(a)), Script(_var_sym("y", katex_mixed), sup=Sym(b)), Sym("dA")))
        return Integral("iint", lower=Sym(dom), body=body, limits_below=below, composite=comp)
    if variant == 2:
        a = str(rng.randint(2, 9))
        b = str(rng.randint(2, 9))
        op = _minus_sym(rng) if rng.random() < 0.5 else Sym("+")
        inner = Seq((Sym(f"{a}x"), op, Sym(f"{b}y")), spacing_ratio=0.12)
        paren = Seq((Sym("("), inner, Sym(")")), spacing_ratio=0.03, latex_sep="")
        body = Seq((paren, _var_sym("dx", katex_mixed), _var_sym("dy", katex_mixed)))
        return Integral("iint", lower=Sym(dom), body=body, limits_below=below, composite=comp)
    if variant == 3:
        lo1, hi1 = rng.choice([("0", "1"), ("a", "b"), ("0", "2"), ("-1", "1")])
        lo2, hi2 = rng.choice([("0", "x"), ("c", "d"), ("0", "1"), ("0", "y")])
        inner_int = Integral(
            "int",
            lower=Sym(lo2),
            upper=Sym(hi2),
            body=Seq((Sym(f"{fn}(x,y)"), Sym("dy"), Sym("dx"))),
        )
        return Integral("int", lower=Sym(lo1), upper=Sym(hi1), body=inner_int)
    if variant == 4:
        # Open surface flux integral: \iint_{S} \vec{F} \cdot d\vec{S}
        vec_f = rng.choice(["F", "E", "B", "v", "A", "H"])
        ds_var = rng.choice(["S", "A"])
        body = Seq((Vector(Sym(vec_f), "vec"), Sym("·", latex=r"\cdot"), Seq((Sym("d"), Vector(Sym(ds_var), "vec")), spacing_ratio=0.04, latex_sep="")))
        return Integral("iint", lower=Sym(dom), body=body, limits_below=below, composite=comp)
    if variant in (5, 6):
        # Triple integral (\iiint): volume, Cartesian dx dy dz, or iterated triple
        sub_t = rng.randrange(3)
        if sub_t == 0:
            dens = rng.choice([f"{fn}(x,y,z)", "ρ(x,y,z)", "ρ", "σ", f"{rng.randint(2,9)}xyz"])
            diff = rng.choice(["dV", "dx dy dz"])
            body = Seq((Sym(dens), Sym(diff)))
            return Integral("iiint", lower=Sym(vol), body=body, limits_below=below, composite=comp)
        if sub_t == 1:
            # Triple integral with spherical/cylindrical factor (r^{2}\sin\theta or r)
            body = Seq((Sym(fn), Sym("r"), Sym("dr"), Sym("dθ"), Sym("dz")))
            return Integral("iiint", lower=Sym(vol), body=body, limits_below=below, composite=comp)
        # Iterated triple integral: \int_{0}^{1} \int_{0}^{1} \int_{0}^{1} f dV
        b1 = rng.choice(["1", "2", "a", "b"])
        b2 = rng.choice(["1", "x", "c", "2"])
        b3 = rng.choice(["1", "y", "z", "d"])
        i3 = Integral("int", lower=Sym("0"), upper=Sym(b3), body=Seq((Sym(fn), Sym("dz"), Sym("dy"), Sym("dx"))))
        i2 = Integral("int", lower=Sym("0"), upper=Sym(b2), body=i3)
        return Integral("int", lower=Sym("0"), upper=Sym(b1), body=i2)
    if variant in (7, 8):
        # Quadruple ("firetrippel") integral (\iiiint) and n-fold integral (\idotsint)
        if variant == 7:
            sub_q = rng.randrange(3)
            if sub_q == 0:
                body = Seq((Sym(f"{fn}(x,y,z,t)"), Sym("dx"), Sym("dy"), Sym("dz"), Sym("dt")))
            elif sub_q == 1:
                body = Seq((Sym(fn), Seq((Script(Sym("d"), sup=Sym("4")), Sym("x")), spacing_ratio=0.02, latex_sep="")))
            else:
                body = Seq((Sym(f"{fn}(x,y,z,w)"), Sym("dV"), Sym("dt")))
            return Integral("iiiint", lower=Sym(vol), body=body, limits_below=below, composite=comp)
        # General n-fold integral (\idotsint)
        body = Seq((Sym(f"{fn}(x)"), Sym(rng.choice(["dx", "dV", "dμ"]))))
        return Integral("idotsint", lower=Sym(vol), body=body, limits_below=below, composite=True)
    if variant == 9:
        # Closed double / surface integral with circle around (\oiint)
        vec_f = rng.choice(["F", "E", "B", "v", "A", "H", "J"])
        if rng.random() < 0.45:
            lower_s: MathNode = Seq((Sym("∂", latex=r"\partial"), Sym(vol)), spacing_ratio=0.04, latex_sep=" ")
        else:
            lower_s = Sym(dom)
        if rng.random() < 0.55:
            ds_node: MathNode = Seq((Sym("d"), Vector(Sym(rng.choice(["S", "A"])), "vec")), spacing_ratio=0.04, latex_sep="")
        else:
            ds_node = Seq((Vector(Sym("n"), "hat"), Sym("dS")), spacing_ratio=0.10)
        body = Seq((Vector(Sym(vec_f), "vec"), Sym("·", latex=r"\cdot"), ds_node))
        return Integral("oiint", lower=lower_s, body=body, limits_below=below, composite=comp)

    # Closed triple / volume integral with circle around (\oiiint)
    dens = rng.choice([f"{fn}(x,y,z)", "ρ", "ϕ", "σ", f"{rng.randint(2,9)}{fn}"])
    body = Seq((Sym(dens), Sym(rng.choice(["dV", "dx dy dz"]))))
    return Integral("oiiint", lower=Sym(vol), body=body, limits_below=below, composite=comp)


def _build_vector_calculus_node(rng: random.Random) -> MathNode:
    """Build standard multivariable & vector calculus theorems and operators:
    Stokes' theorem, Gauss' divergence theorem, Green's theorem, Gradient, Divergence,
    Curl/Rot, Laplacian, directional derivative, Maxwell's equations, and Jacobians."""
    variant = rng.randrange(12)
    vf = rng.choice(["F", "E", "B", "v", "A", "H", "G", "u"])
    sf = rng.choice(["f", "g", "h", "u", "φ", "ϕ", "ψ", "T", "ρ"])
    surf = rng.choice(["S", "Σ", "M", "D"])
    vol = rng.choice(["V", "Ω", "W", "E", "B"])
    curve = rng.choice(["C", "Γ", "γ", "L"])
    below = rng.random() < 0.50
    comp = True if rng.random() < 0.50 else None
    dot = Sym("·", latex=r"\cdot")
    cross = Sym("×")
    nab = Sym("∇", latex=r"\nabla")

    def _dvec(name: str) -> MathNode:
        return Seq((Sym("d"), Vector(Sym(name), "vec")), spacing_ratio=0.03, latex_sep="")

    def _boundary(name: str) -> MathNode:
        return Seq((Sym("∂", latex=r"\partial"), Sym(name)), spacing_ratio=0.03, latex_sep=" ")

    if variant in (0, 1):
        # Stokes' Theorem: \iint_{S} (\nabla \times \vec{F}) \cdot d\vec{S} = \oint_{\partial S} \vec{F} \cdot d\vec{r}
        curl_expr = (
            Seq((Sym("(", force_italic=False), nab, cross, Vector(Sym(vf), "vec"), Sym(")", force_italic=False)), spacing_ratio=0.08)
            if variant == 0
            else Seq((Sym(rng.choice(["curl", "rot"]), force_italic=False), Vector(Sym(vf), "vec")), spacing_ratio=0.12)
        )
        ds = _dvec("S") if rng.random() < 0.65 else Seq((Vector(Sym("n"), "hat"), Sym("dS")), spacing_ratio=0.08)
        lhs = Integral("iint", lower=Sym(surf), body=Seq((curl_expr, dot, ds)), limits_below=below, composite=comp)
        bdry: MathNode = _boundary(surf) if rng.random() < 0.60 else Sym(curve)
        rhs = Integral("oint", lower=bdry, body=Seq((Vector(Sym(vf), "vec"), dot, _dvec(rng.choice(["r", "l"])))), limits_below=below, composite=comp)
        return Seq((lhs, Sym("="), rhs)) if rng.random() < 0.55 else Seq((rhs, Sym("="), lhs))

    if variant in (2, 3):
        # Gauss' Divergence Theorem: \iiint_{V} (\nabla \cdot \vec{F}) dV = \oiint_{\partial V} \vec{F} \cdot d\vec{S}
        div_expr = (
            Seq((Sym("(", force_italic=False), nab, dot, Vector(Sym(vf), "vec"), Sym(")", force_italic=False)), spacing_ratio=0.08)
            if variant == 2
            else Seq((Sym("div", force_italic=False), Vector(Sym(vf), "vec")), spacing_ratio=0.12)
        )
        lhs = Integral("iiint", lower=Sym(vol), body=Seq((div_expr, Sym("dV"))), limits_below=below, composite=comp)
        bdry = _boundary(vol) if rng.random() < 0.65 else Sym(surf)
        ds = _dvec("S") if rng.random() < 0.60 else Seq((Vector(Sym("n"), "hat"), Sym("dS")), spacing_ratio=0.08)
        rhs = Integral("oiint", lower=bdry, body=Seq((Vector(Sym(vf), "vec"), dot, ds)), limits_below=below, composite=comp)
        return Seq((lhs, Sym("="), rhs)) if rng.random() < 0.60 else Seq((rhs, Sym("="), lhs))

    if variant == 4:
        # Green's Theorem: \oint_{C} (P dx + Q dy) = \iint_{D} (\frac{\partial Q}{\partial x} - \frac{\partial P}{\partial y}) dA
        p, q = rng.choice([("P", "Q"), ("M", "N"), ("F", "G")])
        lhs = Integral("oint", lower=Sym(curve), body=Seq((Sym(f"({p} dx + {q} dy)"),)), limits_below=below, composite=comp)
        dq_dx = Frac(Seq((Sym("∂", latex=r"\partial"), Sym(q)), spacing_ratio=0.04), Seq((Sym("∂", latex=r"\partial"), Sym("x")), spacing_ratio=0.04))
        dp_dy = Frac(Seq((Sym("∂", latex=r"\partial"), Sym(p)), spacing_ratio=0.04), Seq((Sym("∂", latex=r"\partial"), Sym("y")), spacing_ratio=0.04))
        diff_paren = Seq((Sym("("), dq_dx, _minus_sym(rng), dp_dy, Sym(")")), spacing_ratio=0.06)
        rhs = Integral("iint", lower=Sym(surf), body=Seq((diff_paren, Sym("dA"))), limits_below=below, composite=comp)
        return Seq((lhs, Sym("="), rhs))

    if variant == 5:
        # Gradients & directional derivative
        sub_g = rng.randrange(3)
        if sub_g == 0:
            fx = Frac(Seq((Sym("∂", latex=r"\partial"), Sym(sf)), spacing_ratio=0.04), Seq((Sym("∂", latex=r"\partial"), Sym("x")), spacing_ratio=0.04))
            fy = Frac(Seq((Sym("∂", latex=r"\partial"), Sym(sf)), spacing_ratio=0.04), Seq((Sym("∂", latex=r"\partial"), Sym("y")), spacing_ratio=0.04))
            return Seq((nab, Sym(sf), Sym("="), Sym("("), fx, Sym(","), fy, Sym(")")), spacing_ratio=0.08)
        if sub_g == 1:
            return Seq((Sym("grad", force_italic=False), Sym(sf), Sym("="), nab, Sym(sf)), spacing_ratio=0.10)
        u_vec = Vector(Sym(rng.choice(["u", "v", "n"])), "vec")
        return Seq((Script(Sym("D"), sub=u_vec), Sym(sf), Sym("="), nab, Sym(sf), dot, u_vec), spacing_ratio=0.10)

    if variant == 6:
        # Curl / Rot & curl-of-gradient identity
        sub_c = rng.randrange(3)
        if sub_c == 0:
            op_w = rng.choice(["curl", "rot"])
            return Seq((Sym(op_w, force_italic=False), Vector(Sym(vf), "vec"), Sym("="), nab, cross, Vector(Sym(vf), "vec")), spacing_ratio=0.10)
        if sub_c == 1:
            return Seq((nab, cross, Sym("("), nab, Sym(sf), Sym(")"), Sym("="), Vector(Sym("0"), "vec")), spacing_ratio=0.08)
        return Seq((Sym(f"{rng.choice(['curl', 'rot'])}("), Vector(Sym(vf), "vec"), Sym(")")), spacing_ratio=0.04)

    if variant == 7:
        # Divergence & div-of-curl identity
        sub_d = rng.randrange(3)
        if sub_d == 0:
            return Seq((Sym("div", force_italic=False), Vector(Sym(vf), "vec"), Sym("="), nab, dot, Vector(Sym(vf), "vec")), spacing_ratio=0.10)
        if sub_d == 1:
            return Seq((nab, dot, Sym("("), nab, cross, Vector(Sym(vf), "vec"), Sym(")"), Sym("="), Sym("0")), spacing_ratio=0.08)
        return Seq((Sym("div("), Vector(Sym(vf), "vec"), Sym(")"), Sym("="), Sym("0")), spacing_ratio=0.06)

    if variant == 8:
        # Laplacian (\nabla^{2} f, \Delta f)
        sub_l = rng.randrange(3)
        if sub_l == 0:
            d2x = Frac(Seq((Script(Sym("∂", latex=r"\partial"), sup=Sym("2")), Sym(sf)), spacing_ratio=0.03), Seq((Sym("∂", latex=r"\partial"), Script(Sym("x"), sup=Sym("2"))), spacing_ratio=0.03))
            d2y = Frac(Seq((Script(Sym("∂", latex=r"\partial"), sup=Sym("2")), Sym(sf)), spacing_ratio=0.03), Seq((Sym("∂", latex=r"\partial"), Script(Sym("y"), sup=Sym("2"))), spacing_ratio=0.03))
            return Seq((Script(nab, sup=Sym("2")), Sym(sf), Sym("="), d2x, Sym("+"), d2y), spacing_ratio=0.10)
        if sub_l == 1:
            return Seq((Sym("Δ"), Sym(sf), Sym("="), nab, dot, Sym("("), nab, Sym(sf), Sym(")")), spacing_ratio=0.08)
        return Seq((Script(nab, sup=Sym("2")), Sym(sf), Sym("="), Sym(rng.choice(["0", "ρ", "k"]))), spacing_ratio=0.10)

    if variant == 9:
        # Maxwell's equations (differential & integral forms)
        sub_m = rng.randrange(5)
        if sub_m == 0:
            return Seq((nab, dot, Vector(Sym("E"), "vec"), Sym("="), Frac(Sym("ρ"), Script(Sym("ϵ"), sub=Sym("0")))), spacing_ratio=0.10)
        if sub_m == 1:
            return Seq((nab, dot, Vector(Sym("B"), "vec"), Sym("="), Sym("0")), spacing_ratio=0.10)
        if sub_m == 2:
            dB_dt = Frac(Seq((Sym("∂", latex=r"\partial"), Vector(Sym("B"), "vec")), spacing_ratio=0.04), Seq((Sym("∂", latex=r"\partial"), Sym("t")), spacing_ratio=0.04))
            return Seq((nab, cross, Vector(Sym("E"), "vec"), Sym("="), _minus_sym(rng), dB_dt), spacing_ratio=0.10)
        if sub_m == 3:
            lhs = Integral("oiint", lower=Sym(surf), body=Seq((Vector(Sym("E"), "vec"), dot, _dvec("S"))), limits_below=below, composite=comp)
            return Seq((lhs, Sym("="), Frac(Sym("Q"), Script(Sym("ϵ"), sub=Sym("0")))), spacing_ratio=0.10)
        lhs = Integral("oint", lower=Sym(curve), body=Seq((Vector(Sym("B"), "vec"), dot, _dvec("l"))), limits_below=below, composite=comp)
        return Seq((lhs, Sym("="), Script(Sym("μ"), sub=Sym("0")), Sym(rng.choice(["I", "J"]))), spacing_ratio=0.10)

    if variant == 10:
        # Mixed partial derivatives (Clairaut / Schwarz) & Jacobian determinant
        if rng.random() < 0.55:
            p_xy = Frac(
                Seq((Script(Sym("∂", latex=r"\partial"), sup=Sym("2")), Sym(sf)), spacing_ratio=0.03),
                Seq((Sym("∂", latex=r"\partial"), Sym("x"), Sym("∂", latex=r"\partial"), Sym("y")), spacing_ratio=0.04),
            )
            p_yx = Frac(
                Seq((Script(Sym("∂", latex=r"\partial"), sup=Sym("2")), Sym(sf)), spacing_ratio=0.03),
                Seq((Sym("∂", latex=r"\partial"), Sym("y"), Sym("∂", latex=r"\partial"), Sym("x")), spacing_ratio=0.04),
            )
            return Seq((p_xy, Sym("="), p_yx), spacing_ratio=0.10)
        jac = Frac(
            Seq((Sym("∂", latex=r"\partial"), Sym("(x,y)")), spacing_ratio=0.03),
            Seq((Sym("∂", latex=r"\partial"), Sym("(u,v)")), spacing_ratio=0.03),
        )
        return Seq((Sym(rng.choice(["J", "D"])), Sym("="), jac), spacing_ratio=0.10)

    # Quadruple & closed triple/surface integrals with scalar/vector fields
    kind = rng.choice(["iiiint", "oiiint", "oiint", "iiint"])
    if kind == "iiiint":
        return Integral("iiiint", lower=Sym(vol), body=Seq((Sym(f"{sf}(x,y,z,t)"), Sym("dx"), Sym("dy"), Sym("dz"), Sym("dt"))), limits_below=below, composite=comp)
    if kind == "oiiint":
        return Integral("oiiint", lower=Sym(vol), body=Seq((Sym(sf), Sym("dV"))), limits_below=below, composite=comp)
    if kind == "oiint":
        return Integral("oiint", lower=_boundary(vol), body=Seq((Vector(Sym(vf), "vec"), dot, _dvec("S"))), limits_below=below, composite=comp)
    return Integral("iiint", lower=Sym(vol), body=Seq((nab, dot, Vector(Sym(vf), "vec"), Sym("dV"))), limits_below=below, composite=comp)


def _cell_atom(rng: random.Random) -> MathNode:
    kind = rng.randrange(5)
    if kind in (0, 1):
        val = rng.randint(-9, 9)
        if val < 0 and rng.random() < 0.70:
            # Render negative matrix entries with authentic KaTeX math minus '−' while normalizing LaTeX to '-'
            return Sym(f"−{abs(val)}", latex=str(val))
        return Sym(str(val))
    if kind == 2:
        return Sym(rng.choice(["a", "b", "c", "d", "x", "y", "z", "p", "q", "k"]))
    if kind == 3:
        return Sym(rng.choice(["α", "β", "γ", "λ", "θ", "ω"]))
    base = rng.choice(["a", "m", "x"])
    sub = f"{rng.randint(1, 3)}{rng.randint(1, 3)}"
    return Script(Sym(base), sub=Sym(sub))


def _func_cell_expr(v: str, rng: random.Random, katex_mixed: bool, kind: Optional[int] = None) -> MathNode:
    """Build realistic compound matrix-function cell: `2t`, `e^{3t}`, `\\cos(t)`, `\\frac{1}{t+1}`, `t^{2}`, etc."""
    k = kind if kind is not None else rng.randrange(6)
    if k == 0:
        # Linear / scalar multiple: `2t`, `3x`, `-4t`, `t`, `t+1`
        sub = rng.randrange(3)
        if sub == 0:
            c = str(rng.choice([2, 3, 4, 5, 6, -2, -3]))
            c_node = Sym(f"−{c[1:]}", latex=c, force_italic=False if katex_mixed else None) if c.startswith("-") else _num_sym(c, katex_mixed)
            return Seq((c_node, _var_sym(v, katex_mixed)), spacing_ratio=0.02, latex_sep="")
        if sub == 1:
            p = rng.choice(["2", "3"])
            return Script(_var_sym(v, katex_mixed), sup=_num_sym(p, katex_mixed))
        m = str(rng.randint(1, 5))
        op = _minus_sym(rng) if rng.random() < 0.45 else _num_sym("+", katex_mixed)
        return Seq((_var_sym(v, katex_mixed), op, _num_sym(m, katex_mixed)), spacing_ratio=0.06, latex_sep="")
    if k == 1:
        # Exponential: `e^{3t}`, `e^{2t}`, `e^{-t}`, `e^{-2t}`, `e^{t}`
        coeff = rng.choice(["", "2", "3", "4", "-1", "-2", "-3"])
        if coeff == "":
            sup_node: MathNode = _var_sym(v, katex_mixed)
        elif coeff == "-1":
            sup_node = Seq((_minus_sym(rng), _var_sym(v, katex_mixed)), spacing_ratio=0.02, latex_sep="")
        else:
            c_n = Sym(f"−{coeff[1:]}", latex=coeff, force_italic=False if katex_mixed else None) if coeff.startswith("-") else _num_sym(coeff, katex_mixed)
            sup_node = Seq((c_n, _var_sym(v, katex_mixed)), spacing_ratio=0.02, latex_sep="")
        return Script(_var_sym("e", katex_mixed), sup=sup_node)
    if k == 2:
        # Trig / log function: `\cos(t)`, `\sin(t)`, `-\sin(t)`, `\sin(2t)`, `\ln(t+1)`
        disp, ltx = rng.choice((("cos", r"\cos"), ("sin", r"\sin"), ("tan", r"\tan"), ("ln", r"\ln")))
        sub_t = rng.randrange(3)
        if sub_t == 0:
            arg: MathNode = _var_sym(v, katex_mixed)
        elif sub_t == 1:
            arg = Seq((_num_sym(rng.choice(["2", "3"]), katex_mixed), _var_sym(v, katex_mixed)), spacing_ratio=0.02, latex_sep="")
        else:
            arg = Seq((_var_sym(v, katex_mixed), _num_sym("+", katex_mixed), _num_sym("1", katex_mixed)), spacing_ratio=0.05, latex_sep="")
        call = Seq(
            (Sym(disp, latex=ltx, force_italic=False), _num_sym("(", katex_mixed), arg, _num_sym(")", katex_mixed)),
            spacing_ratio=0.02,
            latex_sep="",
        )
        if disp in ("sin", "cos") and rng.random() < 0.25:
            return Seq((_minus_sym(rng), call), spacing_ratio=0.03, latex_sep="")
        return call
    if k == 3:
        # Compact rational fraction inside matrix cell: `\frac{1}{t+1}`, `\frac{t}{t+2}`, `\frac{2}{x-1}`, `\frac{1}{t}`
        num_choice = rng.choice(["1", "1", "2", "3", v])
        num_n: MathNode = _var_sym(num_choice, katex_mixed) if num_choice == v else _num_sym(num_choice, katex_mixed)
        if rng.random() < 0.78:
            m = str(rng.choice([1, 1, 2, 3, 4]))
            op = _minus_sym(rng) if rng.random() < 0.30 else _num_sym("+", katex_mixed)
            den_n: MathNode = Seq((_var_sym(v, katex_mixed), op, _num_sym(m, katex_mixed)), spacing_ratio=0.05, latex_sep="")
        else:
            den_n = _var_sym(v, katex_mixed)
        return Frac(num_n, den_n)
    if k == 4:
        # Simple constant/negative integer or variable for mixed functional matrices
        return _cell_atom(rng)
    # Scaled power: `2t^{2}`, `3x^{2}`
    c = str(rng.choice([2, 3, 4]))
    return Seq((_num_sym(c, katex_mixed), Script(_var_sym(v, katex_mixed), sup=_num_sym("2", katex_mixed))), spacing_ratio=0.02, latex_sep="")


def _build_matrix_node(rng: random.Random) -> MathNode:
    variant = rng.randrange(11)
    delim = rng.choice(["pmatrix", "bmatrix", "vmatrix"])
    katex_mixed = rng.random() < 0.65

    if variant == 0:
        rows = tuple(tuple(_cell_atom(rng) for _ in range(2)) for _ in range(2))
        return Matrix(rows=rows, delim=delim)
    if variant == 1:
        rows = tuple(
            tuple(_cell_atom(rng) if rng.random() < 0.4 else Sym(str(rng.randint(-5, 9))) for _ in range(3))
            for _ in range(3)
        )
        return Matrix(rows=rows, delim=rng.choice(["pmatrix", "bmatrix"]))
    if variant in (2, 3):
        # Named 2x2 matrix (optionally with trailing comma as in `A = (..), B = (..)`)
        name = rng.choice(["A", "B", "C", "M", "R", "T", "H"])
        rows = tuple(tuple(_cell_atom(rng) for _ in range(2)) for _ in range(2))
        mat = Matrix(rows=rows, delim=rng.choice(["pmatrix", "pmatrix", "bmatrix"]))
        base_seq = Seq((_var_sym(name, katex_mixed), _num_sym("=", katex_mixed), mat))
        if rng.random() < 0.30:
            return Seq((base_seq, Sym(",")), spacing_ratio=0.06, latex_sep="")
        return base_seq
    if variant == 4:
        rows = tuple(tuple(_cell_atom(rng) for _ in range(3)) for _ in range(2))
        return Matrix(rows=rows, delim=rng.choice(["pmatrix", "bmatrix"]))
    if variant == 5:
        # Standalone linear algebra expressions: `2A - B`, `A \cdot B`, `\det(A)`, `A^{-1}`, `A^{T}`
        m1 = rng.choice(["A", "B", "C", "M"])
        m2 = rng.choice(["B", "A", "C", "M"])
        sub = rng.randrange(4)
        if sub == 0:
            c1 = rng.choice(["2", "3", "4", "5"])
            op = _minus_sym(rng) if rng.random() < 0.55 else Sym("+")
            return Seq((Seq((_num_sym(c1, katex_mixed), _var_sym(m1, katex_mixed)), spacing_ratio=0.02, latex_sep=""), op, _var_sym(m2, katex_mixed)))
        if sub == 1:
            return Seq((_var_sym(m1, katex_mixed), Sym("·", latex=r"\cdot"), _var_sym(m2, katex_mixed)))
        if sub == 2:
            exp = rng.choice(["-1", "T", "2"])
            return Script(_var_sym(m1, katex_mixed), sup=Sym("−1" if exp == "-1" else exp, latex=exp))
        return Seq((Sym("det", latex=r"\det", force_italic=False), Sym("("), _var_sym(m1, katex_mixed), Sym(")")), spacing_ratio=0.02, latex_sep="")
    if variant == 6:
        name = rng.choice(["A", "B", "M"])
        rows = tuple(tuple(_cell_atom(rng) for _ in range(2)) for _ in range(2))
        return Seq((Sym("det", latex=r"\det", force_italic=False), Sym(f"({name})"), Sym("="), Matrix(rows=rows, delim="vmatrix")))
    if variant in (7, 8, 9):
        # Named 2x2 matrix function: `A(t) = \begin{pmatrix} 2t & e^{3t} \\ \cos(t) & \frac{1}{t+1} \end{pmatrix}`
        name = rng.choice(["A", "A", "B", "M", "F", "R", "P"])
        tv = rng.choice(["t", "t", "x", "s", "u", "θ"])
        # Ensure rich mix of linear/exp/trig/fraction entries across all 4 cells
        cell_kinds = [0, 1, 2, 3]
        rng.shuffle(cell_kinds)
        if rng.random() < 0.35:
            cell_kinds[rng.randrange(4)] = rng.choice([0, 1, 2, 3, 4, 5])
        cells = [_func_cell_expr(tv, rng, katex_mixed, kind=ck) for ck in cell_kinds]
        rows = ((cells[0], cells[1]), (cells[2], cells[3]))
        mat = Matrix(rows=rows, delim=rng.choice(["pmatrix", "pmatrix", "bmatrix"]))
        if variant == 9 and rng.random() < 0.45:
            return mat
        lhs = _fn_call_node(name, tv, katex_mixed)
        return Seq((lhs, _num_sym("=", katex_mixed), mat))

    # Rotation / Jacobian / trig-exp 2x2 matrix: `R(θ) = (\cos(θ) -\sin(θ) \\ \sin(θ) \cos(θ))` or `A = (...)`
    tv = rng.choice(["t", "θ", "x", "φ"])
    c_fn = _fn_call_node("cos", tv, katex_mixed, upright_fn=True, fn_latex=r"\cos")
    s_fn = _fn_call_node("sin", tv, katex_mixed, upright_fn=True, fn_latex=r"\sin")
    neg_s = Seq((_minus_sym(rng), s_fn), spacing_ratio=0.03, latex_sep="")
    if rng.random() < 0.55:
        rows = ((c_fn, neg_s), (s_fn, c_fn))
        lhs_node: MathNode = _fn_call_node(rng.choice(["R", "Q", "A"]), tv, katex_mixed)
    else:
        e1 = _func_cell_expr(tv, rng, katex_mixed, kind=1)
        f1 = _func_cell_expr(tv, rng, katex_mixed, kind=3)
        rows = ((e1, _func_cell_expr(tv, rng, katex_mixed, kind=0)), (f1, _func_cell_expr(tv, rng, katex_mixed, kind=4)))
        lhs_node = _var_sym(rng.choice(["A", "M", "B"]), katex_mixed)
    return Seq((lhs_node, _num_sym("=", katex_mixed), Matrix(rows=rows, delim=rng.choice(["pmatrix", "bmatrix"]))))


def _build_vector_node(rng: random.Random) -> MathNode:
    variant = rng.randrange(7)
    v1 = rng.choice(["u", "v", "w", "a", "b", "F", "E", "p", "r"])
    v2 = rng.choice(["u", "v", "w", "a", "b", "n", "q"])

    if variant == 0:
        op = _minus_sym(rng) if rng.random() < 0.35 else Sym(rng.choice(["+", "="]))
        return Seq((Vector(Sym(v1), "vec"), op, Vector(Sym(v2), "vec")))
    if variant == 1:
        op = Sym("·", latex=r"\cdot") if rng.random() < 0.5 else Sym("×")
        return Seq((Vector(Sym(v1), "vec"), op, Vector(Sym(v2), "vec")))
    if variant == 2:
        # Generalize \overrightarrow across ALL 2-letter uppercase pairs (650 pairs instead of 6 hardcoded!)
        alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        p1 = rng.choice(alphabet)
        p2 = rng.choice(alphabet)
        if p2 == p1:
            p2 = "B" if p1 != "B" else "A"
        return Vector(Sym(f"{p1}{p2}"), "overrightarrow")
    if variant == 3:
        c = rng.choice(["1", "r", "λ", str(rng.randint(2, 9))])
        return Seq((Vector(Vector(Sym(v1), "vec"), "norm"), Sym("="), Sym(c)))
    if variant == 4:
        dim = rng.choice([2, 3])
        if dim == 2:
            cells = (Sym(rng.choice(["x", "a", str(rng.randint(-9, 9))])), Sym(rng.choice(["y", "b", str(rng.randint(-9, 9))])))
        else:
            cells = (
                Sym(rng.choice(["x", "1", str(rng.randint(-5, 9))])),
                Sym(rng.choice(["y", "2", str(rng.randint(-5, 9))])),
                Sym(rng.choice(["z", "3", str(rng.randint(-5, 9))])),
            )
        rows = tuple((c,) for c in cells)
        return Seq((Vector(Sym(v1), "vec"), Sym("="), Matrix(rows=rows, delim=rng.choice(["pmatrix", "bmatrix"]))))
    if variant == 5:
        c1 = str(rng.randint(1, 9))
        c2 = str(rng.randint(1, 9))
        if rng.random() < 0.35:
            c3 = str(rng.randint(1, 9))
            return Seq((Sym(c1), Vector(Sym("i"), "hat"), Sym("+"), Sym(c2), Vector(Sym("j"), "hat"), Sym("+"), Sym(c3), Vector(Sym("k"), "hat")))
        return Seq((Sym(c1), Vector(Sym("i"), "hat"), Sym("+"), Sym(c2), Vector(Sym("j"), "hat")))

    sub_v = rng.randrange(3)
    if sub_v == 0:
        return Seq((Sym("∇", latex=r"\nabla"), Sym(rng.choice(["f", "φ", "ψ", "T"]))))
    if sub_v == 1:
        return Seq((Sym("∇", latex=r"\nabla"), Sym("·", latex=r"\cdot"), Vector(Sym(v1), "vec")))
    return Seq((Sym("∇", latex=r"\nabla"), Sym("×"), Vector(Sym(v1), "vec")))


def _build_fraction_node(rng: random.Random) -> MathNode:
    variant = rng.randrange(6)
    v = rng.choice(_VARS)
    g1 = rng.choice(_GREEK_VARS)
    g2 = rng.choice(_GREEK_VARS)

    if variant == 0:
        a = str(rng.randint(1, 29))
        b = str(rng.randint(2, 29))
        return Frac(Sym(a), Sym(b))
    if variant == 1:
        k = str(rng.randint(1, 9))
        m = str(rng.randint(1, 9))
        v2 = rng.choice(_VARS)
        num = Seq((Sym(v), Sym("+"), Sym(k)), spacing_ratio=0.10)
        den = Seq((Sym(v2), _minus_sym(rng), Sym(m)), spacing_ratio=0.10)
        return Frac(num, den)
    if variant == 2:
        dep = rng.choice(["y", "f", "u", "s"])
        ind = rng.choice(["x", "t", "r"])
        if rng.random() < 0.5:
            return Frac(Sym(f"d{dep}"), Sym(f"d{ind}"))
        num = Seq((Script(Sym("d"), sup=Sym("2")), Sym(dep)), spacing_ratio=0.04, latex_sep="")
        den = Seq((Sym("d"), Script(Sym(ind), sup=Sym("2"))), spacing_ratio=0.04, latex_sep="")
        return Frac(num, den)
    if variant == 3:
        dep = rng.choice(["f", "u", "ψ", "T", "φ"])
        ind = rng.choice(["x", "y", "z", "t"])
        num = Seq((Sym("∂", latex=r"\partial"), Sym(dep)), spacing_ratio=0.06)
        den = Seq((Sym("∂", latex=r"\partial"), Sym(ind)), spacing_ratio=0.06)
        return Frac(num, den)
    if variant == 4:
        if rng.random() < 0.5:
            return Frac(Sym(g1), Sym(g2))
        return Frac(Sqrt(Sym(v)), Seq((Sym(str(rng.randint(2, 9))), Sym(g1)), spacing_ratio=0.04, latex_sep=""))

    a, b, c, d = (str(rng.randint(1, 9)) for _ in range(4))
    op = _minus_sym(rng) if rng.random() < 0.5 else Sym("+")
    return Seq((Frac(Sym(a), Sym(b)), op, Frac(Sym(c), Sym(d))))


def _build_operators_relations_node(rng: random.Random, idx: int) -> MathNode:
    variant = idx % 7

    if variant == 0:
        iv = rng.choice(["i", "k", "j", "m"])
        lo = rng.choice(["0", "1"])
        hi = rng.choice(["n", "N", "∞"])
        hi_node = Sym("∞", latex=r"\infty") if hi == "∞" else Sym(hi)
        base = rng.choice(["x", "a", "p", "λ"])
        return BigOp("sum", lower=Sym(f"{iv}={lo}"), upper=hi_node, body=Script(Sym(base), sub=Sym(iv)))
    if variant == 1:
        iv = rng.choice(["k", "i", "j"])
        hi = rng.choice(["n", "m", "N"])
        base = rng.choice(["a", "x", "p", "q"])
        return BigOp("prod", lower=Sym(f"{iv}=1"), upper=Sym(hi), body=Script(Sym(base), sub=Sym(iv)))
    if variant == 2:
        v = rng.choice(["x", "n", "h", "t"])
        to_val = rng.choice(["0", "∞", "a", "1"])
        to_node = Sym("∞", latex=r"\infty") if to_val == "∞" else Sym(to_val)
        low = Seq((Sym(v), Sym("→", latex=r"\to"), to_node), spacing_ratio=0.08)
        body = Frac(Sym("1"), Sym(v)) if rng.random() < 0.5 else Sym(f"f({v})")
        return BigOp("lim", lower=low, body=body)
    if variant == 3:
        if rng.random() < 0.55:
            v1, v2 = rng.choice([("a", "b"), ("x", "y"), ("u", "v")])
            rad = Seq((Script(Sym(v1), sup=Sym("2")), Sym("+"), Script(Sym(v2), sup=Sym("2"))))
            return Sqrt(rad)
        n = rng.choice(["3", "4", "n"])
        v = rng.choice(_VARS)
        k = str(rng.randint(1, 9))
        return Sqrt(Seq((Sym(v), Sym("+"), Sym(k))), index=Sym(n))
    if variant == 4:
        a = rng.choice(["A", "B", "S", "X", "U"])
        b = rng.choice(["B", "C", "T", "Y", "V"])
        x = rng.choice(["x", "y", "z", "k"])
        sub = rng.randrange(4)
        if sub == 0:
            q = rng.choice(["∀", "∃"])
            mem = rng.choice(["∈", "∉"])
            return Sym(f"{q}{x} {mem} {a}")
        if sub == 1:
            rel = rng.choice(["⊂", "⊃", "⊆", "⊇"])
            op = rng.choice(["∪", "∩"])
            return Sym(f"{a} {rel} {b} {op} ∅")
        if sub == 2:
            op = rng.choice(["∧", "∨"])
            arr = rng.choice(["⇒", "⇔", "⇐"])
            return Sym(f"¬p {op} q {arr} r")
        arr = rng.choice(["→", "←", "↔"])
        return Sym(f"f: {a} {arr} {b}")
    if variant == 5:
        v1 = rng.choice(_VARS)
        v2 = rng.choice(_VARS)
        k = str(rng.randint(1, 9))
        sub = rng.randrange(5)
        if sub == 0:
            op = rng.choice(["±", "∓", "×", "÷"])
            rel = rng.choice(["≤", "≥", "≠", "≈", "≡", "∼"])
            return Sym(f"{v1} {op} {k} {rel} {v2}")
        if sub == 1:
            geo = rng.choice(["⊥", "∥", "∝"])
            return Sym(f"{v1} {geo} {v2}")
        if sub == 2:
            deg = str(rng.randint(15, 180))
            return Sym(f"∠{rng.choice(['A', 'B', 'α'])} = {deg}°")
        if sub == 3:
            op = rng.choice(["⊗", "⊕"])
            return Sym(f"⟨{v1}, {v2}⟩ {op} {k}")
        return Sym(f"⌊{v1}⌋ ≤ ⌈{v2}⌉")

    sym = MATH_UNICODE_SYMBOLS[(idx // 7) % len(MATH_UNICODE_SYMBOLS)]
    v1 = rng.choice(_VARS)
    v2 = rng.choice(_VARS)
    return Sym(f"{v1} {sym} {v2}")


def generate_math_content(
    subcategory: str,
    split: str,
    rng: random.Random,
    idx: int,
    max_attempts: int = 40,
) -> GeneratedContent:
    """Generate a split-disjoint 2D MathNode for one of the 7 math subcategories."""
    builders = {
        "integral": lambda r, i: _build_integral_node(r),
        "double_integral": lambda r, i: _build_double_integral_node(r),
        "vector_calculus": lambda r, i: _build_vector_calculus_node(r),
        "matrix": lambda r, i: _build_matrix_node(r),
        "vector": lambda r, i: _build_vector_node(r),
        "fraction": lambda r, i: _build_fraction_node(r),
        "operators_relations": lambda r, i: _build_operators_relations_node(r, i),
    }
    if subcategory not in builders:
        raise ValueError(f"Unknown math subcategory: {subcategory!r}")

    builder = builders[subcategory]
    chosen: Optional[MathNode] = None
    chosen_latex = ""
    for _ in range(max_attempts):
        node = builder(rng, idx)
        ltx = node.to_latex()
        # Hash globally across all math subcategories so zero cross-split math leakage holds unconditionally
        if _split_matches_hash(f"math:{ltx}", split):
            chosen = node
            chosen_latex = ltx
            break

    if chosen is None:
        salt = {"train": 2, "val": 11, "test": 17}[split]
        if subcategory == "fraction":
            node = Frac(Sym(str(salt + (idx % 7))), Sym(str(salt + 3 + (idx % 5))))
        elif subcategory == "matrix":
            node = Matrix(
                rows=((Sym(str(salt)), Sym(str((idx % 5) + 1))), (Sym(str((idx % 4) + 2)), Sym(str(salt + 1)))),
                delim="pmatrix",
            )
        elif subcategory == "integral":
            node = Integral("int", lower=Sym("0"), upper=Sym(str(salt)), body=Seq((Sym("x"), Sym("dx"))))
        elif subcategory == "double_integral":
            node = Integral("iiiint", lower=Sym("W"), body=Seq((Sym(f"{salt}f"), Sym("dV"), Sym("dt"))))
        elif subcategory == "vector_calculus":
            node = Seq((Sym(str(salt)), Sym("∇", latex=r"\nabla"), Sym("×"), Vector(Sym("F"), "vec")))
        elif subcategory == "vector":
            node = Seq((Sym(str(salt)), Vector(Sym("v"), "vec")))
        else:
            sym = MATH_UNICODE_SYMBOLS[idx % len(MATH_UNICODE_SYMBOLS)]
            node = Sym(f"x {sym} {salt}")
        chosen = node
        chosen_latex = node.to_latex()

    return GeneratedContent(
        target_text=chosen_latex,
        math_node=chosen,
        content_group=f"math:{subcategory}:{chosen_latex}",
    )
