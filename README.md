# ModernOCR (`ocr_strata_trainer`)

> [!NOTE]
> **Status: Tidlig prototype — nettopp påbegynt arbeid (Work in Progress).**
> Dette prosjektet er fortsatt i en eksperimentell prototypefase og er **ikke perfekt eller produksjonsklart**. Modellen (`8,02M` parametre, `6×96` 2D-visuelt rutenett + EMA) er trent lokalt på én enkelt bærbar GPU (RTX 4060) utelukkende på syntetisk stratifiserte data og lukket self-feedback-trening. Resultatene under viser et stort løft (over 90 % Exact Match og ~1,06 % CER på tvers av alle 1 080 strata), men det gjenstår mye arbeid på sterkt komprimerte/uskarpe skjermbilder, store `3×3`-matriser, flerkolonnes layout, skjeve dokumenter og ekte skannede data (se [Kjente begrensninger og videre arbeid](#kjente-begrensninger-og-videre-arbeid)).

Python 3-prosjekt for **stratifisert opptrening og evaluering av en egenutviklet 2D OCR-modell** (`2D ResNet-CNN` + `2D Sinusoidal PE` + `Transformer Encoder-Decoder` med `ModelEMA`) med støtte for tekst på norsk/engelsk, alle 55 greske symboler, 2D-matematikk (inkludert flerintegraler, lukkede sirkelintegraler, vektoranalyse og funksjonsmatriser), nummererte/unummererte lister og et lokalt Windows Tkinter-GUI for direkte skjermbildetesting (`Ctrl+V`).

---

## Foreløpige resultater (Iterasjon 6 — `6×96` 8,02M + EMA + Målrettet Self-Feedback, 1 080 strata)

### 1. Hold-out testsett (3 240 usette testbilder over alle 1 080 strata)

Testsettet er strengt isolert med **0 % innholdslekkasje** på tekst, matematikk og sammensatte greske uttrykk (SHA-256 hash-partisjonert 70 / 15 / 15 splitt, verifisert i `audit_stratification`), og inkluderer alle 10 skrifttyper, 5 skriftstørrelser (`14–38 px`), alle 8 stilkombinasjoner (`fet`, `kursiv`, `understrek`), alle 55 greske symboler og 7 matematiske underkategorier.

| Metrikk (Hold-out Test) | Iter 1 (`6×48`) | Iter 2 (`4×96`) | Iter 3 (`4×96` + SF) | Iter 4 (`4×96`, 1 080 strata) | Iter 5 (`4×96`, KaTeX-gresk + Funksjonsmatriser) | Iter 6 (`6×96` 8,02M + EMA + Fokus-SF) | 95 % Bootstrap KI (Iter 6) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Exact Match (alle strata)** | 68,27 % | 74,10 % | 76,19 % | 77,04 % | 80,46 % | **90,74 %** | `[89,88 %, 91,61 %]` |
| **CER (Character Error Rate)** | 3,64 % | 3,21 % | 2,60 % | 2,26 % | 1,99 % | **1,06 %** | `[0,89 %, 1,22 %]` |
| **TER (Token Error Rate)** | 4,33 % | 3,58 % | 2,91 % | 2,76 % | 2,35 % | **1,23 %** | `[1,06 %, 1,39 %]` |
| **Normalisert Edit Similarity** | 95,21 % | 96,16 % | 96,73 % | 96,85 % | 97,20 % | **98,60 %** | — |
| **Hjelpehoder (Domene / Fet / Kursiv / Understrek)** | 99,2 / 95,8 / 94,2 / 99,9 % | 99,2 / 97,1 / 96,2 / 99,9 % | 99,3 / 97,0 / 96,2 / 99,9 % | 99,4 / 97,4 / 96,3 / 99,9 % | 99,5 / 97,7 / 95,2 / 99,9 % | **99,4 / 97,4 / 95,1 / 99,9 %** | — |

#### Resultater per domene og underkategori (3 240 testbilder — Iterasjon 6)

| Kategori | Antall | CER | TER | Exact Match | Edit Similarity |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Gresk** (alle 55 symboler × 10 fonter × 5 str × 8 stiler) | 1 200 | **0,67 %** | **0,62 %** | **96,58 %** | 99,12 % |
| **Matematikk (samlet — 7 kategorier)** | 840 | **0,86 %** | **1,17 %** | **88,33 %** | 98,51 % |
| └ Vektoranalyse (`vector_calculus`: Stokes, Gauss, Green, grad/div/curl/rot, Laplace, Maxwell) | 120 | **0,11 %** | **0,18 %** | **96,67 %** | 99,87 % |
| └ Integral (`\int`, navngitte `I = \int_{a}^{b} A(t) dt`, `\oint`) | 120 | **0,28 %** | **0,17 %** | **96,67 %** | 99,83 % |
| └ Brøk (`\frac`, deriverte, partiellderiverte) | 120 | **0,46 %** | **0,69 %** | **92,50 %** | 99,15 % |
| └ Vektor (`\vec`, `\overrightarrow`, `\hat`, `\nabla`) | 120 | **0,50 %** | **0,85 %** | **92,50 %** | 99,10 % |
| └ Flerintegraler (`\iint`, `\iiint`, `\iiiint`, `\idotsint`, `\oiint`, `\oiiint`) | 120 | **0,76 %** | **0,49 %** | **90,83 %** | 99,50 % |
| └ Operatorer og relasjoner (`\sum`, `\prod`, `\lim`, `\sqrt`, mengdelære) | 120 | **3,82 %** | **3,83 %** | **75,00 %** | 94,30 % |
| └ Matrise (`2×2` inkl. funksjonsmatriser m/ `e^{3t}`, `\cos(t)`, `\frac{1}{t+1}`, `3×3`, `2×3`) | 120 | **1,39 %** | **2,50 %** | **74,17 %** | 97,81 % |
| **Tekst** (10 fonter × 5 str × 8 stiler, inkl. inline KaTeX) | 1 200 | **1,52 %** | **1,57 %** | **86,58 %** | 98,15 % |

#### Resultater per skriftstørrelse (på tvers av alle domener og 8 stiler — Iterasjon 6)

| Skriftstørrelse | Antall | CER | TER | Exact Match |
| :---: | :---: | :---: | :---: | :---: |
| `14 px` | 648 | **1,97 %** | **2,39 %** | **79,94 %** |
| `18 px` | 648 | **1,08 %** | **1,31 %** | **90,59 %** |
| `24 px` | 648 | **0,56 %** | **0,64 %** | **95,37 %** |
| **`30 px`** *(toppunkt)* | 648 | **0,50 %** | **0,61 %** | **95,52 %** |
| `38 px` | 648 | **1,14 %** | **1,17 %** | **92,28 %** |

#### Viktigste forbedringer i Iterasjon 6
- **Høyere 2D-oppløsning og kapasitet (`6×96`, 8,02M parametre + `ModelEMA`):** Økte CNN-rutenettet fra `4×96` (`stride_h=24`) til `6×96` (`stride_h=16`, 576 visuelle tokens), utvidet Transformer til 3 encoder- og 4 decoder-lag (`ff=1024`), og la til eksponentielt glidende vektgjennomsnitt (`ModelEMA`) for jevnere generalisering.
- **Løste gresk sub-/superskript-ubalanse og `\overrightarrow`-flaskehals:** Fjernet kunstig splitt-utestengelse av indeksene `5..9, m, p, q, -, *` (med streng SHA-256 hash-partisjonering av hele greske uttrykk for 0 % lekkasje) og generaliserte `\overrightarrow` fra 6 hardkodede par til alle 650 store bokstavpar (`A–Z`). Resultat: gresk Exact Match steg fra **66,6 % → 96,6 % (+30,0 pp)** og vektor fra **80,0 % → 92,5 %**.
- **Størrelsesbevisst augmentering for `14 px`:** Fjernet ødeleggende `MaxFilter(3)`-dilatasjon og overdreven nedskalering på bittesmå `14 px`-glyfer, og la til ClearType-lignende gammavariasjon — `14 px` Exact Match hoppet fra **68,4 % → 79,9 %** (`1,97 % CER`).
- **EM+TER-fokusert lukket Self-Feedback + EMA:** Oppgraderte self-feedback-vektingen fra rent TER-gulv til skarp `0.04 + 1.5·(1 - EM) + 4.0·TER`-fokusering (58 % fokusprober), slik at svake strata som matriser (+10,0 pp EM til 74,2 %), `operators_relations` (+5,8 pp) og `14 px` fikk målrettet trening.

![Trenings- og valideringskurver](reports/training_curves.png)

![Lukket self-feedback-trening (5 målrettede runder, 14 000 prober)](reports/self_feedback_curves.png)

![Stratifisert testytelse over 1 080 strata](reports/test_strata_performance.png)

### 2. Foreløpige stikkprøver på ekte Windows-skjermbilder og vektoranalyse (dokumentmodus)

Testet direkte med `infer_document_image(..., beam_size=4)` uten etterprosessering eller ekstern språkmodell:

- **16 vektoranalyse- og flerintegral-formler** (`\iiint`, `\iiiint`, `\idotsint`, `\oint`, `\oiint`, `\oiiint`, Stokes' teorem ×2, Gauss' divergensteorem, Greens teorem, `grad`, `curl`, `div`, Laplace `\nabla^{2} φ = 0`, Maxwell/Faraday): **16 av 16 (100,0 %) eksakt**.
- **Integraloppgave med norsk tekst og sentrert KaTeX-formel (`\int (3x^{2} - 4x + 5) dx`):**
  - *Skarpt skjermbilde:* **6 av 6 linjer samt formelen 100 % eksakt (0,00 % CER)** (inkludert `Si ifra`).
  - *Uskarpt/nedskalert skjermbilde med mørk vinduskant:* Vinduskanten strippes automatisk og **linje 2–5 inkl. hele integralformelen er 100 % eksakte**, med kun få enkeltbokstavfeil på de mest uskarpe linjene (`integrakoppgave`, `eiler`, `løsse`, `forst`).
- **Norsk prosatekst (9 linjer, 640 tegn, dobbeltkonsonanter `ll`/`nn`/`mm` og tankestrek `–`):** **0,40 % CER (99,60 % Edit Similarity)** — 8 av 9 linjer helt eksakte (alle krevende ord som `oppmerksomhet`, `meldinger`, `finnes`, `stille`, `i rommet`, `fungerer`, `millimeter`, `spiller`, `lille`, `i gang`, `fullt` er 100 % riktige; 1 duplisert ordstart i linje 8).
- **Matriseoppgave med nummererte lister og inline KaTeX** (`1.`, `2.`, `3.`, `2×2`-matriser `A`, `B`, `M`, `A \cdot B`, `\det(A)`, `A^{-1}`, `λ`): **alle 3 matriser, formler og lister riktige** (1 enkelt tegnavvik i tekst: `tilhørende → tilhorende`, pluss manglende komma mellom `A` og `B`).
- **Punkt-, bokstav- og nummererte lister (`•`, `-`, `a)`, `1.`):** **4 av 4 linjer eksakt** på syntetisk test.

Fullstendige tall og rådata per stratum ligger i [reports/test_evaluation_summary.json](reports/test_evaluation_summary.json), [reports/test_per_stratum_metrics.csv](reports/test_per_stratum_metrics.csv), [reports/self_feedback_history.json](reports/self_feedback_history.json) og [reports/training_history.json](reports/training_history.json).

---

## Kjente begrensninger og videre arbeid

Siden dette fortsatt er **arbeid under utvikling**, har løsningen flere tydelige begrensninger:

- **Store 2D-matriser og sjeldne operatorer:** `matrix` (`74,2 % EM`, `1,39 % CER`) — særlig tette `3×3`-matriser i liten skrift — samt sjeldne Unicode-operatorer i `operators_relations` (`75,0 % EM`, `3,82 % CER`) har fortsatt tydelig forbedringspotensial.
- **Liten skrift og sterkt komprimerte/uskarpe skjermbilder:** `14 px` har nådd `79,9 % EM` (`1,97 % CER`), men sterkt nedskalerte/komprimerte skjermbilder får fortsatt enkeltbokstavfeil (`ø → o`, `l → i`, `r → k`).
- **Ingen språkmodell eller etterkorreksjon:** Dekoderen leser rent tegn-for-tegn uten ordbok/LM, så sjeldne ord eller tett tekst i lav oppløsning korrigeres ikke lingvistisk.
- **Enkel layoutsegmentering:** `layout.py` håndterer én-kolonnes skjermbilder, avsnitt, lister og sentrerte matteformler, men ikke flerkolonnes dokumenter, komplekse tabeller, skjeve fotoskanninger eller håndskrift.
- **Kun syntetiske treningsdata (foreløpig):** Modellen er kun trent på syntetiske utklipp fra 10 frie skrifttyper + KaTeX, og vil kreve både bredere fontsett og ekte skannede/fotograferte data for produksjonskvalitet.

---

## Hva som er implementert så langt

- **10 utbredte fri-lisens skrifttyper** (hver med 4 ekte statiske `Regular`, `Bold`, `Italic`, `BoldItalic` TTF-filer, se [fonts/LICENSES.md](fonts/LICENSES.md)):
  1. **Roboto** (*SIL OFL 1.1*)
  2. **Open Sans** (*SIL OFL 1.1*)
  3. **Noto Sans** (*SIL OFL 1.1*)
  4. **Noto Serif** (*SIL OFL 1.1*)
  5. **DejaVu Sans** (*Bitstream Vera / DejaVu Free License*)
  6. **Inter** (*SIL OFL 1.1*)
  7. **Lato** (*SIL OFL 1.1*)
  8. **Ubuntu** (*Ubuntu Font Licence 1.0*)
  9. **DejaVu Serif** (*Bitstream Vera / DejaVu Free License*)
  10. **STIX General** (*SIL OFL 1.1*)
  - Pluss **KaTeX Computer Modern** (`KaTeX_Main`, `KaTeX_Math-Italic`, `KaTeX_Size2`, *SIL OFL 1.1*) og `fontTools`-verifisert glyf-fallback (**0 manglende bokser / tofu**).
- **Alle $2^3 = 8$ kombinasjoner av fet, kursiv og understrek** på tvers av 5 skriftstørrelser (`14, 18, 24, 30, 38 px`).
- **Alle 55 greske symboler** (24 store `Α–Ω`, 25 små inkl. slutt-sigma `α–ω, ς`, samt 6 matematiske varianter `ϵ, ϑ, ϕ, ϖ, ϱ, ϰ`) på tvers av fonter, størrelser og alle 8 stiler.
- **7 kategorier 2D-matematikk** (enkelt-/kurveintegral `\int`/`\oint`, flerintegraler `\iint`/`\iiint`/`\iiiint`/`\idotsint` + lukkede sirkelintegraler `\oiint`/`\oiiint`, vektoranalyse [Stokes, Gauss, Green, gradient, divergens, curl/rot, Laplace, Maxwell, Jacobi], matriser inkl. funksjonsmatriser, vektorer, brøker og operatorer/relasjoner) på tvers av størrelser og alle 8 stiler.
- **2D ResNet-CNN (`6×96`, `stride_h=16, stride_w=4`, 8,02M parametre) + Transformer Encoder-Decoder (3E/4D, `ff=1024`) + `ModelEMA`** med hjelpehoder for domene, skrifttype og stil (`fet`, `kursiv`, `understrek`), fullt bakoverkompatibel med eldre `4×96`- og `6×48`-sjekkpunkter.
- **Dokument-layoutsegmentering (`layout.py`)** med fjerning av vindusrammer, linje-/avsnittsdeteksjon, tab-/listesplitting (`1.`, `2.`, `•`, `-`, `a)`), balansert DP-ordoppdeling, sammenslåing av integral-grenser og sentrert matteformel-deteksjon.
- **Windows Tkinter Test-GUI (`run_gui.py` / `start_ocr_gui.bat`)** med direkte `Ctrl+V`-innliming fra utklippstavlen (`Win+Shift+S`), mørk-modus auto-invertering, layout-overlegg og beam search.

![10 frie skrifttyper × 8 stilkombinasjoner](reports/font_style_matrix.png)

![Alle 55 greske symboler og 2D matematiske uttrykk](reports/greek_and_math_showcase.png)

---

## Stratifisert treningsmetodikk (1 080 fine strata)

Datasettet bygges med streng **70 % treningsdata / 15 % verifiseringsdata (validering) / 15 % testdata** innenfor hvert eneste stratum:

| Domene | Stratum-definisjon | Antall strata |
| :--- | :--- | :---: |
| **Tekst** | `text\|<font>\|sz<størrelse>\|b<0/1>_i<0/1>_u<0/1>` | $10 \times 5 \times 8 = 400$ |
| **Greske symboler** | `greek\|<font>\|sz<størrelse>\|b<0/1>_i<0/1>_u<0/1>` | $10 \times 5 \times 8 = 400$ |
| **Matematikk** | `math\|<underkategori>\|sz<størrelse>\|b<0/1>_i<0/1>_u<0/1>` | $7 \times 5 \times 8 = 280$ |
| **Totalt** | Alle 10 fonter, 5 størrelser, 8 stiler, gresk og 2D-matte | **1 080 strata** |

- **Zero leakage:** Tekst-, matte- og sammensatte greske uttrykk partisjoneres deterministisk via SHA-256 hash-bøtter (70/15/15) og revideres automatisk i `audit_stratification()`.
- **Treningsisolert preprosessering:** Tokeniserer-vokabular (`OCRTokenizer.fit`) og pikselnormalisering beregnes utelukkende på treningssplitten.
- **Trenings-eksklusiv augmentering:** Størrelsesbevisst rotasjon, posisjonsjitter, ClearType-gamma, belysningsgradient, sensornøy og nedskalerings-uskarphet legges kun på treningsdata; validering og test rendres rent og deterministisk.
- **`StratifiedBatchSampler` + adaptiv re-vekting + EM+TER Self-Feedback:** Hver mini-batch balanserer alle domener og strata, kombinert med lukket self-feedback-trening som automatisk miner vanskelige prober på feilende strata.

---

## Installasjon og kjøring

> **Merk:** Genererte treningsbilder (`data/`), nedlastede `.ttf`-filer (`fonts/*/*.ttf`) og trente modellvekter (`checkpoints/*.pt`) er utelatt fra Git for å holde repoet lett. Alt reproduseres lokalt med kommandoene under.

```powershell
# 1. Opprett virtuelt miljø og installer prosjektet (for NVIDIA CUDA GPU, installer CUDA-utgaven av PyTorch først)
python -m venv .venv
.\.venv\Scripts\pip.exe install -e .
# Valgfritt for NVIDIA CUDA GPU (f.eks. cu128):
# .\.venv\Scripts\pip.exe install torch --index-url https://download.pytorch.org/whl/cu128

# 2. Last ned alle 10 fri-lisens skrifttyper + KaTeX Computer Modern
.\.venv\Scripts\python.exe -m ocr_strata.cli download-fonts

# 3. Generer stratifisert datasett (21 600 bilder = 1 080 strata × 20) og revider 0 lekkasje
.\.venv\Scripts\python.exe -m ocr_strata.cli generate --samples-per-stratum 20 --seed 42
.\.venv\Scripts\python.exe -m ocr_strata.cli inspect-strata

# 4. Tren 6x96-modellen (8,02M + EMA), kjør målrettet self-feedback og evaluer på hold-out testsett
.\.venv\Scripts\python.exe -m ocr_strata.cli train --epochs 35 --batch-size 64 --lr 9e-4
.\.venv\Scripts\python.exe -m ocr_strata.cli self-feedback --rounds 5 --probes-per-round 2800 --epochs-per-round 2 --lr 1.5e-4
.\.venv\Scripts\python.exe -m ocr_strata.cli evaluate --split test --batch-size 64 --bootstrap 300

# Eller kjør hele pipelinen i ett steg:
.\.venv\Scripts\python.exe -m ocr_strata.cli run-all --samples-per-stratum 20 --epochs 35

# 5. Kjør OCR på et bilde eller start Windows Tkinter Test-GUI (Win+Shift+S -> Ctrl+V)
.\.venv\Scripts\python.exe -m ocr_strata.cli infer --image skjermbilde.png --beam-size 4 --document
.\.venv\Scripts\python.exe -m ocr_strata.cli gui
# eller kjør: .\.venv\Scripts\python.exe run_gui.py

# 6. Kjør hele testsuiten (24 enhetstester)
.\.venv\Scripts\pytest.exe -v
```

---

## Prosjektstruktur

```text
modernOCR/
├── fonts/
│   └── LICENSES.md            # Lisensoversikt for alle 10 frie fonter + KaTeX (TTF lastes ned via CLI)
├── reports/                   # Evalueringsrapporter, treningshistorikk, per-stratum CSV og grafer
├── scripts/
│   └── download_fonts.py      # Reproduserbar nedlasting og fontTools glyf-revisjon
├── src/ocr_strata/
│   ├── config.py              # 10 fonter + KaTeX, 8 stiler, 5 størrelser, 1 080 strata, modellkonfig (6×96)
│   ├── symbols.py             # Latin+norsk, tankestrek, punkttegn, alle 55 greske og mattesymboler
│   ├── fonts.py               # FontManager med cmap-verifisert fallback + KaTeX-kursiv (0 manglende glyfer)
│   ├── math_renderer.py       # 2D Math AST + Pillow-rendrer (flerintegraler, sirkelintegraler, matrise, vektor, brøk)
│   ├── renderer.py            # Lerret-komposisjon og størrelsesbevisst trenings-eksklusiv OCR-augmentering
│   ├── corpus.py              # Hash-partisjonerte generatorer for tekst, lister, inline-matte, gresk og 2D-matte
│   ├── layout.py              # 2D dokumentsegmentering (vinduskant-fjerning, linjer, lister, sentrert matte)
│   ├── strata.py              # Stratifisert datasettbygger, lekkasjerevisor og StratifiedBatchSampler
│   ├── tokenizer.py           # Atomær tekst/gresk/LaTeX-tokeniserer (tilpasset kun på treningsdata)
│   ├── dataset.py             # PyTorch Dataset med RAM-caching og trenings-eksklusiv normalisering
│   ├── model.py               # 2D ResNet-CNN (6×96) + 2D PE + Transformer (3E/4D, 8,02M) + ModelEMA
│   ├── metrics.py             # CER, TER, Exact Match, 95 % bootstrap CI, forvirringsmatrise, per-stratum CSV
│   ├── trainer.py             # Treningssløyfe (CUDA bfloat16 AMP, ModelEMA, cosine LR, beam search, dokument-OCR)
│   ├── self_feedback.py       # Lukket EM+TER-fokusert self-feedback-trening med ModelEMA
│   ├── visualize.py           # Font/stil-matrise, gresk/matte-galleri, trenings- & self-feedback-kurver
│   ├── gui.py                 # Windows Tkinter OCR Test-GUI med Ctrl+V utklippstavle og layout-visning
│   └── cli.py                 # CLI (download-fonts, generate, inspect-strata, train, self-feedback, evaluate, infer, gui)
├── tests/                     # 24 pytest-tester for fonter, rendring, layout, strata, EMA, self-feedback og pipeline
├── run_gui.py                 # Hurtigstarter for Tkinter-GUI
├── start_ocr_gui.bat          # Windows dobbeltklikk-starter for GUI
├── pyproject.toml
└── requirements.txt
```
