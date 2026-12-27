# ModernOCR (`ocr_strata_trainer`)

> [!NOTE]
> **Status: Tidlig prototype — nettopp påbegynt arbeid (Work in Progress).**
> Dette prosjektet er i en tidlig eksperimentell fase og er **ikke perfekt eller produksjonsklart**. Modellen (4,86M parametre) er trent fra bunnen av i noen titalls minutter på én enkelt bærbar GPU (RTX 4060) utelukkende på syntetisk stratifiserte data. Resultatene under viser et lovende første steg, men det gjenstår mye arbeid på liten skrift, uskarpe bilder, store matriser, greske varianter, flerkolonnes layout og generell robusthet (se [Kjente begrensninger og videre arbeid](#kjente-begrensninger-og-videre-arbeid)).

Python 3-prosjekt for **stratifisert opptrening og evaluering av en egenutviklet 2D OCR-modell** (`2D ResNet-CNN` + `2D Sinusoidal PE` + `Transformer Encoder-Decoder`) med støtte for tekst på norsk/engelsk, alle 55 greske symboler, 2D-matematikk, nummererte/unummererte lister og et lokalt Windows Tkinter-GUI for direkte skjermbildetesting (`Ctrl+V`).

---

## Foreløpige resultater (Iterasjon 4 — `4×96`, 1 080 strata inkl. Flerintegraler & Vektoranalyse + Self-Feedback)

### 1. Hold-out testsett (3 240 usette testbilder over alle 1 080 strata)

Testsettet er strengt isolert med **0 % innholdslekkasje** på tekst og matematikk (SHA-256 hash-partisjonert 70 / 15 / 15 splitt, verifisert i `audit_stratification`), og inkluderer alle 10 skrifttyper, 5 skriftstørrelser (`14–38 px`), alle 8 stilkombinasjoner (`fet`, `kursiv`, `understrek`), alle 55 greske symboler og 7 matematiske underkategorier (inkludert trippel-/firedobbelintegraler, lukkede sirkelintegraler og vektoranalyse).

| Metrikk (Hold-out Test) | Iterasjon 1 (`6×48`) | Iterasjon 2 (`4×96`) | Iterasjon 3 (`4×96` + SF) | Iterasjon 4 (`4×96`, 1 080 strata + Vektoranalyse + SF) | 95 % Bootstrap KI |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Exact Match (alle strata)** | 68,27 % | 74,10 % | 76,19 % | **77,04 %** | `[75,59 %, 78,61 %]` |
| **CER (Character Error Rate)** | 3,64 % | 3,21 % | 2,60 % | **2,26 %** | `[2,04 %, 2,47 %]` |
| **TER (Token Error Rate)** | 4,33 % | 3,58 % | 2,91 % | **2,76 %** | `[2,49 %, 3,01 %]` |
| **Normalisert Edit Similarity** | 95,21 % | 96,16 % | 96,73 % | **96,85 %** | — |
| **Hjelpehoder (Domene / Fet / Kursiv / Understrek)** | 99,2 / 95,8 / 94,2 / 99,9 % | 99,2 / 97,1 / 96,2 / 99,9 % | 99,3 / 97,0 / 96,2 / 99,9 % | **99,4 / 97,4 / 96,3 / 99,9 %** | — |

#### Resultater per domene og underkategori (3 240 testbilder — Iterasjon 4)

| Kategori | Antall | CER | TER | Exact Match | Edit Similarity |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Tekst** (10 fonter × 5 str × 8 stiler) | 1 200 | **1,90 %** | **2,00 %** | **84,00 %** | 98,13 % |
| **Gresk** (alle 55 symboler × 10 fonter × 5 str × 8 stiler) | 1 200 | 6,08 % | 6,02 % | 64,50 % | 94,98 % |
| **Matematikk (samlet — 7 kategorier)** | 840 | **1,31 %** | **1,92 %** | **85,00 %** | 97,70 % |
| └ Integral (`\int`, `\oint` lukket linjeintegral) | 120 | **0,35 %** | **0,44 %** | **96,67 %** | 99,54 % |
| └ Brøk (`\frac`, deriverte, partiellderiverte) | 120 | **0,29 %** | **0,41 %** | **95,00 %** | 99,50 % |
| └ Flerintegraler (`\iint`, `\iiint`, `\iiiint`, `\idotsint`, `\oiint`, `\oiiint`) | 120 | **0,24 %** | **0,33 %** | **93,33 %** | 99,64 % |
| └ Vektoranalyse (`vector_calculus`: Stokes, Gauss, Green, grad/div/curl/rot, Laplace, Maxwell) | 120 | **0,41 %** | **0,62 %** | **87,50 %** | 98,99 % |
| └ Vektor (`\vec`, `\overrightarrow`, `\hat`, `\nabla`) | 120 | **1,02 %** | **2,00 %** | **82,50 %** | 96,45 % |
| └ Operatorer og relasjoner (`\sum`, `\prod`, `\lim`, `\sqrt`, mengdelære) | 120 | 4,66 % | 4,26 % | 74,17 % | 93,82 % |
| └ Matrise (`2×2`, `3×3`, `2×3`, determinanter) | 120 | 2,92 % | 5,51 % | 65,83 % | 95,94 % |

#### Resultater per skriftstørrelse (på tvers av alle domener og 8 stiler)

| Skriftstørrelse | Antall | CER | TER | Exact Match |
| :---: | :---: | :---: | :---: | :---: |
| `14 px` | 624 | **4,37 %** | **5,20 %** | **58,49 %** |
| `18 px` | 624 | **2,71 %** | **3,14 %** | **72,28 %** |
| `24 px` | 624 | **1,83 %** | **2,09 %** | **81,89 %** |
| **`30 px`** *(toppunkt)* | 624 | **1,47 %** | **1,51 %** | **88,30 %** |
| `38 px` | 624 | **2,57 %** | **2,55 %** | **79,97 %** |

![Trenings- og valideringskurver](reports/training_curves.png)

![Lukket self-feedback-trening (6 runder, 15 600 prober)](reports/self_feedback_curves.png)

![Stratifisert testytelse over 1 040 strata](reports/test_strata_performance.png)

### 2. Foreløpige stikkprøver på ekte Windows-skjermbilder (flerlinsje dokumentmodus)

Testet direkte med `infer_document_image(..., beam_size=4)` uten etterprosessering eller ekstern språkmodell:

- **Norsk prosatekst (9 linjer, 640 tegn, dobbeltkonsonanter `ll`/`nn`/`mm` og tankestrek `–`):** **0,13 % CER** (639 av 640 tegn riktige; 8/9 linjer helt eksakte, 1 gjenværende feil: `oppmerksomhet → oppnerksomhet`).
- **Matriseoppgave med nummererte lister og inline KaTeX** (`1.`, `2.`, `3.`, `2×2`-matriser `A`, `B`, `M`, `A \cdot B`, `\det(A)`, `A^{-1}`, `λ`): **10 av 10 linjer eksakt**.
- **Integraloppgave med norsk tekst og sentrert KaTeX-formel (`\int (3x^{2} - 4x + 5) dx`):**
  - *Skarpt skjermbilde:* 5 av 6 linjer samt formelen **100 % eksakt** (kun ett manglende mellomrom i `Si ifra → Sifra`).
  - *Uskarpt/nedskalert skjermbilde med mørk vinduskant:* Vinduskanten strippes automatisk og **linje 2–6 inkl. integralformelen er 100 % eksakte**, men liten/uskarp topplinje har fortsatt enkelte bokstavfeil (`Her → Hør`, `lettere → kettere`, `eller → eiler`).
- **Punkt-, bokstav- og nummererte lister (`•`, `-`, `a)`, `1.`):** **4 av 4 linjer eksakt** på syntetisk test.

Fullstendige tall og rådata per stratum ligger i [reports/test_evaluation_summary.json](reports/test_evaluation_summary.json), [reports/test_per_stratum_metrics.csv](reports/test_per_stratum_metrics.csv), [reports/self_feedback_history.json](reports/self_feedback_history.json) og [reports/training_history.json](reports/training_history.json).

---

## Kjente begrensninger og videre arbeid

Siden dette er **nettopp påbegynt arbeid**, har løsningen flere tydelige begrensninger:

- **Liten skrift og komprimerte/uskarpe skjermbilder:** `14 px`-stratumet har fortsatt 4,4 % CER (58,5 % Exact Match), og sterkt nedskalerte skjermbilder får bokstavforvekslinger.
- **Komplekse 2D-matriser og greske symboler:** Store `3×3`-matriser (70,0 % EM samlet for matriser) og visuelt nære greske symboler/homoglyfer (66,5 % EM) trenger bedre 2D-oppløsning og mer variert trening.
- **Ingen språkmodell eller etterkorreksjon:** Dekoderen leser rent tegn-for-tegn uten ordbok/LM, så sjeldne eller lange ord kan miste/bytte enkeltbokstaver (f.eks. `oppmerksomhet → oppnerksomhet`).
- **Enkel layoutsegmentering:** `layout.py` håndterer én-kolonnes skjermbilder, avsnitt, lister og sentrerte matteformler, men ikke flerkolonnes dokumenter, komplekse tabeller, skjeve fotoskanninger eller håndskrift.
- **Kun syntetiske treningsdata (foreløpig):** Modellen er kun trent på syntetiske utklipp fra 10 frie skrifttyper + KaTeX, og vil kreve både bredere fontsett, ekte skannede data og større arkitektur for produksjonskvalitet.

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
- **7 kategorier 2D-matematikk** (enkelt-/kurveintegral `\int`/`\oint`, flerintegraler `\iint`/`\iiint`/`\iiiint`/`\idotsint` + lukkede sirkelintegraler `\oiint`/`\oiiint`, vektoranalyse [Stokes, Gauss, Green, gradient, divergens, curl/rot, Laplace, Maxwell, Jacobi], matriser, vektorer, brøker og operatorer/relasjoner) på tvers av størrelser og alle 8 stiler.
- **2D CNN (`4×96`, `stride_w = 4`) + Transformer Encoder-Decoder** med hjelpehoder for domene, skrifttype og stil (`fet`, `kursiv`, `understrek`).
- **Dokument-layoutsegmentering (`layout.py`)** med fjerning av vindusrammer, linje-/avsnittsdeteksjon, tab-/listesplitting (`1.`, `2.`, `•`, `-`, `a)`), balansert DP-ordoppdeling og sentrert matteformel-deteksjon.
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

- **Zero leakage:** Tekst- og matteuttrykk partisjoneres deterministisk via SHA-256 hash-bøtter (70/15/15) og revideres automatisk i `audit_stratification()`.
- **Treningsisolert preprosessering:** Tokeniserer-vokabular (`OCRTokenizer.fit`) og pikselnormalisering beregnes utelukkende på treningssplitten.
- **Trenings-eksklusiv augmentering:** Rotasjon, posisjonsjitter, belysningsgradient, sensornøy og nedskalerings-uskarphet legges kun på treningsdata; validering og test rendres rent og deterministisk.
- **`StratifiedBatchSampler` + adaptiv re-vekting:** Hver mini-batch balanserer alle domener og strata, med automatisk oppvekting av vanskelige strata basert på validerings-TER.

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

# 3. Generer stratifisert datasett (20 800 bilder = 1 040 strata × 20) og revider 0 lekkasje
.\.venv\Scripts\python.exe -m ocr_strata.cli generate --samples-per-stratum 20 --seed 42
.\.venv\Scripts\python.exe -m ocr_strata.cli inspect-strata

# 4. Tren 4x96-modellen, kjør lukket self-feedback-trening og evaluer på hold-out testsett
.\.venv\Scripts\python.exe -m ocr_strata.cli train --epochs 35 --batch-size 64 --lr 1e-3
.\.venv\Scripts\python.exe -m ocr_strata.cli self-feedback --rounds 6 --probes-per-round 2600 --epochs-per-round 2 --lr 2e-4
.\.venv\Scripts\python.exe -m ocr_strata.cli evaluate --split test --batch-size 64 --bootstrap 300

# Eller kjør hele pipelinen i ett steg:
.\.venv\Scripts\python.exe -m ocr_strata.cli run-all --samples-per-stratum 20 --epochs 35

# 5. Kjør OCR på et bilde eller start Windows Tkinter Test-GUI (Win+Shift+S -> Ctrl+V)
.\.venv\Scripts\python.exe -m ocr_strata.cli infer --image skjermbilde.png --beam-size 4 --document
.\.venv\Scripts\python.exe -m ocr_strata.cli gui
# eller kjør: .\.venv\Scripts\python.exe run_gui.py

# 6. Kjør hele testsuiten (22 enhetstester)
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
│   ├── config.py              # 10 fonter + KaTeX, 8 stiler, 5 størrelser, 1 040 strata, modellkonfig
│   ├── symbols.py             # Latin+norsk, tankestrek, punkttegn, alle 55 greske og mattesymboler
│   ├── fonts.py               # FontManager med cmap-verifisert fallback (0 manglende glyfer)
│   ├── math_renderer.py       # 2D Math AST + Pillow-rendrer (integral, dobbelintegral, matrise, vektor, brøk)
│   ├── renderer.py            # Lerret-komposisjon og trenings-eksklusiv OCR-augmentering
│   ├── corpus.py              # Hash-partisjonerte generatorer for tekst, lister, inline-matte, gresk og 2D-matte
│   ├── layout.py              # 2D dokumentsegmentering (vinduskant-fjerning, linjer, lister, sentrert matte)
│   ├── strata.py              # Stratifisert datasettbygger, lekkasjerevisor og StratifiedBatchSampler
│   ├── tokenizer.py           # Atomær tekst/gresk/LaTeX-tokeniserer (tilpasset kun på treningsdata)
│   ├── dataset.py             # PyTorch Dataset med RAM-caching og trenings-eksklusiv normalisering
│   ├── model.py               # 2D ResNet-CNN (4x96, stride_w=4) + 2D PE + Transformer Encoder-Decoder
│   ├── metrics.py             # CER, TER, Exact Match, 95 % bootstrap CI, forvirringsmatrise, per-stratum CSV
│   ├── trainer.py             # Treningssløyfe (CUDA bfloat16 AMP, cosine LR, beam search, dokument-OCR)
│   ├── self_feedback.py       # Lukket self-feedback-trening (generer -> rendr -> OCR -> verifiser -> lær)
│   ├── visualize.py           # Font/stil-matrise, gresk/matte-galleri, trenings- & self-feedback-kurver
│   ├── gui.py                 # Windows Tkinter OCR Test-GUI med Ctrl+V utklippstavle og layout-visning
│   └── cli.py                 # CLI (download-fonts, generate, inspect-strata, train, self-feedback, evaluate, infer, gui)
├── tests/                     # 23 pytest-tester for fonter, rendring, layout, strata, self-feedback og modell-pipeline
├── run_gui.py                 # Hurtigstarter for Tkinter-GUI
├── start_ocr_gui.bat          # Windows dobbeltklikk-starter for GUI
├── pyproject.toml
└── requirements.txt
```
