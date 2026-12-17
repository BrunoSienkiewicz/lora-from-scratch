# LoRA od środka: kategoryzacja filmów YouTube małym modelem językowym

Projekt zespołowy (Janek & Bruno) z przedmiotu **GSN 26Z**, temat 14. Samodzielnie implementujemy **LoRA** (Low-Rank Adaptation) i sprawdzamy, ile jakości da się zachować, ucząc ułamek parametrów modelu **OPT-125M** w zadaniu klasyfikacji filmów YouTube po tytule i opisie.

Cel zajęć to **zrozumienie PEFT przez własną implementację**, nie użycie biblioteki. Ocena zależy głównie od tego, czy umiemy wyjaśnić ustnie, co robi nasz kod (patrz [docs/PLAN.md](docs/PLAN.md)).

## Spis treści

- [Projekt w skrócie](#projekt-w-skrócie)
- [LoRA w pięć minut](#lora-w-pięć-minut)
- [Dane](#dane)
- [Model i baseline](#model-i-baseline)
- [Szybki start](#szybki-start)
- [Struktura repozytorium](#struktura-repozytorium)
- [Konfiguracja i eksperymenty](#konfiguracja-i-eksperymenty)
- [Dokumentacja](#dokumentacja)
- [Autorzy](#autorzy)
- [Literatura](#literatura)

---

## Projekt w skrócie

| | |
|---|---|
| **Zadanie** | Klasyfikacja filmu YouTube do jednej z 6 kategorii na podstawie tytułu i początku opisu |
| **Kategorie** | Music, Gaming, Entertainment, Science & Technology, Sports, News & Politics |
| **Dane** | Podzbiór *Trending YouTube Video Statistics* (US/GB/CA): 12 000 train (2 000/klasę, w tym 30,7 % oversamplingu w klasach z niedoborem) / 1 800 val / 1 800 test (po 300/klasę, wyłącznie unikalne filmy; patrz [docs/split_report.md](docs/split_report.md)) |
| **Model** | `facebook/opt-125m` (decoder, causal) + liniowa głowica klasyfikacyjna |
| **Baseline** | *head-only*: backbone zamrożony, uczymy tylko głowicę |
| **Rozszerzenie** | Własny `LoRALinear` w `q_proj`/`v_proj` (oraz inne warstwy w ablacji) |
| **Pytania badawcze** | Ile jakości daje LoRA względem head-only? Jak wpływa ranga `r`? Które warstwy opłaca się adaptować? Ile to kosztuje (parametry, czas, VRAM)? |
| **Sprzęt** | 1 GPU (Colab/Kaggle T4), mixed precision `16-mixed` |
| **Terminy** | Oddanie baseline'u **18.12** (EOD), obrona P3 **21.12**. Oddanie rozszerzenia **22.01** (EOD), obrona P4 **25.01** |

Wynik negatywny jest akceptowalny (LoRA nie musi pobić baseline'u), jeśli eksperyment jest poprawny i potrafimy go przeanalizować.

---

## LoRA w pięć minut

Pełny fine-tuning uczy każdą wagę modelu, więc dla każdej z nich trzeba trzymać gradient i dwa stany optymalizatora AdamW. LoRA **zamraża** pretrenowaną macierz `W` i uczy tylko niskorangową poprawkę:

```
h = W x + (alpha / r) · B A x

W : [d_out, d_in]   zamrożona (pretrenowana)
A : [r,     d_in]   trenowalna, init  A ~ N(0, 0.01²)
B : [d_out, r]      trenowalna, init  B = 0
r << d              ranga poprawki
```

Dlaczego to ma sens:

- **Start identyczny z modelem pretrenowanym.** `B = 0`, więc `ΔW = (alpha/r)·BA = 0` i na początku `h = W x`. Trening zaczyna się od wiedzy modelu, nie od szumu.
- **Mało parametrów.** Zamiast `d_in · d_out` uczymy `r · (d_in + d_out)`.
- **Zero narzutu po treningu.** Poprawkę można wcielić do wag: `W' = W + (alpha/r)·BA`. Model ma wtedy tę samą architekturę i te same FLOPs co oryginał.
- **Skalowanie `alpha / r`.** Dzięki niemu zmiana rangi nie zmienia drastycznie wielkości poprawki. W ablacji rangi trzymamy `alpha / r = 2`, czyli `alpha = 2r`.

### Kształty tensorów w `LoRALinear.forward`

```
x          [B, T, d_in]
base(x)    [B, T, d_out]        # W x + bias, zamrożone
x @ A^T    [B, T, r]            # projekcja w dół
… @ B^T    [B, T, d_out]        # projekcja w górę
wynik      base(x) + (alpha/r) · (x @ A^T @ B^T)
```

### Rachunek parametrów dla OPT-125M

OPT-125M ma 12 bloków decodera, `hidden = 768`, FFN `768 → 3072 → 768`, łącznie ok. **125 mln** parametrów. Przy LoRA w `q_proj` i `v_proj` (każda 768 × 768) w 12 blokach:

| Ranga `r` | Parametry LoRA (`12 · 2 · r · 1536`) | % całego modelu |
|---:|---:|---:|
| 2 | 73 728 | ok. 0,06 % |
| 4 | 147 456 | ok. 0,12 % |
| 8 | 294 912 | ok. 0,24 % |
| 16 | 589 824 | ok. 0,47 % |

Do tego dochodzi głowica klasyfikacyjna (`768 · 6 + 6 = 4 614` parametrów), która jest trenowana zawsze. Te liczby służą jako **kontrola poprawności**: `count_parameters` / `get_param_stats` muszą je odtworzyć.

---

## Dane

- **Źródło:** *Trending YouTube Video Statistics* (Kaggle). Pola, których używamy: `title`, `description`, `category_id` (mapowanie na nazwę z plików `*_category_id.json`), `video_id`.
- **Wejście modelu:** jeden ciąg tekstowy `[TITLE] <tytuł> [DESC] <początek opisu>`. Znaczniki to zwykły tekst, nie dodajemy ich do słownika tokenizera. Tytuł jest przed opisem, więc przy ucięciu do `max_length = 128` tokenów traci się koniec opisu, nie tytuł.
- **Czyszczenie:** usuwamy adresy URL i surowe tagi HTML, normalizujemy białe znaki.
- **Etykieta:** jedna z 6 kategorii, mapowanie `nazwa → id` zapisane raz i współdzielone przez wszystkie eksperymenty.
- **Zrównoważenie i split:** podział stratyfikowany na 2 000 train / 300 val / 300 test na każdą z 6 kategorii (łącznie 12 000 / 1 800 / 1 800). Klasy z nadwyżką są podpróbkowane, a klasy z niedoborem (`Gaming`, `Science & Technology`, `Music`, `Sports`) uzupełniane przez oversampling wyłącznie w `train` (30,7 % zbioru treningowego); `val` i `test` zawierają wyłącznie unikalne filmy (szczegóły: [docs/split_report.md](docs/split_report.md)).
- **Split deterministyczny:** `seed = 42`, zapisany w `splits/splits.json` (lista `video_id` na split) i wspólny dla baseline'u i wszystkich runów LoRA. Dzięki temu porównania są uczciwe.
- **Brak wycieku:** zbiór *Trending* zawiera ten sam film wielokrotnie (kolejne dni w trendach, kilka krajów). Dlatego **deduplikujemy po `video_id` przed splitem**, a split robimy po `video_id`. Bez tego ten sam film trafiłby do train i test, a metryki byłyby zawyżone.
- **Języki:** OPT jest modelem angielskim. Używamy plików krajów anglojęzycznych (US, GB, CA). Kategorie, w których zabraknie 2 000 unikalnych filmów, trzeba rozwiązać przed startem (patrz [docs/PLAN.md](docs/PLAN.md)).

---

## Model i baseline

### `OPTClassifier`

```
input_ids [B, T] ─┐
attention_mask    ├─► OPT-125M (backbone) ─► last_hidden_state [B, T, 768]
[B, T]           ─┘                                 │
                          pooling: wektor ostatniego NIE-paddingowego tokenu
                                                    ▼
                                             pooled [B, 768]
                                                    │
                                     nn.Linear(768, 6) (głowica)
                                                    ▼
                                           logits [B, 6]
```

- **Dlaczego ostatni token, a nie `[CLS]`?** OPT to decoder z maską przyczynową: token widzi tylko tokeny sprzed siebie, więc dopiero **ostatni** token „widział" cały tekst. Tokenu `[CLS]` OPT nie ma.
- **Padding.** Tokenizer OPT domyślnie dopełnia z prawej. Indeks ostatniego realnego tokenu liczymy jako `attention_mask.sum(dim=1) - 1` i pobieramy po nim wektor z `[B, T, 768]`. Przy paddingu z prawej tokeny pad nie wpływają na wcześniejsze (maska przyczynowa), więc to jest poprawne. Nie używamy `hidden[:, -1]`, bo to byłby często token pad.
- **Strata:** `CrossEntropyLoss` na logitach (wewnątrz softmax), etykiety `[B]` jako indeksy klas. Klasyfikacja wieloklasowa z jedną poprawną klasą.

### Tryby uczenia

| Tryb | Trenowane parametry | Rola |
|---|---|---|
| `head_only` | tylko głowica (4 614) | **Baseline.** Dolny punkt odniesienia |
| `lora` | macierze `A`, `B` w wybranych warstwach + głowica | **Rozszerzenie** |
| `full` | cały model (ok. 125 mln) | Górna granica kosztu (jeden kontrolny run) |

W trybie `lora` backbone jest zamrożony, a **głowica pozostaje trenowalna**: bez niej nie byłoby czego uczyć na wyjściu.

### `LoRALinear`: wymagania

- zamrożone `W` (i bias), trenowalne `A` i `B`, init `A ~ N(0, 0.01²)`, `B = 0`,
- skalowanie `alpha / r`, opcjonalny dropout na wejściu poprawki (domyślnie 0,05),
- `merged_weight()` zwraca `W + (alpha/r)·BA`, a `merge_lora(model)` podmienia każdy `LoRALinear` z powrotem na `nn.Linear` z wagą scaloną,
- brak zależności od `peft` w kodzie źródłowym.

Uwaga: oryginalny artykuł inicjalizuje `A` metodą Kaiming. My używamy `N(0, 0.01²)`, zgodnie ze szkicem z materiałów kursu. Wynik jest równoważny pod względem własności `ΔW = 0` na starcie.

---

---

## Szybki start

Wymagania: Python ≥ 3.10, [`uv`](https://docs.astral.sh/uv/), do treningu GPU (T4 na Colab/Kaggle). Środowisko trzymaj poza chmurą synchronizowaną plików.

```bash
git clone https://github.com/BrunoSienkiewicz/lora-from-scratch.git
cd lora-from-scratch
uv sync --extra dev
uv run pytest
```

Do treningu potrzebne są: `wandb login` i dane z Kaggle (`~/.kaggle/kaggle.json`). Klucze trzymaj w lokalnym `.env` (jest w `.gitignore`). Bez W&B użyj `logger.mode=offline` (później `wandb sync`) albo `logger.mode=disabled`.

Polecenia (uruchamiaj z katalogu głównego repozytorium):

```bash
uv run python scripts/train.py experiment=e0_baseline                  # baseline head-only (T4)
uv run python scripts/train.py -m experiment=e0_baseline_sweep         # strojenie LR × batch_size
uv run python scripts/train.py -m experiment=e0_baseline_seeds         # 3 seedy kontrolne
uv run python scripts/train.py trainer=debug_cpu logger.mode=disabled  # szybki test na CPU
uv run python scripts/eval.py experiment=e0_baseline ckpt_path=<.ckpt> # ewaluacja i macierz pomyłek
```

Każdy run zapisuje w `outputs/<data>/<czas>/` (przy `-m`: `multirun/...`) najlepszy checkpoint według `val/f1` (tylko trenowane wagi), `results.json` z metrykami i kosztem oraz `confusion_matrix.{json,png}`. Reprodukcja na Colabie: [notebooks/run_colab.ipynb](notebooks/run_colab.ipynb). Ablacje LoRA (`-m lora.rank=2,4,8,16`) ruszą po J2.1–J2.2.

Zmierzone liczby (czas, VRAM) zbieramy wyłącznie na GPU T4. CPU służy tylko do debugowania.

## Struktura repozytorium

```text
configs/      konfiguracje Hydra (data, model, lora, trainer, logger, experiment)
splits/       splits.json: deterministyczny split (seed 42) po video_id
src/data/     YouTubeDataModule, czyszczenie tekstu
src/models/   OPTClassifier, LoRALinear, wstrzykiwanie i scalanie LoRA
src/training/ LitVideoClassifier, metryki
src/callbacks/ profilowanie (VRAM, czas), logowanie błędów
src/analysis/ analiza błędów, eksport wyników z W&B
scripts/      entrypointy: train.py, eval.py
tests/        testy (pytest, torchtest2, parytet z peft)
notebooks/    notebooki (wprowadzenie, reprodukcja na Colabie)
docs/         PLAN.md: harmonogram, kontrakty, ocena
```

## Konfiguracja i eksperymenty

Wszystkie parametry są w konfiguracjach Hydra, a seria ablacji to jedno polecenie z `-m`. Runy trafiają do projektu W&B `youtube-lora-opt125m` w grupach `baseline-head-only`, `ablation-rank`, `ablation-targets` z tagami `stage`, `rank`, `targets`, `seed`. Szczegóły planu eksperymentów: [docs/PLAN.md](docs/PLAN.md).

## Dokumentacja

[docs/PLAN.md](docs/PLAN.md): plan eksperymentów, metryki i hiperparametry, stos technologiczny, kontrakty interfejsów, harmonogram i podział zadań, zasady pracy, kryteria oceny, decyzje i ryzyka.

## Autorzy

Bruno Sienkiewicz i Janek (GSN 26Z, temat 14, praca w parze).

## 14. Literatura

- Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models* (2021), arXiv:2106.09685
- Zhang et al., *OPT: Open Pre-trained Transformer Language Models* (2022), arXiv:2205.01068

