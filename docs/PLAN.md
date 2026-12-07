# Plan projektu: LoRA od środka

Dokument roboczy zespołu (Janek i Bruno). Opis projektu, szybki start i struktura: [README.md](../README.md).

## 1. Plan eksperymentów

Wszystkie runy używają tego samego splitu, tego samego tokenizera, tej samej metryki i tego samego typu GPU.

| # | Seria | Konfiguracja | Runy | Grupa W&B |
|---|---|---|---|---|
| E0 | Baseline | head-only | 3 seedy | `baseline-head-only` |
| E1 | Ablacja rangi | `q_proj + v_proj`, `r ∈ {2, 4, 8, 16}`, `alpha = 2r` | 4 | `ablation-rank` |
| E2 | Ablacja warstw | dla najlepszego `r` z E1: `q`; `q+v`; `q+k+v+out_proj` (cały self-attention); opcjonalnie attention + FFN (`fc1`, `fc2`) | 3–4 | `ablation-targets` |
| E3 | Górna granica kosztu | pełny fine-tuning (100 % wag OPT) | 1 | `ablation-targets` |

Zasady:

- Wartość `q+v` w E2 to ten sam run co najlepszy z E1, więc nie liczymy go drugi raz.
- Różnice między rangami bywają małe. Dlatego po E1 najlepszą konfigurację i jej najbliższego konkurenta powtarzamy na 3 seedach, żeby odróżnić efekt od szumu.
- Strojenie LR i `batch_size` robimy **na zbiorze walidacyjnym** dla baseline'u (J1.4) i potem stosujemy tę samą siatkę dla LoRA. Zbioru testowego używamy tylko do raportowania końcowego.
- Po serii ablacji robimy analizę błędów (baseline vs najlepsza LoRA) oraz analizę kosztów (sekcja 2).

---

## 2. Metryki i hiperparametry

### Jakość

- **Accuracy** i **macro-F1** na teście. Macro-F1 uśrednia F1 po klasach bez ważenia, więc nie pozwala ukryć słabej klasy (np. Gaming). Zbiór jest zrównoważony, więc obie miary powinny być zbliżone. Duża różnica byłaby sygnałem problemu.
- Wybór najlepszego checkpointu: `val/f1`.
- Macierz pomyłek dla kategorii YouTube.

### Koszt

- liczba trenowanych parametrów i ich % (`trainable_params`, `trainable_pct`),
- czas epoki i czas całego treningu, przepustowość (`samples/sec`),
- szczytowe VRAM (`peak_vram_mb`, `torch.cuda.max_memory_allocated`),
- FLOPs/MACs (`fvcore`) dla baseline'u i LoRA przed i po scaleniu wag. Oczekujemy, że po `merge_lora` koszt równa się modelowi bazowemu.

### Domyślne hiperparametry (punkt startowy)

| Parametr | Wartość | Uwagi |
|---|---|---|
| Optymalizator | AdamW, `weight_decay = 0.0` | Optymalizator dostaje tylko parametry z `requires_grad=True` |
| Harmonogram LR | liniowy spadek, warmup 5 % | |
| Learning rate | siatka `{1e-4, 3e-4, 1e-3}` | head-only i LoRA: wyższy LR; `full`: ok. `2e-5` |
| Epoki | 3 | |
| Batch size | 32 | Dobrany do T4, zmieniany tylko wspólnie dla wszystkich runów |
| `max_length` | 128 | |
| Precyzja | `16-mixed` | T4 nie obsługuje bf16 |
| LoRA dropout | 0,05 | |
| Seed | 42 (+ 2 dodatkowe dla powtórzeń) | |

Wartości są punktem startu. Ostateczne ustala J1.4 i zapisuje w `configs/`.

### Dlaczego redukcja VRAM jest mniejsza niż redukcja liczby parametrów?

To pytanie z analizy J2.5, a jednocześnie typowe pytanie na obronie. LoRA oszczędza gradienty i stany AdamW tylko dla zamrożonych wag (te stany to ok. 2× rozmiar trenowanych parametrów). Natomiast:

- wagi modelu dalej leżą w pamięci w całości,
- **aktywacje** nadal trzeba przechowywać dla całej sieci, bo gradient musi przepłynąć wstecz przez wszystkie zamrożone warstwy do warstw z LoRA.

Dlatego VRAM spada wyraźnie mniej niż liczba trenowanych parametrów (0,24 % vs 100 %). J2.5 rozkłada pamięć na: wagi / stany optymalizatora / aktywacje.

---

## 3. Stos technologiczny

| Narzędzie | Właściciel | Rola |
|---|---|---|
| **PyTorch** | Janek | `OPTClassifier`, `LoRALinear`, wstrzykiwanie adapterów, scalanie wag |
| **PyTorch Lightning** | Bruno | `YouTubeDataModule` (dane) i `LitVideoClassifier` (pętla treningowa), `16-mixed`, callbacki profilujące |
| **Hydra** | Bruno (szkielet), Janek (modele) | Kompozycja konfiguracji YAML, serie ablacji jednym poleceniem (`-m` / multirun) |
| **Weights & Biases** | Bruno (dashboard), obaj (runy) | Metryki, VRAM, czas epoki, tabele błędów (`wandb.Table`) |
| **`torchtest2` + `jaxtyping`** | Janek | Testy niezmienników treningu (`W` zamrożone, `A`/`B` się zmieniają, brak `NaN`/`Inf`) i adnotacje kształtów `[B, T, d]` |
| **`peft`** | Janek | **Tylko w testach** jako wyrocznia: zgodność numeryczna z własnym `LoRALinear` przy identycznych wagach |
| **`fvcore`** | Janek | FLOPs/MACs: baseline vs LoRA, przed i po scaleniu |
| **`cleanlab`** | Bruno | Wykrywanie błędnych etykiet i niejednoznacznych opisów w analizie błędów |
| **`ruff`** | wspólnie | Formatowanie i lint |

---

## 4. Struktura repozytorium i kontrakty

### Układ katalogów i właściciele

Podział na katalogi z jednym właścicielem ma zapobiegać konfliktom w Gicie.

```text
lora-from-scratch/
├── configs/                  # Hydra
│   ├── config.yaml           # [wspólne] główny plik składający (defaults)
│   ├── data/                 # [Bruno]   youtube.yaml (ścieżki, split, tokenizer, max_len, batch_size)
│   ├── model/                # [Janek]   opt_head_only.yaml, opt_lora.yaml
│   ├── lora/                 # [Janek]   r2.yaml, r4.yaml, r8.yaml, r16.yaml, targets_*.yaml
│   ├── trainer/              # [Bruno]   colab_t4.yaml, debug_cpu.yaml
│   ├── logger/               # [Bruno]   wandb.yaml
│   └── experiment/           # [wspólne] presety (e0_baseline, e1_lora_r8, ...)
├── splits/splits.json        # [Bruno]   deterministyczny split (seed=42), w repo
├── src/
│   ├── data/                 # [Bruno]   datamodule.py (YouTubeDataModule), preprocessing.py
│   ├── models/               # [Janek]   backbone.py, lora_linear.py, lora_injector.py
│   ├── training/             # [Bruno]   lit_module.py (LitVideoClassifier), metrics.py
│   ├── callbacks/            # [Bruno]   profiling.py (VRAM, czas), error_logger.py (W&B Table)
│   └── analysis/             # [Bruno]   error_analysis.py (cleanlab), export_wandb_tables.py
├── tests/                    # [Janek]   test_baseline_torchtest2.py, test_lora_torchtest2.py,
│                             #           test_lora.py, test_peft_parity.py
├── scripts/                  # [Bruno]   train.py, eval.py (entrypointy Hydra)
├── notebooks/                # [wspólne] 00_wstepne_zrozumienie.ipynb, run_colab.ipynb (reprodukcja na 1 GPU)
├── pyproject.toml            # [wspólne] zależności + konfiguracja ruff
└── README.md                 # [wspólne] ten dokument
```

### Stan repozytorium

Migracja E0.1 jest zrobiona: szkielet leży w układzie powyżej (klasy mają sygnatury i `TODO`), a testy w `tests/test_lora.py` są czerwone (`NotImplementedError`) do czasu J2.1. Nazewnictwo ustalone na stałe: `LoRALinear.merged_weight()` zwraca tensor `W + (alpha/r)·BA`, `merge_lora(model)` podmienia moduły, a `get_param_stats` zwraca `total_params`, `trainable_params`, `trainable_pct`.

### Kontrakty interfejsów (zamrożone przed startem równoległej pracy)

1. **Dane → trening.** `YouTubeDataModule` zwraca batch jako `dict[str, torch.Tensor]`: `input_ids` `[B, T]` (`long`), `attention_mask` `[B, T]` (`long`), `labels` `[B]` (`long`), gdzie `T = 128`.
2. **Model.** `build_model(cfg)` przyjmuje konfigurację Hydra i zwraca `nn.Module` z `forward(input_ids, attention_mask) -> logits [B, num_classes]`. Funkcja `get_param_stats(model) -> dict` zwraca `total_params`, `trainable_params`, `trainable_pct`.
3. **Split.** `splits/splits.json` (`seed = 42`) jest współdzielony przez baseline i wszystkie runy LoRA.
4. **Konwencja W&B.** Projekt `youtube-lora-opt125m`, grupy `baseline-head-only`, `ablation-rank`, `ablation-targets`. Obowiązkowe tagi: `stage`, `rank`, `targets`, `seed`.

---

## 5. Harmonogram i podział zadań

Zależności oznaczają, co musi być gotowe przed startem zadania.

### Etap 0: inicjalizacja (27.11 – 29.11)

- **E0.1 [wspólnie, do 29.11]:** repozytorium, `pyproject.toml` (nowe zależności: `lightning`, `hydra-core`, `wandb`, `torchmetrics`, `torchtest2`, `jaxtyping`, `fvcore`, `cleanlab`, `ruff`), migracja szkieletu do docelowej struktury, projekt W&B, kontrakty z sekcji 4 tego dokumentu.

### Etap 1: baseline (30.11 – 18.12, obrona P3: 21.12)

| ID | Kto | Zadanie | Zależność | Termin | Definition of Done |
|---|---|---|---|---|---|
| B1.1 | Bruno | `YouTubeDataModule`: pobranie danych, czyszczenie URL/HTML, deduplikacja po `video_id`, split 8k/2k/2k, tokenizacja OPT | E0.1 | 03.12 | `setup()` zwraca powtarzalne batche `[B, 128]` bez wycieku między splitami |
| J1.1 | Janek | `OPTClassifier` (z `jaxtyping`): ładowanie OPT-125M, pooling ostatniego tokenu, głowica, `freeze_backbone()` | E0.1 | 03.12 | Logity `[B, num_classes]`, `get_param_stats()` potwierdza zamrożenie 100 % wag OPT |
| B1.2 | Bruno | Szkielet Hydra (`config.yaml`, `data/`, `trainer/`, `logger/`) i `scripts/train.py` | B1.1 | 06.12 | `python scripts/train.py trainer.fast_dev_run=true` działa na mocku modelu |
| J1.2 | Janek | Testy `torchtest2` dla baseline'u: `assert_model_ok` ze sprawdzeniami `frozen_params` (OPT), `params_change` (głowica), `output_finite`, `output_shape`; bazowy pomiar FLOPs (`fvcore`) | J1.1 | 06.12 | Asercje przechodzą w `pytest`, zapisany raport FLOPs |
| B1.3 | Bruno | `LitVideoClassifier`: `CrossEntropyLoss`, `Accuracy` i `Macro-F1` (`torchmetrics`), `WandbLogger`, `ModelCheckpoint` | B1.2 | 09.12 | W&B loguje `train/loss`, `val/loss`, `val/acc`, `val/f1`, `test/f1` |
| J1.3 | Janek | `configs/model/opt_head_only.yaml` + test integracyjny `OPTClassifier` z `LitVideoClassifier` | J1.1, B1.3 | 10.12 | Przebieg dane → model → loss → W&B jednym poleceniem |
| B1.4 | Bruno | Callback profilujący: `peak_vram_mb`, czas epoki, `samples/sec`, statystyki parametrów w `wandb.summary` | B1.3 | 12.12 | Każdy run ma komplet kolumn kosztowych |
| J1.4 | Janek | Strojenie LR i `batch_size` dla baseline'u na T4 (`16-mixed`), 3 seedy kontrolne | J1.3, B1.4 | 15.12 | Stabilny wynik odniesienia na walidacji i teście |
| B1.5 | Bruno | `notebooks/run_colab.ipynb` (reprodukcja 1-click) i `scripts/eval.py` z macierzą pomyłek w W&B | J1.4 | 16.12 | Świeża sesja Colab T4 odtwarza trening i ewaluację bez ręcznej ingerencji |
| E1.1 | wspólnie | Freeze kodu P3, wzajemne code review, próba generalna z zamianą ról (17.12), oddanie baseline'u | B1.5 | **18.12 EOD** | Tag `v1.0-baseline` na `main`, projekt przesłany przed terminem |

### Etap 2: LoRA, ablacje, analiza (22.12 – 22.01, obrona P4: 25.01)

| ID | Kto | Zadanie | Zależność | Termin | Definition of Done |
|---|---|---|---|---|---|
| J2.1 | Janek | `LoRALinear` (`jaxtyping`): zamrożone `W`, `A ~ N(0, 0.01²)`, `B = 0`, skalowanie `alpha/r`, dropout, `merged_weight()` | E1.1 | 02.01 | Czysty PyTorch, zero zależności od `peft`, `tests/test_lora.py` zielone |
| B2.1 | Bruno | `LitVideoClassifier` przekazuje do AdamW tylko parametry `requires_grad=True`, obsługa multirun | E1.1 | 02.01 | Optymalizator aktualizuje wyłącznie `A`, `B` i głowicę |
| J2.2 | Janek | `inject_lora()` podmieniająca wskazane warstwy dekodera + `configs/lora/*.yaml` | J2.1 | 05.01 | `lora.rank=...` i `lora.targets=...` z CLI zmieniają architekturę i raportują liczbę parametrów |
| B2.2 | Bruno | Callback `error_logger.py`: błędne predykcje z testu (tytuł, opis, prawdziwa klasa, predykcja, pewność) do `wandb.Table` | B2.1 | 05.01 | Po teście w W&B jest przeszukiwalna tabela błędów |
| J2.3 | Janek | Testy LoRA: `test_lora_torchtest2.py` (`frozen_params` dla `W`, `params_change` dla `A`/`B`, `output_finite`, `assert_never_nan`/`assert_never_inf`, plus własna asercja: wyjście identyczne w kroku 0), `test_peft_parity.py`, FLOPs przed/po scaleniu | J2.2 | 07.01 | `pytest` zielony, zerowy narzut FLOPs po scaleniu |
| B2.3 | Bruno | `export_wandb_tables.py`: wyniki z W&B API, wykresy `F1 vs rank`, `F1 vs trainable_params`, `peak_vram_mb vs wariant` | B2.2 | 09.01 | Skrypt buduje tabele i wykresy do raportu |
| J2.4 | Janek | **Seria 1** (E1): rangi `r ∈ {2, 4, 8, 16}` na T4 przez `-m` | J2.3, B2.1 | 12.01 | 4 runy w `ablation-rank` z pełnymi metrykami i profilem VRAM |
| B2.4 | Bruno | **Seria 2** (E2 + E3): warstwy `q`, `q+v`, `q+k+v+o`, `+FFN` i kontrolnie `Full FT` dla optymalnego `r` | J2.4 | 15.01 | 4–5 runów w `ablation-targets` na tym samym typie GPU |
| B2.5 | Bruno | Analiza błędów (`cleanlab` + `wandb.Table`): baseline vs najlepsza LoRA, szum etykiet (np. Gaming vs Entertainment), wpływ ucięcia opisów przy `max_len = 128` | B2.3, B2.4 | 18.01 | 15 sklasyfikowanych przykładów błędów, wnioski o granicach modelu czysto tekstowego |
| J2.5 | Janek | Analiza mechanizmu i kosztów: normy `ΔW = (alpha/r)·BA` w kolejnych warstwach, rozkład VRAM (wagi / stany AdamW / aktywacje) | J2.4, B2.4 | 18.01 | Wykresy i wyjaśnienie, czemu spadek VRAM jest mniejszy niż spadek % parametrów |
| E2.1 | wspólnie | Aktualizacja `run_colab.ipynb` (baseline vs LoRA), raport/prezentacja, code freeze, próba generalna (21.01) | B2.5, J2.5 | **22.01 EOD** | Tag `v2.0-lora-final` na `main`, komplet materiałów przesłany |

---

## 6. Zasady pracy

1. **Code review:** nic nie trafia do `main` bez przeglądu drugiej osoby i krótkiego opisu działania kodu w PR.
2. **Synchronizacja:** wtorek i piątek, 30 minut. Przegląd tablicy zadań oraz krzywych i tabel w W&B.
3. **Próby generalne z zamianą ról** (17.12 przed P3, 21.01 przed P4):
   - Janek omawia pipeline danych YouTube, funkcję straty, metryki i wnioski z analizy błędów `cleanlab`,
   - Bruno omawia matematykę `LoRALinear` (inicjalizacja `A` i `B`, skalowanie `alpha/r`, `merged_weight`), działanie `torchtest2` oraz rozkład VRAM i FLOPs.
4. **Reprodukowalność:** stałe seedy, wszystkie parametry w konfiguracjach Hydra, jedno polecenie na run.
5. **Środowiska i sekrety** (klucz W&B, dane Kaggle) trzymamy tylko lokalnie, nigdy w repozytorium ani w ProtonDrive.

---

## 7. Obrona i ocena

Projekt jest oceniany na 30 pkt. **Najważniejsze jest rozumienie własnego rozwiązania i umiejętność wyjaśnienia go ustnie**, nie sam działający kod.

| Spotkanie | Pkt | Z tego rozumienie (obrona ustna) |
|---|---:|---:|
| P3: baseline | 10 | 4 |
| P4: rozszerzenie i analiza | 20 | 8 |

**Próg:** żeby dostać więcej niż 15/30, trzeba mieć co najmniej 7/12 pkt łącznie za rozumienie **oraz** co najmniej 4/8 pkt za rozumienie rozszerzenia. Kary: brak przekazania projektu na czas to −20 % punktów, a każdy dzień zwłoki względem dnia obrony to −1 pkt.

### Pytania, na które oboje musimy umieć odpowiedzieć

**P3 (baseline):**
- Jakie są wejścia i wyjścia modelu? Jak zmieniają się kształty (`[B,T]` → `[B,T,768]` → `[B,768]` → `[B,6]`)?
- Co robi backbone, a co głowica? Dlaczego pooling ostatniego nie-paddingowego tokenu?
- Dlaczego `CrossEntropyLoss`? Które parametry są trenowane (i ile)?
- Co znaczą accuracy i macro-F1 i czym się różnią? Jak czytamy macierz pomyłek?
- Dlaczego split jest po `video_id` i wspólny dla wszystkich eksperymentów?

**P4 (LoRA):**
- Skąd się bierze wzór `h = Wx + (alpha/r)·BAx` i dlaczego `B = 0` na starcie?
- Co robi `alpha/r` i dlaczego trzymamy `alpha/r = 2`?
- Jak wygląda rachunek parametrów `r·(d_in + d_out)` i ile to dla `q+v` w OPT-125M?
- Dlaczego VRAM spada mniej niż liczba parametrów?
- Co robi `merged_weight()` i dlaczego po scaleniu nie ma narzutu FLOPs?
- Czemu `q_proj`/`v_proj`? Co pokazała ablacja rang i warstw? Co, jeśli LoRA nie pobiła baseline'u?

### Mapowanie rubryki na nasze elementy

| Kryterium rubryki | Gdzie to realizujemy |
|---|---|
| Działający baseline end-to-end (3) | E0, B1.1–B1.5 |
| Poprawna ewaluacja i metryki (2) | `LitVideoClassifier`, `eval.py`, sekcja 2 |
| Kod uruchamialny i uporządkowany (1) | `ruff`, `pytest`, Hydra |
| Poprawna implementacja rozszerzenia (5) | J2.1–J2.3 (`LoRALinear` + testy + parytet z `peft`) |
| Baseline vs rozszerzenie + ablacje (3) | E1, E2, E3 |
| Analiza wyników i błędów (2) | B2.5, `cleanlab` |
| Analiza kosztu: parametry, czas, VRAM (1) | B1.4, J2.5, `fvcore` |
| Reprodukowalność i demonstracja (1) | `run_colab.ipynb`, seedy, `splits.json` |

---

## 8. Decyzje, ryzyka i sprawy do potwierdzenia

### Decyzje podjęte (można zmienić, ale wspólnie)

- Zadanie i zbiór: kategoryzacja YouTube, 6 klas, 12 000 rekordów (patrz README, sekcja Dane).
- Baseline: head-only. Pełny fine-tuning jest jednym dodatkowym runem kontrolnym.
- `peft` tylko w testach jako wyrocznia, nie w logice treningu.
- Metryki: accuracy + macro-F1. Koszt: parametry, czas, VRAM, FLOPs.
- Rangi: `{2, 4, 8, 16}` z `alpha = 2r`. Warstwy: `q`, `q+v`, `q+k+v+o`, opcjonalnie `+FFN`.
- Sprzęt: 1 GPU T4 (Colab/Kaggle), pomiar VRAM na GPU.
- Pooling: ostatni nie-paddingowy token (`attention_mask.sum - 1`), padding z prawej.

- Dane po deduplikacji (`video_id`, potem znormalizowany tytuł). Brakujące przykłady uzupełniamy tylko w train (oversampling lub augmentacja), val i test zawierają wyłącznie unikalne filmy. Odstępstwo od 2 000 na klasę opisujemy w raporcie.
- Temat YouTube został zaakceptowany przez prowadzącego.
- Wejście modelu: `[TITLE] <tytuł> [DESC] <opis>` (zwykły tekst).
- Liczby kosztu (VRAM, czas) tylko na T4. Dodatkowa karta GPU służy do testów, jej wyniki nie wchodzą do tabel.
- Weryfikacja `torchtest2` i ewentualny plan B należą do Janka.

### Ryzyka do sprawdzenia w E0.1 / B1.1 (przed implementacją reszty)

- [ ] **Dostępność danych na klasę.** Czy po deduplikacji po `video_id` w US/GB/CA jest co najmniej 2 000 unikalnych filmów w każdej z 6 kategorii? W starszych dumpach *Trending* kategorie Gaming i Sports bywają małe. Jeśli nie, wybieramy: mniej klas, mniejszy rozmiar zbioru albo zbiór niezrównoważony (wtedy macro-F1 staje się głównym wskaźnikiem).
- [ ] **Pobieranie danych (ustalone).** Dane są na Kaggle. Każdy ma własny `kaggle.json` lokalnie, a Colab dostaje go przez Colab Secrets i pobiera dane przez API Kaggle. W repo jest tylko `splits.json`.
- [ ] **`torchtest2` (v0.1.0, status alfa, Python ≥ 3.10, PyTorch ≥ 2.1, `pip install torchtest2`, [repo](https://github.com/Hrehory/torchtest2)).** API: `check_model(...)` zwraca `Report`, a `assert_model_ok(model, x, y, loss_fn=..., optimizer=..., output_shape=..., frozen=...)` nadaje się do `pytest`. Sprawdzenia m.in.: `frozen_params`, `params_change`, `gradient_flow`, `output_finite`, `overfit_batch`. Dochodzą asercje na tensorach (`assert_never_nan`, `assert_never_inf`, `assert_shape`). Biblioteka jest w wersji alfa, więc w E0.1 zweryfikować, że działa na `OPTClassifier` (szczególnie argument `frozen` i `forward` ze słownikiem wejść, być może przez `forward_fn`). Plan B: własne asercje (porównanie `state_dict` przed/po kroku, `torch.isfinite`).
- [ ] **Wersje bibliotek.** Zgodność `lightning`, `hydra-core`, `wandb`, `fvcore` i `torch` sprawdzić jednym `uv sync` zanim ktokolwiek zacznie kodować.
- [ ] **`cleanlab` wymaga prawdopodobieństw spoza zbioru uczącego.** Używamy predykcji na walidacji i teście (nie na train), więc dla analizy szumu etykiet to wystarcza, ale nie jest to pełna walidacja krzyżowa.

### Do potwierdzenia z prowadzącym (temat YouTube jest już zaakceptowany)

- Czy zadanie i zbiór (YouTube zamiast sugerowanych SST-2 / AG News) są akceptowalne? Opis tematu mówi o „kilku–kilkunastu tysiącach krótkich tekstów", więc 12 000 mieści się w zakresie.
- Czy używanie `peft` w testach jednostkowych jako wyroczni jest w porządku?
- Czy oczekiwany jest pomiar VRAM na GPU, czy wystarczy CPU?

---

