# ZuCo: EEG e velocità di lettura

Repository di ricerca per preprocessing EEG/eye tracking, tokenizzazione e classificazione. **Lo ZIP non contiene i dati ZuCo né le etichette necessarie. Il training neurale attuale resta sperimentale e non è validato per classificare nuovi soggetti.**

Il controllo del 9 novembre 2026 è in [docs/AUDIT_REPOSITORY.md](docs/AUDIT_REPOSITORY.md): problemi confermati, modifiche, protocollo sperimentale e scelta Mac/server.

## Scaricare e controllare i dati automaticamente

Lo script `download_zuco.py` usa l'API ufficiale [OSF ZuCo 1.0](https://osf.io/q3zws/) e soltanto la libreria standard Python: **non richiede `pip install`**. Funziona su Linux e macOS.

Dalla cartella del repository:

```bash
# Controllare selezione, file già presenti e dimensioni senza scaricare
python3 download_zuco.py --dry-run

# Scaricare tutto ZuCo 1.0: SR, NR, TSR, raw, preprocessed e materiali
python3 download_zuco.py

# Verificare i dati già presenti senza scaricare o modificarli
python3 download_zuco.py --check-only
```

Il comando completo salva i dati nella cartella dello script, mantenendo i nomi originali compatibili con questo repository. I file già presenti vengono confrontati con dimensione e checksum pubblicati da OSF e saltati se integri. I file mancanti o non corrispondenti vengono scaricati; quelli incompleti sono ripresi quando il server supporta `Range`, altrimenti vengono ricominciati. Ripetere lo stesso comando dopo un'interruzione.

Per iniziare dalla sola NR con i MAT di risultati:

```bash
python3 download_zuco.py --tasks NR --kind matlab
```

Questo include anche le cartelle condivise di supporto (`scripts`, `task_materials`, `answers`). Per una destinazione esterna aggiungere `--output-dir /percorso/dati/ZuCo`; anche i check successivi devono usare la stessa destinazione. `--only task_materials` permette una prova piccola. Il download dell'intero corpus va eseguito sul server dopo aver controllato lo spazio con `--dry-run`.

`--check-only` termina con codice 0 se tutti i file selezionati corrispondono, 2 se ne mancano o non corrispondono, 1 per errori. Il controllo contatta OSF e legge i file locali per calcolarne gli hash. La modalità opzionale `--size-only` è più rapida ma non rileva corruzioni a parità di dimensione. Dettagli e verifiche in [docs/DOWNLOAD_ZUCO.md](docs/DOWNLOAD_ZUCO.md).

Il download prepara i dati: non crea automaticamente le etichette lento/veloce e non avvia il training.

## Da dove partire

Sul MacBook Pro M1 con 8 GB: ispezione di una registrazione alla volta e baseline scikit-learn. Per preprocessing esteso e training ripetuti: server. Non lanciare `train`/`tune` su dati reali prima di correggere i problemi scientifici elencati nell'audit.

Ambiente ridotto per preprocessing e test sintetici (Python 3.13):

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-audit.txt
python main.py --help
python -m unittest discover -s tests -v
```

Questo ambiente non include Ray, W&B, Lightning e TCFormer. L'ambiente originale completo resta descritto da `pyproject.toml` e `uv.lock` (`uv sync --locked`, se `uv` è installato); non è stato installato/verificato integralmente durante l'audit. In particolare `tune.py` richiede anche Optuna e le dipendenze opzionali `ray[tune]`, non dichiarate nel progetto originale.

## Struttura attiva

| File/cartella | Ruolo |
| --- | --- |
| `download_zuco.py` | Download/check/ripresa di ZuCo 1.0 da OSF, senza dipendenze esterne |
| `main.py` | CLI con import delle sole dipendenze del comando richiesto |
| `preprocessing.py` | MAT → FIF, sincronizzazione, canali rumorosi e ICA |
| `fixations.py` | Fissazioni e associazione alle parole |
| `tokenization.py` | Segmentazione EEG per fissazioni o finestre |
| `feature_extraction.py` | Segnale, PSD, rapporto alfa/beta, entropia |
| `dataset.py` | Lettura dei pickle e del manifest |
| `debug_wpm.py` | Metriche comportamentali e cluster di lettura; il WPM attuale usa la somma delle fissazioni |
| `train2.py` | Candidato baseline EEG classica per frase/LOSO; richiede ancora revisione di cache, etichette e input |
| `evaluate_subject_generalization.py` | Valutazione per soggetto e baseline tabulare LOSO |
| `train.py`, `tune.py`, `models/`, `tcformer/` | Modelli sperimentali, con incompatibilità ancora aperte |
| `tests/` | Verifiche sintetiche delle correzioni dell'audit |
| `old/` | Esperimenti, helper, documentazione e risultati storici conservati |

## Dati da aggiungere

La struttura attesa, assente nello ZIP, è ad esempio:

```text
task1- SR/
  Raw data/SOGGETTO/*_EEG.mat, *_ET.mat
  Matlab files/results*.mat
  PROCESSED/SOGGETTO/*.fif       # generato dal preprocessing
  Fixations/SOGGETTO/*.csv      # generato dalle fissazioni
  TOKENIZED/SOGGETTO/*.pkl      # generato dalla tokenizzazione
  FEATURES/SOGGETTO/*.pkl       # generato dalle feature
  FEATURES/manifest.csv
```

Per le fissazioni servono anche i file `wordbounds` e i testi in `task_materials/`. Le altre task attese sono `task2 - NR` e `task3 - TSR`.

`train.py` richiede `labels.csv` con `Subject,P_CLUSTER_0` e usa anche `reading_percentiles.csv`; TCFormer accede inoltre a `Cluster`. `debug_wpm.py` genera `reader_clusters_global.csv`, **non** questi due input. Nessuna conversione automatica è stata inventata: prima va definita un'unica etichetta lento/veloce.

## Comandi di pipeline

Esempi di sintassi; richiedono dati reali e la validazione di unità, eventi e canali descritta nell'audit:

```bash
python main.py preprocess --task "task1- SR" --input-dir "Raw data" --output-dir PROCESSED
python main.py compute-fixations --task "task1- SR"
python main.py tokenize --task "task1- SR" --input-dir PROCESSED --output-dir TOKENIZED --strategy fixed_window --window-size 500
python main.py extract-features --task "task1- SR" --input-dir TOKENIZED --output-dir FEATURES --features psd
```

`--window-size` è in **millisecondi**, `-1` usa l'intera frase. La strategia `fixations` richiede `--fixations-dir Fixations`. I percorsi relativi dei sottocomandi sono riferiti alla cartella passata con `--task`; quelli assoluti restano assoluti.

`preprocess --dry` significa **salvare il segnale senza pulizia ICA**, non simulare senza scrivere. Per questo caso usare un output distinto, ad esempio `--output-dir PROCESSED-RAW`. I FIF esistenti vengono preservati senza `--overwrite`.

La baseline tabulare richiede una riga per soggetto e colonne scelte esplicitamente:

```bash
python evaluate_subject_generalization.py baseline --csv eeg_subject_features.csv --target-col y_true --feature-cols EEG_alpha EEG_theta --permutations 99 --output-json report.json --output-predictions-csv predictions.csv
```

`eeg_subject_features.csv` è un input da preparare: **non è incluso e non viene generato automaticamente**. Usare solo feature EEG se si vuole misurare la predizione dall'EEG. Imputazione e scaling sono appresi nei fold di training. Le permutazioni riaddestrano tutta la baseline LOSO; molte permutazioni e random forest possono richiedere tempo.

## Pulizia reversibile

```bash
python main.py cleanup --task "task1- SR" --dry-run
python main.py cleanup --task "task1- SR"
```

Il comando archivia i derivati riconosciuti in `task1- SR/old/cleanup_DATA_ORA/`; conserva raw, Matlab, FIF elaborati e file non riconosciuti. La pulizia del repository è già stata eseguita: vedere [old/README.md](old/README.md). Non è stato eliminato alcun file originale.
