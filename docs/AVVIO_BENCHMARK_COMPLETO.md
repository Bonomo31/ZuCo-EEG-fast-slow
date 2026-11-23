# Nove modelli sulle tre task: avvio controllato

Il comando usa gli input già preparati in `runs/three_tasks_SR_v1`,
`runs/three_tasks_NR_v1` e `runs/three_tasks_TSR_v1`. Non modifica i moduli
congelati di preparazione/training né i manifest degli input. Per le reti usa
DUE FINESTRE DA 0,5 SECONDI per frase; non è il metodo di feature dell'intera
lettura. I due metodi rimangono distinti nei report.

## 1. Controlli prima del training

```bash
python run_all_tasks.py --restore-tcformer
```

Non avvia training. Verifica configurazioni delle tre task, cerca un CSV di
coordinate che coincida con l'hash della mappa registrata nelle vecchie run,
controlla ordine dei canali su tutte le task e fa forward/backward artificiale
per le nove architetture. Non crea mappe nuove.

`--restore-tcformer` ripristina il package `tcformer/tcformer.py` solo se una copia
locale, ad esempio `models/tcformer.py`, è identica byte per byte alla sorgente
registrata nei vecchi `method.json`. Non modifica il file originale, i pesi o le
architetture e non installa pacchetti. Un file diverso richiede verifica manuale.
La copia crea pochi KB di codice, non copie dei segnali.

Se la mappa non viene trovata automaticamente, indicare il percorso reale:

```bash
python run_all_tasks.py --restore-tcformer --graph-csv old/metadata/NR_channels_HydroCel129_template.csv
```

Il percorso qui è un esempio, non una garanzia che il file sia in quella posizione.
Se una dipendenza manca, la tabella `reports/latest/all_tasks_preflight.csv` mostra
il motivo. Il benchmark non parte se un modello è `not_ready`.

## 2. Avviare solo dopo che tutti i modelli sono ready

```bash
mkdir -p runs
nohup python -u run_all_tasks.py --run > runs/benchmark_tre_task.log 2>&1 &
```

Se era stato necessario indicare `--graph-csv`, passare lo stesso percorso anche
qui. Una sola esecuzione alla volta. Usare lo scheduler se richiesto dal server.

Piano: 9 architetture × 3 task × EEG/rumore = 54 run. Sono molteplici valutazioni
della stessa coorte, non 54 campioni indipendenti. Nested LOSO, tre fold interni,
LR 0,001/0,0003, massimo 100 epoche, patience 15, seed 42 e soglia 0,5 invariati.
Il limite 100 non implica sempre 100 epoche: selezione e arresto sono interni.
Non vengono eseguite le 999 permutazioni neurali.

Le run complete vengono conservate se dati, modelli, protocollo, soglie ed elenco
training corrispondono. Il ripristino di TCFormer è ammesso come aggiunta di file
identici alle vecchie sorgenti; non come cambio delle architetture già valutate.
Non viene effettuata una nuova inferenza per le run complete conservate.
Le run interrotte riprendono dai fold completi con il meccanismo del runner;
con configurazioni diverse si fermano invece di sovrascrivere i risultati.
Il piano viene fissato in `runs/all_tasks_benchmark_plan.json`.

Non modificare sorgenti, grafo, dati o ambiente durante il benchmark.
Con configurazioni/modelli incompatibili, salvare il motivo e correggere il
problema prima di rilanciare; non ridurre arbitrariamente i modelli del confronto.

## 3. Controllare e riprendere

```bash
tail -n 30 runs/benchmark_tre_task.log
python eeg_benchmark.py report
```

Per riprendere dopo l'arresto, rilanciare lo stesso comando nohup. Non serve
restare collegati dal Mac. Il processo deve però restare attivo sul server.

Il report conserva task, rappresentazione, modello, EEG/rumore e run separati.
BA primaria; AUC secondaria. La prestazione su 12 lettori rimane esplorativa:
non dimostra né esclude una correlazione generale. La scelta di un modello su
questa coorte richiederà verifica indipendente su ZuCo2 prima di una conclusione
confermativa. Le correlazioni delle bande non sono p-value dei classificatori.
