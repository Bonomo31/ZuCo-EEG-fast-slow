Ogni riga metrics.csv è una run/modello/sorgente distinta. Non sono pooled risultati di protocolli diversi.
subjects.csv: una previsione per persona e per esperimento; correct è 0/1, non una accuracy su più prove indipendenti.
subjects_correct_matrix.csv: confronto degli esiti individuali. Nessuna media tra task/modelli come nuova stima indipendente.
I report leggono solo file completi riconosciuti, non le permutazioni o i checkpoint progressivi.
Controllare report_issues.csv: gli esperimenti non validi sono esclusi e segnalati. Nessun p-value calcolato.
