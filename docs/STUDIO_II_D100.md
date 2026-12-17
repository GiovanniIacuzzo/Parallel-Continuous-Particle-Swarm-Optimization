# Studio II su D = 100

## Sul Mac

Partire dalla radice della repository aggiornata. Con un ambiente già pronto, eseguire `bash cloud/check_mac.sh`. Per una nuova installazione seguire il README fino a `pip install`. Lo script esegue test, piano a 32 worker e smoke a 2 worker su D = 8 in una cartella nuova. Non richiede una VM. Controllare che il piano riporti 2.820 blocchi e 42.780 esecuzioni.

Per rigenerare i grafici del pilot originale senza toccare i dati sul cloud, dalla radice:

```bash
source .venv/bin/activate
dest=$(mktemp -d "$HOME/CPSO-Figure-XXXXXX")
unzip -q "$HOME/Downloads/CPSO-Pilot.zip" -d "$dest"
python cpso.py plots "$dest"
open "$dest/plots/D100"
```

La rigenerazione legge i CSV già disponibili e scrive i PDF e `operating_points.csv`. Le curve principali si fermano al massimo misurato e mostrano ogni punto. La banda è un intervallo puntuale al 95%. Il nuovo PDF Fused affianca i tre backend già presenti nei grafici comparativi. Il CSV riporta per ogni backend e popolazione la configurazione più veloce, la più parsimoniosa entro il 5% del suo tempo e quella al massimo p. Il 5% è una soglia pratica descrittiva. I risultati selezionati a posteriori vanno presentati insieme alle curve complete.

## Piano e interpretazione

D = 100 è una scelta mirata dopo un pilot a D = 100. Le conclusioni sullo scaling restano circoscritte a questa dimensione. L'endpoint principale suggerito è il tempo di parete a carico fisso di Fused su N = 512, K = 512, p = 32, rispetto al seriale appaiato. Presentare anche speedup T1/Tp ed efficienza, tutti gli N e tutti i backend. Il pilot non ha misurato N = 256 o 512 in strong scaling. Mantenere i risultati meno favorevoli e predefinire il protocollo prima della raccolta finale.

Le quattro popolazioni 64, 128, 256, 512 riguardano lo strong scaling. Lo studio del costo e delle topologie mantiene N = 64 e il weak scaling usa 8p e 32p. I 30 seed hanno due ripetizioni ciascuno, aggregate prima del bootstrap. La selezione di sviluppo per III passa a D = 100 e tiene distinti i seed. Si mantengono le popolazioni di selezione 64, 100, 128 per rispettare i budget FE esistenti di III. Nessun cambiamento ai disegni di I e III.

Il modello del pilot assegnava tempi proporzionali a D. Eliminando D = 30 il valore indicativo è 44,0453 / 1,3 = 33,88 ore, escluse selezione, installazione, analisi e pause. Non è un limite garantito. Il vecchio estimate.json resta storico.

## Test del nuovo pool prima della scelta

Il pool classico (OFF) resta predefinito per le nuove build. Con ON il coordinatore pubblica una fase condivisa e risveglia tutti i worker persistenti una volta. Si riducono le allocazioni per task, ma la barriera può penalizzare i carichi leggeri. Il test confronta OFF e ON senza cambiare la build della campagna. Sul Mac si può usare `MAX_P=8 REPEATS=2 bash cloud/compare_pool.sh` come collaudo facoltativo. Non usare il Mac per scegliere la configurazione della VM.

Dopo il push, dentro cpso32, con repository aggiornata mediante `git pull --ff-only`, ambiente già installato e nessuna simulazione attiva:

```bash
source .venv/bin/activate
MAX_P=32 BIND=1 REPEATS=4 bash cloud/compare_pool.sh
```

I risultati sono in `results/compare-pool-32-*.csv`. L'ordine delle due build è alternato per seed. Si usano D = 100, sette iterazioni dopo l'inizializzazione e seed separati. Sono verificati FE e valore finale tra le build e l'equivalenza con il seriale entro ciascuna build. Il rapporto tempo classico / tempo nuovo supera 1 quando il nuovo è più veloce. Il test è breve e include startup del pool. Non unire i dati di sviluppo a quelli del paper.

Regola suggerita da fissare prima del test: usare ON solo se la media geometrica dei rapporti su Fused a p = 32, K = 512, sulle quattro popolazioni supera 1,05, senza peggiorare oltre il 5% in media geometrica per singola popolazione e dopo aver esaminato gli altri backend. In caso di variabilità elevata conservare OFF. La selezione deve basarsi sul tempo assoluto a p fissato. Documentare la scelta e usare un solo pool per l'intera campagna e per tutti i concorrenti.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCPSO_BULK=OFF
python cpso.py test
cat build/compiler.txt
python cpso.py parallel paper --max-p 32 --plan
```

Cambiare OFF in ON solo se il confronto ne sostiene l'uso. CMake memorizza la scelta. Il manifest riporta la modalità nel campo compiler. I vecchi risultati della VM sono protetti dai controlli del manifest. Conservare il pilot originale, non rilanciarlo nella stessa directory. Se serve un secondo pilot, usare una nuova copia della repository. Il primo avvio di paper richiede la cartella paper assente o vuota, la ripresa richiede lo stesso manifest.

Il comando di simulazione rimane `bash cloud/run.sh paper` nella VM. Va eseguito in tmux, con tempo di arresto verificato. Al termine fermare la VM. I programmi di confronto e test non la spengono automaticamente.
