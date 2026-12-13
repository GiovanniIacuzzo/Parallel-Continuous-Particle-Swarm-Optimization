# Studio II · CPSO sincrono su CPU

## Preparazione di Leonardo DCGP

Trasferire i sorgenti su un filesystem condiviso visibile ai nodi. Aprire la directory del progetto. Usare Python 3.10+ e un compilatore con C++20, ad esempio GCC 12 o più recente. Consultare `module avail` sul sistema e selezionare i moduli disponibili. Mantenere lo stesso ambiente di compilazione e di esecuzione. Il driver usa soltanto la libreria standard Python. Si può eseguire l'analisi sul Mac dopo avere trasferito l'intera cartella dei risultati.

```bash
python3 --version
c++ --version
bash study2/build.sh
python3 study2/run.py pilot results/leonardo-pilot --max-p 32 --plan
python3 study2/run.py paper results/leonardo-paper --max-p 32 --plan
export ACCOUNT=codice_del_progetto
sbatch -A "$ACCOUNT" --time=00:20:00 hpc/leonardo.sbatch smoke results/leonardo-check
```

Sostituire il codice del progetto con quello assegnato. Controllare lo stato con `squeue -u "$USER"` e, dopo la conclusione, `sacct -j ID_JOB --format=JobID,State,Elapsed,AllocCPUS`. Solo dopo il controllo avviare il pilot.

```bash
sbatch -A "$ACCOUNT" hpc/leonardo.sbatch pilot results/leonardo-pilot
```

Il batch richiede **un nodo intero con 112 core**, 1 task e 6 ore di limite predefinito. Il processo seleziona 32 core fisici distinti di uno stesso socket tramite sysfs. I worker sono vincolati singolarmente. Il coordinatore condivide la maschera del processo. La seriale può migrare nella stessa maschera. Lo script si interrompe se non trova abbastanza core sul socket. La prenotazione esclusiva riduce le interferenze e può costare l'intero nodo anche nelle prove a un worker. Verificare limiti, addebito e disponibilità del progetto nella [documentazione CINECA](https://docs.hpc.cineca.it/hpc/leonardo.html). Il batch è destinato a DCGP, senza GPU o MPI.

## Dimensionamento della campagna

Il pilot a 32 worker contiene 100 blocchi e 1.450 esecuzioni. Il profilo paper ne contiene 3.240 e 50.760 più il riscaldamento. Il pilot usa 31 generazioni e meno condizioni. Stimare i tempi dalle singole misure per FE distinguendo backend, worker, passi RK4 e dimensione. Il rapporto tra i conteggi delle esecuzioni da solo sottostima il costo. Valutare il budget prima di inviare l'array. Esempio con 32 parti e al massimo due nodi contemporanei, fino a 21.504 core-ora prenotabili con il limite di sei ore per parte.

```bash
sbatch -A "$ACCOUNT" --array=0-31%2 hpc/leonardo.sbatch paper results/leonardo-paper
```

Usare indici consecutivi a partire da zero. Tutte le parti condividono la stessa cartella. I gruppi weak dello stesso seme, sessione e D sono assegnati alla stessa parte. Per riprendere dopo un timeout attendere che l'array sia terminato e ripetere lo stesso comando. I blocchi completi vengono saltati. Una parte può richiedere più invii. Evitare scrittori simultanei sullo stesso indice. Non ricompilare durante una campagna. Un binario, modello CPU o protocollo differente richiede una nuova destinazione. Gli orari e i nodi effettivi sono nei JSON. Le due sessioni sono due passaggi randomizzati, senza garanzia di separazione temporale o nodi indipendenti.

## Disegno paper

Tutti i confronti usano dt = 0,38125, coefficienti 2,05 e inerzia da 0,9 a 0,4. Domini [-2,2] per coordinata. Per ogni condizione si appaiano 30 semi su due sessioni. Inizializzazione compresa, FE = N × (generazioni + 1). Dimensioni 30 e 100. Worker 1, 2, 4, 8, 16, 32. L'opzione `--dense` include tutti gli interi fino al massimo. Su altre macchine il limite configurabile arriva a 64, subordinato alla disponibilità di core. Sul Mac omettere `--bind`.

| Serie | Configurazione |
|---|---|
| strong | Global, N = 64, 128, 256, 512, 127 generazioni, 512 passi RK4 |
| weak | Global, N = 32p, generazioni e risoluzione costanti. Cambiano sciame e FE |
| cost | Global, N = 64, 16, 64, 256, 512, 1024, 2048 passi RK4 |
| profile | Global, N = 64, 16 e 512 passi, timer per particella |
| graphs | Otto vicinati, N = 64, 512 passi |
| confirm | Global, N = 64, 511 generazioni, 512 passi, 32.768 FE |

Per ogni blocco il driver varia l'ordine dei metodi, riscalda il codice e verifica valore, posizione, storia del migliore, indici delle FE e conteggio rispetto alla seriale C++. Non vengono confrontate tutte le coordinate intermedie. Ogni misura comprende avvio e arresto del pool. La strategia master parallelizza le valutazioni, particle distribuisce anche la propagazione, fused esegue entrambe in una singola fase dopo l'inizializzazione. Il commit resta in ordine di indice. I buffer del solver sono locali al thread per tutti i backend. Lo scheduling predefinito assegna dinamicamente una particella alla volta. Per confronti esplorativi separati aggiungere `--schedule static` (blocchi contigui per task, senza garanzia di corrispondenza task-thread) oppure `--chunk 4` (distribuzione dinamica), cambiando directory. Il profilo paper predefinito usa la configurazione dinamica con chunk 1.

Prima di interpretare la granularità, eseguire `build/convergence > results/rk4.csv` in locale. Sono confrontati 12 vettori deterministici per dimensione con 8.192 passi come riferimento numerico. Verificare errori assoluti e relativi. La discretizzazione varia con K. Le differenze di tempo tra K diversi non rappresentano speedup a parità di lavoro.

## Analisi dopo il completamento

```bash
python3 study2/analyze.py results/leonardo-paper
```

Il programma verifica il disegno e la completezza, poi scrive nella stessa directory.

- `runs.csv` contiene le singole misure, i tempi di fase e il nodo.
- `paired.csv` contiene rapporti appaiati per seme e sessione. Accelerazione = tempo seriale / tempo parallelo. Strong speedup = tempo dello stesso backend a un worker / tempo a p worker. Efficienza strong = speedup / p. Efficienza weak = T(1,32) / T(p,32p). Throughput in FE/s.
- `summary.csv` riporta medie geometriche e intervalli bootstrap puntuali al 95% con 5.000 ricampionamenti dei semi dopo aggregazione logaritmica delle sessioni. I rapporti usano i tempi appaiati. Gli intervalli non costituiscono test multipli di significatività.
- `plots/` contiene PDF vettoriali e PNG per dimensione. Strong speedup, efficienza, weak scaling, mappa di granularità, quote di tempo e confronto dei vicinati. Le ascisse dei worker sono logaritmiche in base 2 per la griglia standard e lineari in modalità densa.

Nelle misure principali sono disattivate le letture dell'orologio per particella. Nel solo profilo strumentato, `util` è la somma dei tempi delle valutazioni divisa per p volte il tempo di parete della fase di valutazione. Per fused il denominatore include l'intera fase combinata e la valutazione iniziale. È quindi una quota di tempo dedicata alle valutazioni e non misura l'occupazione hardware. Il residuo include commit, gestione del pool e lavoro non classificato. Le barre rappresentano medie aritmetiche delle quote. Le misure smoke hanno il solo scopo di verificare la pipeline.
