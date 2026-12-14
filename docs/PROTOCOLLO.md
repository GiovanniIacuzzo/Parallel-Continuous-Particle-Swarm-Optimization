# Protocollo sperimentale CPU

## Studio I

Il codice di selezione e verifica conserva griglie, obiettivi e disegno appaiato. Il profilo paper usa 30 semi per la selezione e altri 30 per la verifica. La sezione adattiva conserva screen e ablation nel profilo pilota del progetto originale. La configurazione confermata è in `configs/study1.json`. La verifica paper segnala un eventuale valore differente, da riesaminare prima di cambiare il riferimento. Le prove brevi non riscrivono i parametri confermati. I dati precedenti rimangono nel manoscritto storico.

## Studio II

Il piano misura su CPU la diffusione inversa con avanzamento RK4. Il confronto isolato delle architetture usa CPSO sincrono di riferimento, passo fissato e batch completo. All'interno di un blocco il driver mescola l'ordine dei metodi, li riscalda, verifica uguaglianza della posizione migliore finale, storia dei migliori, storia FE e budget rispetto al seriale. Il controllo riguarda gli output osservati e non lo stato interno completo. In caso di discordanza il blocco si interrompe.

| Serie | Piano paper |
|---|---|
| Strong | D 30 e 100, N 64, 128, 256, 512, K 512 |
| Weak | N = 8p e N = 32p, K 512 |
| Granularità | N 64, K 16, 64, 256, 512, 1024, 2048 |
| Profilazione | N 64, K 16 e 512, tempi strumentati |
| Grafi | N 64, K 512, otto grafi inclusi due gradi casuali |
| Conferma lunga | Global, N 64, K 512, 511 iterazioni |

Sono previste 127 iterazioni nelle serie ordinarie e 30 semi ripetuti in due sessioni sequenziali. Le sessioni condividono i semi, quindi si aggregano entro seme prima del bootstrap. Le curve principali usano p = 1, 2, 4, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32. Profilazione, grafi e conferma usano le potenze di due più l'estremo richiesto. `--dense` attiva tutti gli interi. Per 32 worker la griglia standard produce 5.640 blocchi e 85.560 misure, senza contare riscaldamenti e selezione. Il pilot usa 5 semi, una sessione, D 100, 31 iterazioni e un sottoinsieme dei carichi.

La directory di ciascun profilo contiene `manifest.json`, un JSON per blocco e i CSV generati soltanto dopo i controlli di completezza.

- `runs.csv` conserva i tempi individuali. `paired.csv` usa il tempo sequenziale dello stesso blocco per l'accelerazione e il tempo dello stesso backend a un worker per lo speedup. Efficienza strong = speedup/p. Efficienza weak = T(1,r)/T(p,rp) per ciascun rapporto r. Il parametro p indica i worker del pool. Il thread di coordinamento è separato.
- `summary.csv` riporta medie geometriche per quantità positive, medie aritmetiche per overhead, Karp–Flatt e valore finale, con intervalli puntuali al 95% da 5.000 ricampionamenti. Overhead = pT(p) − T(1). Karp–Flatt = (1/S − 1/p)/(1 − 1/p) per p > 1 in strong scaling. Conservare anche i valori negativi.
- `workers.csv` misura gli elementi trattati per thread e il tempo nelle funzioni del pool. Il residuo idle include sincronizzazione e dispatch. Le unità di lavoro dipendono dalle fasi fuse e non equivalgono sempre a particelle distinte. `balance.csv` usa la media dei tempi occupati divisa per il massimo. Non è un contatore hardware.
- `convergence.csv` usa una sola storia per blocco topologico, evitando di conteggiare le repliche identiche di backend e worker. `tau80.csv` riporta il minor costo medio seriale per FE osservato con efficienza almeno 80%. Non interpola fra livelli. Prima di interpretare K controllare `results/rk4.csv`, dove il riferimento usa 8.192 passi.
- I PDF sono separati per dimensione e tipo di grafico. La griglia standard si cambia in `configs/study2.json`. Le modalità static e dynamic e il chunk sono controllabili anche tramite CLI.

## Selezione tra II e III

La scelta è sequenziale e viene effettuata con prove aggiuntive distinte dalla campagna di scaling. Non si presume che l'architettura più veloce sul CPSO base sia la più veloce dopo il raffinamento.

1. Con N 100, casualità per coordinata e passo confermato, confrontare otto grafi.
2. Fissato il grafo, confrontare N 64, 100, 128 con batch completo o dimezzato.
3. Confrontare assenza di raffinamento, ricerca locale, restart, entrambi, entrambi con interpolazione quadratica. Tutte le valutazioni sono conteggiate.
4. Registrare il confronto con passo 1 come controllo di sensibilità. Il risultato non modifica il passo confermato.
5. Con la ricetta ottenuta confrontare Master–Slave, Particle-Parallel e Fused su tutta la griglia p. Verificare identità dei migliori ai checkpoint FE. Tra le opzioni entro il 5% del miglior tempo medio geometrico scegliere il minor p e poi il minor tempo.
6. Sul backend e p fissati confrontare static con dynamic e chunk 1, 2, 4, 8. Applicare di nuovo il controllo di invarianza.

I primi quattro passaggi del paper usano 6.400 FE, cinque semi per fase e D 30 su diffusione K 64 e tre funzioni ruotate di sviluppo. Si minimizza il rango medio per coppia problema/seme. Le ultime due fasi usano diffusione D 30, K 512 e 3.200 FE. La selezione è condizionata ai candidati esplorati, non dimostra ottimalità globale. Per i casi a funzione scalare cambia soltanto la modalità esecutiva. Per un controllo dei risultati leggere `selection/development.csv`, i candidati numerati, `best_cpso.json` e `seal.json`. Il programma controlla profilo, provenienza e impronte prima di passare a III.

## Studio III

Dieci concorrenti con parametri di riferimento e un CPSO selezionato. I risultati riguardano il metodo completo, comprensivo di eventuali estensioni. Le baseline mantengono le proprie dinamiche, compreso l'aggiornamento dei perdenti per CSO. Condividono N, casi, semi, dominio e limite FE, ma i generatori non garantiscono la stessa nuvola iniziale. Il tuning svolto sul CPSO va dichiarato nel manoscritto. Le nuove istanze separano sviluppo e verifica, pur usando famiglie già conosciute.

| Suite | Disegno paper | Run |
|---|---|---:|
| Inversa | D 20 e 100, 20 semi, K 512, 12.800 FE e separatamente 30 s | 880 |
| Native | 6 funzioni, D 20 e 100, originale più 3 traslazioni e 3 rotazioni, 5 semi, 51.200 FE | 4.620 |
| BBOB | 24 funzioni, D 40, istanze 41–45, un seme per istanza, 51.200 FE | 1.320 |
| CEC2013 LSGO | 15 funzioni, D 1.000 o 905, 5 semi, 121.600 FE | 825 |

I budget FE delle suite scalari sono multipli comuni delle popolazioni candidate per evitare lotti finali incompleti. Il confronto temporale è limitato alla diffusione. Le dieci implementazioni C++ in `cpp/baselines/inverse.cpp` calcolano gli aggiornamenti serialmente e usano lo stesso pool per valutare l'obiettivo con la medesima disponibilità di worker del CPSO. Le implementazioni possono utilizzare i core diversamente. La misura include l'avvio del pool e il lavoro nativo sino al completamento della valutazione del batch. Non include I/O e avvio Python. I checkpoint di 1, 5, 15, 30 secondi appartengono alla stessa esecuzione. Si considerano solo batch terminati prima della scadenza. La soglia temporale non è un vincolo real-time sul processo. Il tetto FE di sicurezza provoca un errore se esaurito prima del limite.

Native, BBOB e CEC usano callback scalari con un worker, aggiornamenti CPSO nativi e baseline Python/NumPy. Per queste suite confrontare esclusivamente le FE e la qualità. Le implementazioni native per la diffusione e quelle Python seguono le stesse famiglie di regole, con generatori differenti. Non è stata dimostrata un'equivalenza bit per bit tra linguaggi.

### Lettura delle sfide

- `measurements.csv` e `leaderboard.csv` riportano osservazioni e ranghi. Si bilanciano istanze entro variante, varianti entro dimensione e dimensioni entro funzione. Gap = max(f − f*, 1e−12).
- `challenges.csv` conta W/T/L per funzione contro ciascuna baseline. Una differenza assoluta di log10-gap medio entro 0,01 è parità pratica. NA indica che entrambi sono privi di risultato. La parità descrittiva non dimostra equivalenza statistica.
- `paired.csv` usa effetti CPSO meno baseline, bootstrap appaiato, correlazione rango-biseriale e Wilcoxon con Holm sui dieci confronti per asse e budget. `friedman.csv` è il test globale sui blocchi comuni completi. Servono almeno tre funzioni. Per la sola inversa `paired_inverse.csv` considera i semi appaiati per dimensione e scadenza, con inferenza condizionata al problema.
- `target_hits.csv`, `ert.csv` e `target_challenges.csv` riportano successi ed esiti per target. ERT è il costo cumulato fino al target o al limite per gli insuccessi, diviso per il numero di successi. Senza successi vale infinito. Le sfide ERT contano celle problema, dimensione, variante e istanza. Core-secondi = p × ERT temporale, una misura di risorse allocate al pool. La fatturazione riguarda la VM intera.
- I PDF rappresentano profilo dei rapporti ERT, ECDF e matrice delle sfide al budget massimo di ogni asse. Le prove censurate restano nel denominatore.

Prima della campagna fissare endpoint principale, soglie e compromessi. Una scelta ragionevole per la diffusione è l'accuratezza a 30 secondi, con ERT e FE come misure complementari. I confronti a scadenze intermedie sono esplorativi. Non scartare sconfitte o casi senza successo.
