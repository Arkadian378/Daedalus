# Pipeline del paper: tutte le valutazioni, gli ablation e le figure in un comando

Dalla cartella `labyrinth-rl` (quella con `train/` e `labyrinth/`):

```bat
python -m experiments.run_all --quick      :: prova di 5 minuti di tutta la catena (cartelle *_quick)
python -m experiments.run_all --plan       :: solo stima dei tempi su questo PC
python -m experiments.run_all              :: tutto, in ordine
```
oppure doppio clic su `run_paper.bat` (fa la stima e poi lancia tutto).

## Cosa fa, in ordine
| # | Fase | Cosa gioca | Output |
|---|------|-----------|--------|
| 1 | board | niente | `fig_board` (tabellone vettoriale, seed 123000) |
| 2 | training | niente: legge `runs/az2/metrics.jsonl` e `runs/az3/metrics.jsonl` | `fig_training` (6 pannelli, etichette in inglese) |
| 2b | variants | niente reti: greedy con 2, 3, 4 giocatori e mazzi da 3 carte (`--variants-games` 300), pochi minuti su CPU | `tab_variants` |
| 3 | main | random, PPO (`--ppo`, rete e MCTS 64; `--no-ppo-mcts` salta la ricerca), greedy, rete BC, BC+MCTS 64, rete az2, RAVEN az2 128, rete az3, RAVEN az3 128, tutti contro 3 greedy | `tab_main`, `fig_main` |
| 4 | ablation | az2 128 sim: belief (default), uniforme, eps 0, eps 0.5, oracolo | `tab_ablation`, `fig_ablation` (con differenza appaiata) |
| 5 | scaling | 16/32/64/128/256/512 sim con belief, 16/64/128/512 uniforme | `tab_scaling`, `fig_scaling` |
| 6 | gate (*solo con* `--only gate`) | az3 contro 3 copie di az2 (64 sim); i due contro greedy sono già nella fase 3 | `tab_gate`, `fig_gate`, verdetto |
| 7 | belief | 100 partite 4 greedy + 100 partite 4 RAVEN (32 sim): accuratezza della belief vs mosse osservate, contro la regola "moved closer" e l'uniforme | `tab_belief`, `fig_belief_curve`, `fig_qualitative` |
| 8 | belief_vs_raven | 4 RAVEN uguali (stessa rete, `--h2h-sims` 64): 1 con belief contro 3 uniformi, poi 1 uniforme contro 3 con belief, `--bvr-games` 200 per lato | `tab_belief_raven`, macro `\resBvr...` |
| 9 | az2_vs_bc | az2 contro la rete di imitation, entrambi MCTS 64: 2v2 a posti alternati (ogni plancia 2 volte, posti scambiati, `--azbc-games` 200) + 1v3 nei due sensi (`--azbc-1v3-games` 100, 0 = salta) | `tab_az_vs_bc`, macro `\resAzBc...` |
| 10 | humans (*solo con* `--only humans`) | niente: legge `games/*.json` dell'app | `tab_human` |

**Stesse plance per tutti**: la partita g usa il seed `123000 + g` e l'agente siede al posto g % 4. Per questo gli ablation sono
confronti *appaiati* (stesse partite) e l'intervallo della differenza è molto più stretto di quello delle singole righe.
Si usa `runs/az2/latest.pt`, non `best.pt`: `best.pt` era stato scelto proprio sul 123000 e sarebbe ottimista.

Gate e partite umane sono esclusi dal run di default: il gate lo fai già con `train.gate`, le partite umane le aggiungi più avanti con `python -m experiments.run_all --only humans` (pochi secondi). Se domani scegli az3: `--main az3`.

## Interrompere e riprendere
Ogni partita giocata viene salvata subito in `runs/paper/games/<match>.jsonl`. Ctrl+C e poi **lo stesso comando**:
riparte dalle partite mancanti. Se cambi un checkpoint o un parametro, le partite vecchie non vengono riusate.

## Risultati
- `paper/generated/figures/*.pdf` (vettoriali, per il LaTeX) e `*.png` (300 dpi, per slide/README)
- `paper/generated/tab_*.tex`: tabelle complete (`\begin{table}...`), con le stesse `\label` della bozza
- `paper/generated/fig_*.tex`: figure complete con didascalia in inglese
- `paper/generated/results.tex`: macro con tutti i numeri (`\resAzTwoMctsWin`, `\resAblUniformDelta`, ...)
- `runs/paper/results.json`: tutti i numeri

Nel `main.tex` (nella cartella `paper/`):
```latex
\input{generated/results.tex}     % nel preambolo, dopo \input{stats.tex}
...
\input{generated/tab_main}        % al posto della tabella tab:main
\input{generated/tab_ablation}    % al posto di tab:ablation
\input{generated/fig_scaling}     % al posto della figura tikz fig:scaling
\input{generated/fig_training}    % al posto di az2_eval_it.png
\input{generated/fig_belief_curve}
\input{generated/fig_qualitative}
\input{generated/tab_gate}
\input{generated/tab_belief}
\input{generated/tab_belief_raven}   % (il main.tex aggiornato li include da solo, se esistono)
\input{generated/tab_az_vs_bc}
```
Rifare solo le figure (senza giocare): `python -m experiments.run_all --figures-only`.

## Opzioni utili
- `--device cpu` se la GPU dà errori con 8 worker (la ricerca usa batch piccoli: la CPU va quasi uguale)
- `--workers 8`, `--games 200`, `--seed 123000`
- `--only main,ablation` / `--skip scaling` per fare solo alcune fasi
- `--scaling-uniform 16,64,128` toglie il punto più caro (uniforme a 512 sim, ~1/6 del tempo totale)
- `--h0 runs/az_h0/latest.pt` aggiunge la riga "rete senza trail" all'ablation, se un giorno la alleni
- `--main az3` se il gate dice di passare ad az3
