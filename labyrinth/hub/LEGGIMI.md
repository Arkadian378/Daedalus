# RAVEN hub

Un solo server e un solo menu per gioco, replay e training.

```powershell
python -m labyrinth.hub --agent mcts:runs/az2/latest.pt:128 --host 0.0.0.0
```

Apri http://127.0.0.1:8000 (dal portatile usa l'indirizzo stampato all'avvio). Tasti 1, 2, 3 dal menu.

- **Play** (`/play`): il gioco, come `labyrinth.play.server`.
- **Replays** (`/replay`): le partite salvate in `games\`.
- **Training** (`/live`): "Start a run…" lancia `train.alphazero` in background (output in `<run>\hub_train.log`),
  "Stop" equivale a Ctrl+C (le iterazioni finite restano salvate, poi riprendi con "resume").
  I grafici leggono `metrics.jsonl` della cartella scelta, quindi vedi anche una run lanciata da terminale.
  Le partite live compaiono una per iterazione, quando il training ne gioca una con `--live`.

Chiudendo il hub con Ctrl+C si ferma anche il training lanciato da lì.
I server separati (`labyrinth.play.server`, `labyrinth.replay.server`, `--live` del training) funzionano ancora.
