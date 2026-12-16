# Walking policy, round 4

The network that makes Ted walk in the twin. It was trained for 151 million steps (81 minutes on one RTX 2080 Ti) with Brax PPO.

| File | What it is |
|---|---|
| `params.pkl` | The trained weights: Brax PPO `(observation normaliser, policy network)`, actor (512, 256, 128). |
| `config.json` | Every PPO and environment setting used for this run. |
| `route_eval.txt` | How each snapshot during training did on the test route. |

**On the test route** (stand, walk forward at 0.10 m/s, turn left at 0.8 rad/s, walk backward at 0.08 m/s, stand), it walks forward at 0.105 m/s, turns at 0.83 rad/s and backs up at 0.074 m/s. It rocks ±6.4°, its head sways 39 mm and it never falls.

It runs with the training code in the [Open Duck Playground fork](https://github.com/TarunTomar122/Open_Duck_Playground/tree/ted-gooseby). See [docs/sim-and-training.md](../../docs/sim-and-training.md) for how to watch it walk.

On the real Ted (15 Dec 2026) it mostly slides its feet, but it goes roughly where it is told and stays up. Round 9 (`policies/r9_*`) does better in the twin; it has not been on the real robot yet.
