# bspdn_rl: first reinforcement-learning design of the BSPDN

A policy that reads a 10 × 10 power map and picks, for every tile, the nTSV / backside design that balances IR drop and
temperature (push) against nTSV count, lost cells and process cost (pull). It is trained on a fast model of the die and
the final design is checked with the full electro-thermal FEM loop of `bspdn_coupled`, then written to GDS.

It reuses the existing code unchanged: `bspdn_tiles` (templates, layout, reduced tile models, domain IR solve, GDS),
`bspdn_coupled` (electrical(), electrothermal(), package FEM with per-tile keff, keff cache) and `bspdn_thermal`
(leakage(T), stack). No decap in v1.

## The problem the RL solves

| | what |
|---|---|
| **State** (per tile) | power (own, 4 neighbours, 3 × 3, die mean, die peak), cell demand / sites, best possible utilisation, "no option fits" flag, distance to the die edge, package, current design (one-hot + pitch / slit / keep-out / BSM features), last IR drop / budget (own, neighbours, die worst), last ΔT / limit (own, die worst), step |
| **Action** (per tile) | one of 24 options = nTSV pitch {6.3, 12.6, 25.2 µm} × Mo slit {420, 840 nm} × keep-out {standard 50 nm, slit-first none} × BSM strap {0.224, 0.448 µm} |
| **Constraint** | options with utilisation > 0.88 are masked; if no option fits, the tile pays `p_util` |
| **Step** | the whole die is solved: leakage(T) → domain static IR solve (exact at DC) → R(T) on the drop → ΔT = G · P |
| **Reward** (per tile) | − [design cost + IR penalty + ΔT penalty + fit penalty]; 3 refinement steps per episode |

### Push and pull (all weights in `rl_config.toml [cost]`)

| knob | push (benefit) | pull (cost term) |
|---|---|---|
| denser pitch | lower IR drop (46 → 24 → 15 mV, whole die) | `w_ntsv` × nTSV count; more cells lost to keep-out (`w_cells_lost`) → utilisation can pass 0.88 |
| long slit | slightly lower R per nTSV (< 0.1 mV) | `w_ntsv` × 2.03 slit-size weight; more cells lost |
| slit-first (no keep-out) | no cells lost, dense pitch fits hot tiles | `w_slit_first` (process steps, yield) |
| wide BSM strap | lower IR drop (46 → 34 mV at 25.2 µm) | `w_bsm_wide` (backside routing area, coupling); wider stagger loses a few more cells |
| IR budget | | `p_ir` above 25 mV (soft, internal budget), `p_ir_limit` above 15 % VDD (M1.2) |
| ΔT | | `p_dT` above 15 K (M1.2) |
| temperature feedback | | hot tiles leak more and their wires resist more, so IR drop rises (built into the step) |

## Fast model (what the RL trains on)

* **IR drop:** `bspdn_tiles` domain static solve with the reduced tile model of each option (about 50 ms per die).
* **ΔT:** the package FEM is linear, so T_tile = 25 °C + G · P_tile. `thermal_green.py` builds G (100 × 100, K/W) once per
  package from 15 unit-power FEM solves (8-fold symmetry of the square; checked to 1e-7 K/W). It reproduces the saved FEM
  tile temperatures to 0.04 K. The template keff changes ΔT by < 0.01 K here, so one G serves every design.
* **Feedback:** leakage(T) (Lim 2013) and R(T) = R0 (1 + 0.0039 (T − 25)) (Todri-Sanial & Tan Eq. 8.8), lagged one step.

## The agent

One small network shared by all tiles (64-64 MLP, PPO, plain numpy, no torch). Each tile is one "agent" with its own
reward, so one die gives 100 samples per step and the policy works for any power map. Training maps: random hotspots,
peak 100–200 W/cm², plus the project map scaled into that range. One policy per package.

## How to run

```
pip install numpy scipy matplotlib scikit-fem pyamg gdstk
python thermal_green.py lidded h10     # once per package, ~5-15 min, 3 GB (out/green_*.npz is included)
python train.py lidded                  # ~4-8 min (out/policy_*.npz is included)
python verify.py lidded                 # RL design, references, FEM check, GDS, figures (~8 min)
python verify.py lidded --plots-only    # redraw figures
python advise.py lidded                 # next step: thermal advisor on the project map and 200 W/cm2 (~1 min)
python advise.py lidless --dT 15 --method gradual --seeds 900072
```
Same with `lidless`. Folder layout as for `bspdn_coupled`: `bspdn_rl/` next to `bspdn_tiles/`, `bspdn_thermal/`,
`bspdn_coupled/`, `bspdn_hier/` and `GAA_PDK.zip`. Each training worker holds the 24 tile models (about 2.2 GB), so
`workers = 2` is the default.

## Files

| file | content |
|---|---|
| `rl_config.toml` | knobs, budgets, push-pull weights, map ranges, training settings |
| `library.py` | the 24 options (bspdn_tiles templates built per keep-out / BSM config), merged context usable by `bspdn_coupled` |
| `thermal_green.py` | FEM Green's matrix per package |
| `env.py` | environment (state, masks, fast die model with feedback, per-tile reward), random power maps |
| `agent.py` | shared per-tile PPO policy in numpy |
| `train.py` | training with parallel episodes |
| `search.py` | references on the same model and cost: cheapest-fit, local search (coordinate descent) |
| `verify.py` | RL design on the project map and at 200 W/cm², references, full FEM electro-thermal check, GDS, figures |
| `plots.py` | figures (large text) |
| `thermal_advisor.py` | **step after the PPO design**: if the peak rise is over `[advisor] dT_target_K` (15 K), scale the power of each tile (LP or gradual loop on the env's G model, ≤ +30 % and ≤ 88 % utilisation per tile), PPO redesigns, IR and ΔT re-checked |
| `advise.py` | command line for it -> `out/advise_<package>.json`, `figs/advise_<package>_<map>.png` |
| `benchmark.py` | PPO vs earlier greedy repair vs local search on unseen random dies -> `out/benchmark_*.json` |
| `draw_gds.py` | pictures read back from the GDS: whole die, hottest tile, close zoom on one nTSV column -> `figs/gds/` (PNG, PDF) |
| `schematic.py` | three diagrams of the PPO loop: episode, PPO update, one tile -> `figs/schematic/` (PNG, PDF) |
| `compare_steps.py` | policies trained with 1 / 3 / 5 steps per episode on the 20 benchmark dies -> `figs/steps/`, `out/compare_steps_lidded.json` |
| `slides.py` | the two result slides (one trained episode; does it work?) -> `figs/slides/` (PNG, PDF, PPTX); needs the checkpoint run `train(..., name='ck_lidded', ckpt_at=(0, 2, 6, 25, 199))` |
| `out/` | `policy_*.npz`, `train_*.json`, `green_*.npz`, `verify_*.json`, `rl_design_*.gds` |
| `figs/` | learning curve, design maps, IR map, ΔT map, cost comparison, push-pull chart |

## Limits of v1

* Static IR drop only in the reward (the dynamic drop takes ~2 s per die). Decap is not a knob yet.
* ΔT is in the reward, but no nTSV knob moves it by more than 0.01 K in these packages: only power and package do.
  `thermal_advisor.py` closes this gap by changing the power map (notebook section 15). In the lidless package, the most-work
  15 K map is nearly the same flat map (about 31 W/cm²) for any input; `--method gradual` keeps the user's pattern
  and costs 1–3 % more work. Full FEM checks: `../bspdn_chip1cm/advisor/README.md`.
* BPR width is fixed by the GT2N PDK (32 nm) and the backside layer count by the global grid; both are not knobs yet.
* Tile edges assume identical neighbours (`bspdn_tiles` README); the error stays in the half-region at the edge.
