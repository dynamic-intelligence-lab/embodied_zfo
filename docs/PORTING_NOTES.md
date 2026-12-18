# Porting notes

Status, decisions and next steps for porting embodied_organs' `GridWorld` to a continuous
environment. Update this file whenever a step is completed or a decision is made.

_Last updated: 2026-12-14_

## Status

| Step | State | Where |
|---|---|---|
| 1. Movement | Done | `zfo/movement.py`, `tests/test_movement.py`, `viz/plot_movement.py`, `viz/animate_movement.py`, `viz/compare_steering.py` |
| 2a. Food placement | Done | `zfo/arena.py`, `tests/test_arena.py`, `viz/plot_food.py` |
| 2b. Eating rule | Done | `zfo/feeding.py`, `tests/test_feeding.py`, `viz/animate_feeding.py` |
| 3a. Glucose dynamics (was 2c) | Done | `zfo/metabolism.py`, `tests/test_metabolism.py` |
| 3b.1 Gymnasium env dynamics | Done | `zfo/env.py`, `tests/test_env.py`, `viz/animate_env.py` |
| 3b.2 Observation, option A (nearest k) | Done | `zfo/sensing.py`, `tests/test_sensing.py`, `zfo/env.py` (`obs_mode="nearest"`) |
| 3c. Pre-training fixes, first PPO run | Done | `zfo/env.py`, `training/train_ppo.py`, `runs/ppo/` (gitignored) |
| 3d.1 Inspect the trained agent | Done | `viz/animate_ppo.py` |
| Repo reorganized into packages | Done | `zfo/`, `training/`, `viz/`, `tests/`, `pyproject.toml` |
| Per-episode metrics saved (training + evaluation) | Done | `training/metrics.py`, `training/train_ppo.py`, `tests/test_metrics.py` |
| Analysis notebooks started (2026-10-29) | Done | `notebooks/ppo_analysis.ipynb`; `viz/animate_ppo.py` split into `load_model` / `make_animation` / `save_animation` so notebooks reuse it; command panel now shows only EAT held |
| Policy probing (2026-10-29) | Done | `training/probe.py`, `tests/test_probe.py`, notebook section "Policy probing" |
| Learning curves (2026-10-30) | Done | `viz/plot_training.py`, run `ppo_logged` (same config as `ppo`, with `train_episodes.npz`). Episodes are grouped by the rollout they ended in (one policy version each). Starvation ends within ~6 of 123 rollouts (~49k env steps); after that survival is capped at 120 s, so later learning needs `glucose_target_error` or reward |
| Observation-flag ablation (2026-11-02) | Done | `ZebrafishEnv(observe_can_eat=, observe_in_reach=)`, `train_ppo.py --hide`, runs `hide_can_eat`, `hide_in_reach`, `hide_both`; `viz/compare_training.py` (runs overlaid: survival / starved / eaten with the first-100k zoom, plus a `_homeostasis` figure of target error / EAT attempt rate; efficiency dropped as noise-dominated); results below |
| Stricter EAT cost: every press restarts the cooldown (2026-11-03) | Done | `ZebrafishEnv(eat_press_resets_cooldown=True)`, `train_ppo.py --eat-press-resets-cooldown`, run `eat_press_cost`; results below |
| EAT costs with both flags hidden (2026-11-03) | Done | runs `nocost_hide_both` (retrain of `hide_both` with strike metrics; reproduces it exactly), `eat_cost_hide_both`, `eat_press_cost_hide_both`; results below |
| New training defaults: flags hidden + attempt cost (2026-11-03) | Done | `training/train_ppo.py` (`HIDE_FLAGS`, `EAT_COST`, `run_env_kwargs`, `--eat-cost`), `tests/test_train_ppo.py`; decision below |
| 3d.2a Food regrowth (2026-11-03) | Done | `Arena(food_regrowth_interval=, max_food=)`, `Arena.regrow_food`, `Arena.sample_food_positions`, `ZebrafishEnv(food_regrowth_interval=)` (step 3, info `n_grown`), `train_ppo.py --food-regrowth-interval` (default 10 s), `tests/test_arena.py`, `tests/test_env.py`; section below |
| Batched regrowth (2026-11-05) | Done | `Arena(food_per_regrowth=)`, `ZebrafishEnv(food_per_regrowth=)`, `train_ppo.py --food-per-regrowth` (default 1), `tests/test_arena.py`, `tests/test_train_ppo.py`; Food regrowth section |
| 3d.2b 300 s episodes as default, first run (2026-11-03) | Done | `train_ppo.py` (`EPISODE_DURATION`, `--episode-duration`), run `default_300s`; section below |
| Limited sensing range sweep (2026-11-05) | Done (first look) | `train_ppo.py --sensing-range` (`SENSING_RANGE`, default None = arena diagonal), runs `sense15`, `sense25`, `sense40`; section below |
| Homeostatic-range reward (2026-11-10) | Built, first run | `metabolism.range_reward` / `in_range` (`GLUCOSE_RANGE`, `IN_RANGE_REWARD_RATE`, `STARVATION_PENALTY`), `ZebrafishEnv(reward_mode="range", glucose_range=, in_range_reward_rate=, starvation_penalty=)`, `train_ppo.py --reward range --glucose-range LOW HIGH --starvation-penalty P`; `viz/animate_ppo.py` shades the range for range-reward runs; run `sense15_range` (sensing 15, defaults, 1.5M steps): det. eval starved 0.27, glucose mean 30, 26 eaten (vs `sense15`, drive reward, 1M: 0.00, 46, 37); decision below |
| Intake per pellet as a run setting (2026-11-12) | Done, first run | `train_ppo.py --intake-amount G` (default `INTAKE_AMOUNT` = 10), always saved in `env_kwargs.json`; run `sense15_range_intake5` (as `sense15_range`, intake 5, 1.5M steps): det. eval starved 1.00 (30/30), 0.07 eaten, survives 157 s (random 50 s), mean move_cmd 0.01: it sits still and starves slowly. Training peaked at 0.6-0.7M steps (14% survive, 15 eaten, 190 s) then collapsed (1.4M+: 0% survive, 5 eaten); run `sense15_range_intake5_regrow5` (+ `--food-regrowth-interval 5`, same glucose/s as intake 10): starved 0.87, 18 eaten, 224 s, in range 37 s; design decisions entry |
| Starting glucose range as a run setting (2026-11-12) | Built, run training | `train_ppo.py --glucose-start LOW HIGH` (default `GLUCOSE_START` = (20, 80)), always saved in `env_kwargs.json`; `make_env` falls back to `GLUCOSE_START` for runs that lack it; run `sense15_range_intake5_regrow5_start0_100` (as `sense15_range_intake5_regrow5`, start glucose (0, 100)): worse than the (20, 80) run on either start range; design decisions entry |
| Run comparison panels updated (2026-11-12) | Done | `viz/compare_training.py`: time in glucose range replaces glucose target error (now that runs use the range reward), and no zoomed row by default (`--zoom N` adds it back); `figures/compare_intake5_regrow5_start.png` |
| Intake 10 / regrowth 10 s with start (0, 100), sensing 141 vs 15 (2026-11-19) | Done, first run | runs `sense141_range_intake10_regrow10_start0_100`, `..._seed1` (`--seed`; both never learned to eat: sit still, starved 30/30) and `..._seed2` (succeeds: starved 1/30, in range 281 s); intake 5 / regrowth 5 s seeds 0 and 1 both succeed and `sense15_range_intake10_regrow10_start0_100` (starved 0.73, 14 eaten); design decisions entry. `pandas` added to `environment.yml` |
| Final-model comparison figure (2026-11-19) | Done | `viz/compare_eval.py`: runs side by side on their evaluation episodes (`eval.npz`): survival, starved, eaten, time in range, mean glucose; dots per episode, mean ± SE, random policy mean; repeated `--labels` pool seeds. Use it (not training curves) to compare final performance. `figures/compare_start0_100_eval.png` (sensing 141 vs 15, intake 10 vs 5, start (0, 100)) |
| Wall-contact observation (2026-11-20) | Done, first run | `ZebrafishEnv(observe_wall=True)` appends `hit_wall` (last move pushed into a wall) to the internal state; `train_ppo.py --observe-wall` (default off, always saved in `env_kwargs.json`); `probe_observations(hit_wall=)`; tests in `test_env.py`, `test_train_ppo.py`, `test_probe.py`; design decisions entry. Run `sense15_range_intake10_regrow10_start0_100_wall` (as `sense15_range_intake10_regrow10_start0_100` + `--observe-wall`, seed 0, 1.5M steps): det. eval starved 4/30 vs 22/30, 37 eaten vs 14, in range 132 s vs 64 s, glucose mean 36 vs 20, move 0.51 vs 0.16. Blind probe: no contact = cruise straight (move 0.5-1.2 rising with glucose, turn ~0); contact = stop and turn hard right (move ~0, turn -1.05). Training curves separate from ~0.4M steps. One seed each. `figures/compare_sense15_wall_eval.png`, `compare_sense15_wall.png`. Run `sense141_range_intake10_regrow10_start0_100_wall` (seed 0): learns (starved 1/30, 46 eaten, in range 257 s, glucose mean 46), like no-wall seed 2 (1/30, 38, 281 s, 49); no-wall seeds 0 and 1 never learned to eat. Not evidence that the flag helps with full vision: no-wall succeeds on 1 of 3 seeds, and the wall run's seed 0 is not paired with no-wall seed 0 (the extra input changes the network's initialization). `figures/compare_sense141_wall_eval.png`, `compare_sense141_wall.png` |
| 5 seeds per wall condition (2026-11-20) | Done | runs `sense{141,15}_range_intake10_regrow10_start0_100_wall_seed{1..4}` (seed 0 = the existing `_wall` runs; identical `env_kwargs.json`, 1.5M steps). Det. eval per seed, sensing 141: starved 0.03 / 0.03 / 0.10 / **1.00** / 0.03, in range 257 / 270 / 256 / 9 / 263 s; seed 3 never ate in training (starved 1.00 throughout). Sensing 15: starved 0.13 / 0.50 / 0.13 / **0.97** / 0.20, in range 132 / 99 / 160 / 7 / 82 s; seed 3 did learn in training (sampled actions, last 0.5M steps: 38 eaten, starved 0.30), so its eval failure is the mean-action artifact again. Mean ± SE across seeds (n = 5): in range 211 ± 51 vs 96 ± 26 s, starved 0.24 ± 0.19 vs 0.39 ± 0.16. Full vision: 4/5 seeds learn and those are better than any sensing-15 seed. With the wall flag, sensing 141 succeeds on 4/5 seeds, vs 1/3 without (no-wall seeds 0-2), which is suggestive but not paired. `figures/compare_wall_5seeds_eval.png`. `compare_eval.py` now treats the seed as the unit (2026-11-20): per-seed means as open markers, black marker = mean ± SE across seeds (single runs keep SE over episodes). `compare_training.py` takes at most 4 runs, so it cannot overlay 5 seeds yet; per-seed learning-curve aggregation is the open step |
| **3d.2c Planning horizon vs food depletion** | **Next** | `training/train_ppo.py` (`HORIZON`) |
| MLP size as a run setting (2026-11-30) | Built, first run | `ppo.net_arch` / `ppo.critic_net_arch` in the YAML config (see next row; was briefly `--net-arch` / `--critic-net-arch` flags, never used for a run). For experiments with bigger actor/critic MLPs. Run 2026-12-02: `configs/sense15_net128.yaml` (`base: sense15.yaml`, `net_arch: [128, 128]`, critic follows), runs `sense15_net128{,_seed1..4}` vs 64x64 `sense15_circle_seed{0..4}`. Det. eval, mean ± SE across seeds (n = 5), 128 vs 64: starved 0.18 ± 0.06 vs 0.20 ± 0.06, eaten 33.9 ± 1.3 vs 31.1 ± 1.2, in range 118 ± 15 vs 135 ± 12 s, glucose mean 36.2 ± 1.0 vs 34.9 ± 1.9. No clear difference: network size is not the bottleneck at this setting. `figures/compare_sense15_net128_eval.png`. 256x256 (`configs/sense15_net256.yaml`, runs `sense15_net256{,_seed1..4}`, 2026-12-02): det. eval worse, starved 0.58 ± 0.15 (seeds 0.80 / 0.10 / 0.77 / 0.87 / 0.37), eaten 22.6 ± 3.3, in range 98 ± 6 s. Mostly the mean-action artifact: sampled-action eval (same 30 episodes, scratch script) gives starved 0.09 ± 0.03 / 0.19 ± 0.05 / 0.23 ± 0.13 and eaten 36.3 / 36.1 / 34.6 for 64 / 128 / 256, with only 256 seed 0 still failing (starved 0.73; last 0.3M training steps 0.47). Training episodes (last 0.3M steps): starved 0.20 / 0.19 / 0.30, eaten 33.7 / 35.0 / 32.7. Bigger MLPs do not help; 256 makes the mean action less representative of the policy. `figures/compare_sense15_netsize_eval.png` (det. eval, all three sizes) |
| MLP depth, sense15, 5 seeds (2026-12-04) | Done, first run | `configs/sense15_4layer.yaml` / `sense15_6layer.yaml` (user's; `base: sense15.yaml`, `net_arch` 4 / 6 layers of 64, critic follows), runs `sense15_{4,6}layer{,_seed1..4}` vs 2x64 `sense15_circle_seed{0..4}`. Means ± SE across seeds, 2 / 4 / 6 layers. Learning onset (first rollout with starved < 0.8): 2x64 115-156k steps, 4x64 115-254k, 6x64 156-180k: deeper starts later. Training episodes, last 0.3M steps: starved 0.19 ± 0.05 / 0.28 ± 0.05 / 0.34 ± 0.04, eaten 33.7 / 31.9 / 29.6, in range 111 ± 9 / 124 ± 6 / 135 ± 4 s (deeper: more time in range but more starvation). Det. eval: starved 0.20 ± 0.06 / 0.34 ± 0.18 / 0.49 ± 0.17, seed spread large (4x64 seed 3 starved 1.00 in eval vs 0.45 in training; 6x64 seeds 0.00-0.90), so partly the mean-action artifact seen with 256x256; not checked with sampled-action eval. Depth does not help. `figures/compare_sense15_depth.png` (`--zoom 300000`), `_eat.png`, `_eval.png` |
| YAML run configs replace the training flags (2026-11-30) | Done | `training/config.py`, `configs/default.yaml`, `configs/sense15_range_intake10_regrow10_start0_100_wall.yaml` (example: reproduces that run's `env_kwargs.json`), `train_ppo.py --config / --name / --seed / --set`, `tests/test_config.py`; `viz/plot_training.py` and `compare_training.py` read each run's rollout size from its config; `pyyaml` added to `environment.yml`. Default config checked bit-identical to the old script (16k-step run: same weights and eval). Decision below |
| Circular arena (2026-11-30) | Built, default for new runs, not yet trained | `ZebrafishEnv(arena_shape="circle")` / `Arena(shape=)`, `movement.enforce_bounds(..., shape)` / `step_pose(..., shape)`, `Arena.random_position` (uniform over the disc), `Arena.max_distance` (default `sensing_range`), `Arena.outline` (drawing, replay's sensing-disc clip); `configs/default.yaml` sets `arena_shape: circle`; tests in `test_movement.py`, `test_arena.py`, `test_env.py`. Decision below |
| Circle arena, sense15, 5 seeds (2026-11-30) | Done, first run | runs `sense15_circle_seed{0..4}` (`--config sense15`: default.yaml = circle, range reward, wall flag, start (0, 100), `n_food` 15, 1.5M steps; + `sensing_range` 15). Det. eval, seed means: starved 0.07 / 0.20 / 0.07 / 0.33 / 0.33 (mean 0.20 ± 0.06 SE across seeds), eaten 31.1, in range 135 s, glucose mean 35; random: starved 1.0. vs the square wall seeds (`sense15_range_intake10_regrow10_start0_100_wall{,_seed1..4}`): starved 0.39 ± 0.16 (one seed never learned to eat), eaten 24.7, in range 95 s, glucose 29. All 5 circle seeds learn; circle seeds vary less. Confounded: the circle runs also have `n_food` 15 (regrowth cap 15 vs 20; density about equal, 0.0019 vs 0.0020 per unit^2). `figures/compare_sense15_circle_vs_square_eval.png` |
| Food-rich wedge (2026-12-04) | Built, not yet trained | `Arena(food_wedge=(start, end), wedge_regrowth_interval=)` / same `ZebrafishEnv` args (circle only): a second regrowth clock grows one pellet every `wedge_regrowth_interval` s uniformly in the wedge (angles from the arena center), and the ordinary regrowth then places its pellets in the rest of the arena; `max_food: .inf` removes the cap. `arena.in_wedge` (vectorized; for the occupancy metric later), `Arena.draw` shades the wedge. `configs/sense15_wedge.yaml`: top-right quadrant (0 to 90 deg, 1/4 of the area), wedge 0.2 pellets/s, rest 0.05/s (12x sparser per area; alone it cannot hold glucose, ~0.13-0.15/s needed), no cap, initial 15 pellets uniform, sense15 observation. Idle-agent check: 90 pellets by 300 s, 62 in the wedge. Without a wedge the food stream is bit-identical to before (checked against the committed `arena.py`). Tests in `test_arena.py`, `test_env.py`. **Metric `in_wedge_time`** (2026-12-04): s with the agent's position (after each step) in the wedge, time after starvation outside; the env adds `info["in_wedge"]` only when a wedge is set, and `episode_metrics` adds the metric only then, so it is in `train_episodes.npz`, `eval.npz` and the training logs of wedge runs only; `plot_training.py`, `compare_training.py` and `compare_eval.py` add a panel when a run has it. Random policy on `sense15_wedge` (10 eval episodes): 27% of alive time in the wedge, about its area fraction (25%). Tests in `test_metrics.py`. Controls: Open questions |
| Food-rich wedge, 5 seeds (2026-12-04) | Done, first run | runs `sense15_wedge{,_seed1..4}` (`configs/sense15_wedge.yaml`, 1.5M steps, ~6 min each). **Time in the wedge, fraction of alive time** (pooled over episodes per seed, then mean ± SE across seeds): det. eval 0.68 ± 0.01 (seeds 0.65-0.71), random policy 0.23, training episodes before 0.1M steps 0.28 ± 0.01, last 0.3M 0.69 ± 0.01; area fraction 0.25. Rises with learning to eat (~0.12-0.2M steps), then flat. Early in training the agents overeat the accumulated wedge food (~60 pellets per episode at 0.2-0.3M steps), then settle at ~35 as time in range climbs (to ~230 s by 1.5M; uniform sense15 ~110 s, but the wedge arena has 2.5x the total food rate, so not comparable). Training, last 0.3M: starved 0.18 ± 0.02, eaten 35.2. Det. eval: starved 0.09 ± 0.03, in range 172 ± 53 s, bimodal across seeds (276 / 254 / 10 / 235 / 83 s); seed 2 under-eats under the mean action (EAT attempt rate 0.02, glucose mean 30, vs 227 s in range in training), seed 4 too (83 vs 222 s): the mean-action artifact again. **Control: uniform food at the same total rate (2026-12-04)**: the 5 models re-evaluated (`training/evaluate_run.py --tag uniform --set env.wedge_regrowth_interval=16.0 env.food_regrowth_interval=5.333333333333333`: 0.0625/s in the wedge, 0.1875/s outside = equal density, total 0.25/s, no cap, same 30 episodes; the wedge stays defined only to measure occupancy): time in wedge falls to 0.24 ± 0.01 of alive time (seeds 0.22-0.26; random 0.28), from 0.68 ± 0.01 with wedge food; starved 0.07 ± 0.03, eaten 30.1, in range 176 s, all as with wedge food. So the occupancy is food-following: the agents go where the food is and have no preference for the place itself (expected without a position cue or memory). `figures/compare_sense15_wedge_vs_uniform_food_eval.png`. Replay: `figures/ppo_sense15_wedge_uniform_seed10000.mp4` (`animate_ppo.py --tag uniform --set ...`; 41 eaten, 288 s in range, 28.5 s in the wedge, still shaded as the measured region) vs `ppo_sense15_wedge_seed10000.mp4` (wedge food: 39 eaten, 207 s in the wedge). `figures/compare_sense15_wedge.png` (vs uniform `sense15_circle`, `--zoom 300000`), `_eat.png`, `_eval.png` |
| Position input on the wedge arena, 5 seeds (2026-12-09) | Done, first run | `ZebrafishEnv(observe_position=True)` appends the agent's (x, y), scaled to [-1, 1] about the arena center, to the internal state after hit_wall (default False; `default.yaml` sets `false`); no world-frame heading, no memory. `probe_observations(x=, y=)`; tests in `test_env.py`, `test_probe.py`. `configs/sense15_wedge_xy.yaml` (`base: sense15_wedge.yaml` + `observe_position: true`, one-off experiment), runs `sense15_wedge_xy{,_seed1..4}`, uniform-food control as for `sense15_wedge` (`evaluate_run.py --tag uniform`, same overrides). Time in wedge as a fraction of alive time, pooled per seed, mean ± SE across seeds, x,y vs no x,y: **sampled actions** (same 30 episodes; now saved as `eval_sampled.npz` / `eval_uniform_sampled.npz`, next row but one): wedge food 0.68 ± 0.01 vs 0.71 ± 0.01, **uniform food 0.28 ± 0.01 (seeds 0.28 / 0.32 / 0.28 / 0.24 / 0.29) vs 0.25 ± 0.01**; random policy 0.28, area 0.25. Det. eval: uniform 0.34 ± 0.02 vs 0.24 ± 0.01, but the excess comes from seeds 0, 1, 4 (0.41 / 0.35 / 0.37), which starve 0.53-0.87 under the mean action (training, last 0.3M: 0.08 / 0.37 / 0.34): the mean-action artifact; the two seeds that eat well under it are at 0.28 / 0.29. So at most a weak place preference: with position the agents stay where food is, as without it. Performance a little worse with x,y: sampled eval, wedge food, starved 0.15 vs 0.07, eaten 34.8 vs 38.8, in range 241 vs 263 s; training last 0.3M, starved 0.24 ± 0.05 vs 0.18 ± 0.02, in range 213 ± 12 vs 232 ± 5 s; learning onset the same (~0.15-0.2M steps). Seeds are not paired (the extra inputs change the initialization). `figures/compare_sense15_wedge_xy_eval.png` (det. eval, wedge and uniform, both configs), `compare_sense15_wedge_xy.png` / `_eat.png` (seed 0 of each) |
| Position + heading input on the wedge arena, 5 seeds (2026-12-09) | Done, first run | `ZebrafishEnv(observe_heading=True)` appends the world-frame heading as (cos, sin) after (x, y) (default False; `default.yaml` sets `false`); `probe_observations(heading=)`; tests in `test_env.py`, `test_probe.py`. `configs/sense15_wedge_xy_heading.yaml` (`base: sense15_wedge_xy.yaml` + `observe_heading: true`), runs `sense15_wedge_xy_heading{,_seed1..4}`. **Sampled-action eval** (`evaluate_run.py --sampled`, tags `sampled` and `uniform_sampled`, saved for all 15 wedge runs), time in wedge as a fraction of alive time, no position / x,y / x,y + heading: wedge food 0.71 ± 0.01 / 0.68 ± 0.01 / **0.79 ± 0.02**; **uniform food 0.25 ± 0.01 / 0.28 ± 0.01 / 0.43 ± 0.03** (seeds 0.53 / 0.36 / 0.42 / 0.46 / 0.36; random 0.28, area 0.25). With heading the agents go to the wedge even when its food is gone, and pay for it: on uniform food starved 0.33 ± 0.13 (wedge food 0.07 ± 0.03), eaten 32.8 vs 39.8, in range 201 ± 26 vs 264 ± 9 s; the seed with the most wedge time (seed 0: 0.53) starves most (0.70). So position + heading gives a learned place preference; position alone does not (it can recognize the wedge but not steer to it). **Why uniform food is worse / noisier for them** (sampled, per-episode, scratch): starvation in every other condition is ~10/150 episodes that start very hungry (glucose ~20, dead within ~60 s, 3-5 eaten); x,y + heading on uniform food adds ~40 trapped episodes (49 starved: start glucose 47, 10 eaten, starve at ~116 s, no food in view 56% of the time vs 12% in survivors, and in the wedge 87% of that time, mostly along its outer wall): it eats the sparse wedge food, then the no-food-in-view rule keeps it in the wedge, out of sensing range (15) of the food elsewhere. Starvation by start glucose 20-50 / 50-100: wedge food 0.00 / 0.02, uniform 0.51 / 0.21. **Occupancy maps** (`figures/occupancy_sense15_wedge_position.png`, sampled, 5 seeds pooled): on uniform food with food in view both agents spread over the arena (in wedge 24% / 34%); with no food in view (10% / 18% of time) no-position hugs the whole wall (30%), x,y + heading sits in the wedge (72%), mostly along its outer wall. Occupancy does not separate homing from staying; facing-the-wedge index with no food in view outside it is +0.1 to +0.33 (no position ~0): homing analysis open. On wedge food performance equals the no-position runs (starved 0.07, eaten 39.8, in range 264 s; training last 0.3M: starved 0.18 ± 0.04, in range 233 ± 12 s, wedge fraction 0.79 ± 0.01 vs 0.69 ± 0.01). Det. eval again misleading (seeds 0 and 4 starve 0.97 / 0.93 on wedge food): rollouts (scratch) show the failing seeds hungry (glucose ~15) and still for ~85% of steps, always with a pellet sensed 2-3 units away (just past eat_radius 2) or off the mouth cone, EAT held (mean eat ~0.9), mean move slightly negative (clipped to 0) and turn ~0: they stop at the edge of reach and never close the last unit, for bouts up to 160 s. In training the move noise (std 0.2-0.3; a forward sample on ~20-27% of steps there) closes the gap. A different form of the mean-action artifact than in `sense15_wedge_seed2` / `sense15_wedge_xy_seed4`, which sit with the pellet in reach but mean eat 0.3-0.45 < EAT_THRESHOLD. Both come from the final approach relying on action noise; not specific to the heading input (det. starved: no position 0.09, x,y 0.45, x,y + heading 0.52; training starvation equal). `figures/compare_sense15_wedge_position_sampled_eval.png` (all three configs, wedge and uniform food, sampled), `compare_sense15_wedge_position.png` / `_eat.png` (training, seed 0 of each) |
| Sampled-action re-evaluation (2026-12-09) | Done | `training/evaluate_run.py --sampled` (PPO actions drawn from its Gaussian, draws seeded with `SEED`; `--set` optional; `eval_TAG.yaml` records `actions`), `metrics.ppo_policy(model, deterministic=)`; `viz/compare_eval.py` titles the figure with the action mode (from `eval_TAG.yaml`; eval.npz = deterministic). Test in `test_metrics.py`. Use it whenever the mean action misrepresents the policy |
| Homing (release) test, no position vs x,y + heading (2026-12-11) | Done, first run | `training/homing.py` (`release_run`, `run_releases`, `homing_metrics`, `true_vs_phantom`; CLI `--names RUN ...` writes `runs/RUN/homing.npz` + `homing.yaml`), `viz/plot_homing.py` (`figures/homing_OUT.png`, `_map.png`), `ZebrafishEnv.reset(options={"position", "heading", "glucose"})` (replaces the random draws after they are made; food avoids the given position), tests in `test_homing.py`, `test_env.py`. **Setup:** the run's env with no food at all (`n_food` 0, both regrowth clocks off), so the sensor reads "nothing sensed" throughout; releases from 3 radii (15 / 30 / 45) x 16 angles (4 per quadrant, none on a border) x 8 headings x 4 repeats, at start glucose 40 and 70, 30 s each, sampled actions (seed per run: 20000 + 1000 x training seed + glucose index, so seeds do not share action noise). Without food the agents swim ~7 units/s and starve in ~25-45 s, hence 30 s. **Phantom control:** the start set is symmetric under a quarter turn, so each measure toward the true wedge is compared with the same measure toward its 3 rotated copies at the same position relative to the start; a position-blind agent is rotation-equivariant, so the two agree up to noise (checked exactly in `test_homing.py` with a constant policy). Measures (from starts outside the wedge): reach (enters the target sector within 30 s), latency (s, censored at 30), approach speed toward the sector centroid over the first 3 s; from starts inside a sector: time to leave it (staying). **Results** (mean ± SE across 5 seeds, true / phantom): no position, glucose 40: reach 0.62 ± 0.07 / 0.63 ± 0.07, latency 17.2 / 17.2 s, approach 0.94 / 0.97, exit 6.2 / 6.1 s; glucose 70: 0.69 / 0.70, 18.9 / 18.9 s, 0.38 / 0.38, 9.2 / 9.2 s: no homing and no staying, every seed on the identity line. x,y + heading, glucose 70: reach **0.98 ± 0.02 / 0.43 ± 0.06**, latency 7.9 ± 0.9 / 21.1 ± 1.0 s, approach 2.5 ± 0.6 / 0.8 ± 0.3 units/s, exit 16.9 ± 2.4 / 5.0 ± 0.5 s, all 5 seeds; glucose 40: reach 0.75 ± 0.14 / 0.33 ± 0.06, latency 11.9 ± 3.5 / 22.2 ± 1.1 s, approach 4.6 ± 0.7 / 1.7 ± 0.4, exit 18.3 ± 4.0 / 5.7 ± 1.5 s, but seed 1 does not home when hungry (reach 0.26 / 0.49, exit 8.0 / 11.2 s) while it does at 70 (1.00 / 0.44). So the x,y + heading agents both home (head straight for the wedge from anywhere, first-3-s displacement aimed at it in the map) and stay (3x longer to leave it); the 0.43 uniform-food occupancy is not only staying. Map: no-position agents swim out to the wall and along it, no direction preference. No-position seeds 1-3 starve at 25-30 s from glucose 40 (52-100% of releases); latency is censored at 30 s either way and true and phantom are affected alike. `figures/homing_sense15_wedge_position.png`, `_map.png`. **Trajectories** (`viz/plot_homing_tracks.py`, `training.homing.load_release`; `figures/homing_tracks_sense15_wedge_position.png`): all 15 runs (no position / x,y / x,y + heading x 5 seeds), glucose 40, one sampled 30 s release from each of 4 starts at radius 30 (135 / 195 / 255 / 315 deg, mirror pairs about the wedge's bisector, facing the nearest wall). No position: out to the wall and around it in either direction, or tight circling in place (seed 0); x,y looks the same (wall-following, loops), no paths aimed at the wedge; x,y + heading seeds 0, 3, 4: near-straight paths into the wedge from every start, then along its outer wall; seed 2 heads that way but slowly, in small loops; seed 1 loops near its starts and does not reach it (matches its glucose-40 numbers). |
| Torus arena (2026-12-14) | Built, not yet trained | `ZebrafishEnv(arena_shape="torus")` / `Arena(shape="torus")`: the `arena_size` box with periodic edges instead of walls (swim out of one edge, come in at the opposite one). `movement.displacement(origin, points, period)` (shortest vector across the edges) used by `feeding.food_in_reach` / `nearest_food_in_reach`, `sensing.nearest_food_observation` / `egocentric_bearing` (new `period=None` argument; `Arena.period` is `size` for a torus, else None), the food placement's distance to the agent, and `policies.forage_action`; `enforce_bounds` wraps with mod. `viz.style.trail_segments` drops trail segments that cross an edge (`animate_env.py`, `animate_ppo.py`). Tests in `test_movement.py`, `test_feeding.py`, `test_sensing.py`, `test_arena.py`, `test_env.py`. Scripted forager check (scratch): 21 eaten, 8 wraps in 120 s, chases pellets across the edges. Demo video `viz/animate_torus.py` -> `figures/torus_demo.mp4` (torus only, 60 x 60, sensing 10, a scripted policy that sees only the observation): 27 eaten, 8 wraps in 60 s; `--sensing-range 5` -> `torus_demo_sense5.mp4`: 11 eaten, 17 wraps, glucose 40 -> 20. Not the default; select with `--set env.arena_shape=torus` or a config. Decision below |
| Torus arena, sense10, 5 seeds (2026-12-14) | Done, first run | `configs/sense10_torus.yaml` (default.yaml + `arena_shape: torus`, `observe_wall: false`, `sensing_range: 10`; food as default, n_food 15, a pellet every 10 s, so ~21% sparser than the circle runs), runs `sense10_torus{,_seed1..4}` (1.5M steps, 5 in parallel). All 5 learn: onset (first 16k-step window with starved < 0.8) at 147-459k steps (circle sense15: 98-147k). Training, last 0.3M steps, mean ± SE across seeds, torus sense10 vs circle sense15 (`sense15_circle_seed{0..4}`): starved 0.23 ± 0.03 vs 0.20 ± 0.05, eaten 31.3 vs 33.7, in range 78 ± 2 vs 111 ± 9 s, glucose mean 31.9 vs 34.9. Sampled-action eval (`evaluate_run.py --sampled --tag sampled`, saved for both sets): starved 0.11 ± 0.04 vs 0.09 ± 0.03, eaten 35.1 vs 36.3, in range 90 ± 6 vs 126 ± 12 s, glucose mean 35.1 vs 37.4. Det. eval: seed 2 starves 0.97 (sampled 0.10): the mean-action artifact again; the others 0.00-0.13. Learning curves `figures/training_sense10_torus{,_seed1..4}.png`; sampled replay `figures/ppo_sense10_torus_seed10000_sampled.mp4` (36 eaten, 70 s in range, no starvation; `animate_ppo.py` now draws the agent at its periodic copies in a torus, `viz.style.periodic_offsets`). So the agents survive about as well on the torus, but spend less time in range; confounded (sensing 10 vs 15, food density, no walls), so not a test of the arena shape alone. `figures/compare_sense10_torus_sampled_eval.png` |
| Circle, sense10, food density matched to the torus, 5 seeds (2026-12-14) | Done, first run | `configs/sense10_circle.yaml` (default.yaml circle + `arena_size: [112.838, 112.838]`, area 10000 = the torus box, so n_food 15 and a pellet every 10 s give the same density and food rate; `sensing_range: 10`; wall flag on as in default.yaml), runs `sense10_circle{,_seed1..4}`. **Much worse than the torus.** Sampled-action eval (tag `sampled`; mean ± SE across seeds), circle sense10 vs torus sense10: starved 0.72 ± 0.10 vs 0.11 ± 0.04 (seeds 0.60 / 0.93 / 0.77 / 0.90 / 0.40), eaten 14.1 ± 2.4 vs 35.1 ± 0.4, in range 47 ± 5 vs 90 ± 6 s, glucose mean 23.5 vs 35.1. Training, last 0.3M: starved 0.63 ± 0.09 vs 0.23 ± 0.03, eaten 14.8 vs 31.3. Onset 246-426k steps (torus 147-459k); eaten plateaus at ~15-20 per episode from ~0.8M steps. **Blind search differs** (scratch, 6 sampled episodes per seed): no food sensed 77-92% of the time vs 70-74%; when blind the circle agents creep (mean move_cmd 0.22-0.42 vs 0.60-0.68 on the torus; |turn| 0.13-0.22 vs 0.17-0.26) and are within 3 units of the wall only 6-26% of that time (so not wall-trapped as in the 2026-11-05 sensing sweep). So with short sensing the circle agents learn a slow, low-coverage search and the torus agents a fast one; why (walls ending straight runs, the larger diameter 112.8 vs 70.7 max distance on the torus) is open. Deterministic eval (train_ppo.py): starved 0.33-0.97. Replay `figures/ppo_sense10_circle_seed10000_sampled.mp4` (seed 0: a good episode, 35 eaten, but blind and slow near the wall for ~30 s with the food in the middle). `figures/compare_sense10_torus_vs_circle_sampled_eval.png` (all three settings), `compare_sense10_torus_vs_circle.png` / `_eat.png` (training, seed 0 of each), `training_sense10_circle{,_seed1..4}.png`. Seed-pooled learning curves (`compare_training.py`, repeated labels): `figures/compare_sense10_torus_5seeds.png` (torus alone) and `compare_sense10_torus_vs_circle_5seeds.png` / `_eat.png` (all three settings, 5 seeds each): circle sense10 starvation stays ~0.6-0.8 to the end and eaten flat at ~15 from ~0.8M steps; torus keeps improving slowly to 1.5M (starved ~0.2, eaten ~32, in range ~80 s); `compare_sense10_torus_vs_circle10_5seeds.png` / `_eat.png` and `compare_sense10_torus_vs_circle10_sampled_eval.png`: the same without circle sense15 |
| MLP width with a tuned learning rate, torus sense10 (2026-12-17) | Done, first run | Redo of the 2026-12-02 width comparison (64 / 128 / 256 tested only at the 64x64 hyperparameters, so it did not rule out bigger nets) on `sense10_torus`, each width at its own learning rate, evaluated with sampled actions. Configs `sense10_torus.yaml` (64x64), `sense10_torus_net128.yaml`, `sense10_torus_net256.yaml`; rate set with `--set ppo.learning_rate=`. **Protocol (decision):** (1) tuning: learning rate 3e-5 / 1e-4 / 3e-4 / 1e-3 (log grid around SB3's 3e-4; lower values since bigger nets usually want them) x 3 widths x seeds 0-2, runs `sense10_torus{,_net128,_net256}_lr{3e-5,1e-4,3e-4,1e-3}{,_seed1,_seed2}` (64x64 at 3e-4 = the existing `sense10_torus{,_seed1,_seed2}`); (2) pick per width the rate with the highest mean sampled-eval `in_range_time` across seeds (matches the range reward, and starved episodes end early so it also penalizes starvation; starved reported too); (3) final: the chosen rate per width on fresh seeds 3-7 (so the seed noise that won the selection does not inflate the comparison), sampled eval (`evaluate_run.py --sampled --tag sampled`), `compare_eval.py` / `compare_training.py`. Learning rate only for now; batch size / epochs / clip range next if the rate alone changes the picture. 1.5M steps (sense10_torus's). **Tuning results** (sampled eval, in_range_time s, mean ± SE over seeds 0-2; starved in brackets), 64 / 128 / 256: 3e-5: 40 ± 1 (0.79) / 44 ± 3 (0.83) / 46 ± 2 (0.83); 1e-4: 44 ± 15 (0.76) / 65 ± 2 (0.54) / 60 ± 2 (0.62); 3e-4: 90 ± 7 (0.09) / 92 ± 6 (0.11) / 77 ± 2 (0.20); 1e-3: 107 ± 11 (0.06) / 93 ± 10 (0.36) / 113 ± 5 (0.26). Low rates are too slow at 1.5M steps for every width. The best rate was the top of the grid for 64 and 256, so 3e-3 was added for all widths (`_lr3e-3`) before choosing. 3e-3: 123 ± 10 (0.02) / 69 ± 32 (0.40; seed 2 collapsed, starved 1.00) / 102 ± 16 (0.21). **Chosen:** 256 -> 1e-3 (peak); 128 -> 3e-4 (ties 1e-3 on in_range, 92 vs 93, with a third of the starvation, 0.11 vs 0.36; decision: break in-range ties on starved); 64 still best at the grid top, so 1e-2 added for 64 only (`sense10_torus_lr1e-2`): all 3 seeds fail (starved 1.00, eaten 0), so 64 -> 3e-3 (`sense10_torus_lr3e-3_seed{3..7}`). Final seeds 3-7: `sense10_torus_net256_lr1e-3_seed{3..7}`, `sense10_torus_net128_lr3e-4_seed{3..7}`. **Final (seeds 3-7, sampled eval, mean ± SE across seeds), 64 @ 3e-3 / 128 @ 3e-4 / 256 @ 1e-3:** in range 100 ± 4 / 83 ± 6 / 106 ± 6 s, starved 0.27 ± 0.12 / 0.27 ± 0.06 / 0.23 ± 0.10 (seeds 64: 0.03-0.73, 256: 0.00-0.53), eaten 30.0 / 32.8 / 31.8, survival 273 / 282 / 278 s; training, last 0.3M steps: starved 0.18 / 0.32 / 0.19, in range 104 / 77 / 95 s. Untuned reference (64 @ 3e-4, `sense10_torus{,_seed1..4}`): in range 90 ± 6, starved 0.11 ± 0.04. **Reading:** (1) with each width at its own rate, width still makes no clear difference (128 a little lower in range, all starve ~0.25); 256 is no longer worse than 64, so its 2026-12-02 deficit was its rate (at 3e-4 here: 77 s vs 90). (2) The winners lost ground on fresh seeds (64 @ 3e-3: 123 s / starved 0.02 on seeds 0-2 vs 100 s / 0.27 on 3-7): 3 seeds overstate a rate's advantage, which is why fresh seeds were used. (3) Selecting on in_range_time picked high rates that gain ~10-15 s in range over the untuned 64x64 but starve more (0.23-0.27 vs 0.11), and high rates are less reliable across seeds; a selection metric that weights starvation would likely pick lower rates. `figures/compare_sense10_torus_netsize_tuned.png` / `_eat.png`, `compare_sense10_torus_netsize_tuned_sampled_eval.png` |
| No glucose input, torus sense10, 5 seeds (2026-12-17) | Done, first run | `ZebrafishEnv(observe_glucose=False)` drops the glucose level from the observation (default True, so older runs replay unchanged; `obs_mode="internal"` with nothing internal observed raises); `training/probe.py` drops the column too; tests in `tests/test_env.py`, `tests/test_probe.py`. `configs/sense10_torus_noglucose.yaml` (`base: sense10_torus.yaml`, `observe_glucose: false`): the observation is only the nearest pellet's proximity, cos and sin of the bearing. Question: how much the torus agent uses its internal state; without it, it must follow one eating policy at every glucose level while the range reward still depends on glucose. Runs `sense10_torus_noglucose{,_seed1..4}`, sampled eval (tag `sampled`), compare with `sense10_torus{,_seed1..4}`. **Result: without glucose the agents do not forage at all.** Sampled eval, no glucose vs torus sense10 (mean ± SE across seeds): starved 1.00 in every episode vs 0.11 ± 0.04, eaten ~0 vs 35.1, survival ~107 s vs ~293 s (random policy ~53 s), in range ~10 s (random level) vs 90 s, glucose mean 17.6 vs 35.1. Training: eaten rises to ~4 per episode around 0.3-0.5M steps, then falls back to ~0 by 1.0M; last 0.3M steps the agents nearly stop swimming (mean move_cmd 0.05 vs 0.55), still turn (|turn| 0.35) and press EAT (0.43 vs 0.56), so they outlive the random policy only by spending less glucose on movement. Why the early foraging is lost is open (the starvation penalty comes ~100 s away, beyond the 30 s discount horizon, and without glucose the critic cannot tell how close it is). `figures/compare_sense10_torus_noglucose_5seeds.png` / `_eat.png`, `compare_sense10_torus_noglucose_sampled_eval.png` |

201 tests pass (`pytest -q`). Paths are relative to the repo root; files were moved into packages on
2026-10-26 (layout and commands in `CLAUDE.md`). The reorganization is committed; the per-episode metrics work (2026-10-27) is not committed yet.

## First PPO run (2026-10-26)

1M steps (123 updates, ~3 min at ~6300 steps/s), seed 0, defaults in `train_ppo.py`. Evaluation on
30 seeded episodes (deterministic PPO actions):

| policy | starved | target error | eaten | move | abs turn | EAT rate | EAT eff. | out of reach |
|---|---|---|---|---|---|---|---|---|
| random | 1.00 | 41.2 | 0.4 | 0.51 | 0.50 | 0.50 | 0.003 | 1.00 |
| scripted (sees env state) | 0.00 | 3.7 | 17.9 | 0.46 | 0.15 | 0.35 | 0.20 | 0.96 |
| PPO | 0.00 | 3.7 | 18.4 | 0.34 | 0.39 | 0.46 | 0.16 | 0.97 |

- Learns fast: no starvation in training after ~57k steps; training error 43 -> ~6 by ~500k, then flat.
  Training error (sampled actions) stays above evaluation (mean actions) because std stays ~0.8.
- Matches the scripted forager on homeostasis. 3.7 is probably near the floor: each pellet gives a
  +10 sawtooth (mean abs error ~2.5 even if perfect), plus the transient from glucose_start in [20, 80].
- **Food ceiling:** training episodes eat ~19.5 of 20 pellets, so food availability limits both policies.
- **EAT not precise:** holds EAT ~46% of the time, 97% of it out of reach; expected while EAT is free.
- Swims slower but turns more than the scripted forager (abs turn 0.39 vs 0.15); worth watching
  for the orbiting pitfall.
- Healthy PPO stats: explained variance ~0.95-0.97, clip fraction 0.05-0.13, approx KL ~0.006.
- Single seed and 30 episodes: not yet a robust comparison.
- **Behaviour** (`viz/animate_ppo.py`, eval seed 10000, start glucose 26): hunger-gated foraging. When
  glucose falls to ~45 it **pivots in place** (|turn| = 1, move = 0), then **dashes straight** (move ~1,
  turn ~0) with EAT held, eats, then **rests** (move -> 0) with a slow drift in turn while glucose
  decays. So the extra |turn| is pivots plus idle drift, not orbiting: it found the pivot-then-move
  strategy that `zfo.policies.forage_action` needed hand-coded. EAT is gated by hunger (held during approaches, off
  while resting), not by reach. Occasional double eats overshoot to ~65. Ate all 20 pellets; the arena
  was empty by ~111 s.

## Observation-flag ablation (2026-11-02)

Question: can PPO learn without being told the cooldown has passed (`can_eat`) or that a pellet is in
reach (`in_reach`)? `ZebrafishEnv(observe_can_eat=False, observe_in_reach=False)` drop those columns
(the obs shrinks; nothing is zeroed). `train_ppo.py --hide can_eat in_reach` sets them and writes
`runs/NAME/env_kwargs.json`, which `load_env_kwargs` reads back so `viz/animate_ppo.py` and
`training/probe.py` rebuild the same layout. Seed 0, 1M steps, otherwise the `ppo_logged` config
(the "full" baseline).

| run | eval starved (det.) | eval error (det.) | eval error (stoch.) | eaten (stoch.) | P(EAT) d=1.9 / d=2.1 |
|---|---|---|---|---|---|
| full (`ppo_logged`) | 0.00 | 3.7 | 7.0 | 20.0 | 0.90 / 0.77 |
| no can_eat | 0.00 | 6.0 | 5.8 | 19.6 | 0.72 / 0.50 |
| no in_reach | **1.00** | 37.6 | 7.3 | 20.0 | 0.94 / 0.94 |
| neither | 0.00 | 6.8 | 6.1 | 19.6 | 0.51 / 0.51 |

(30 eval episodes; "stoch." = sampled actions, as in training. P(EAT): pellet straight ahead at
distance d, glucose 45; eat_radius = 2.)

- **Learning is unaffected.** Training curves (error, survival) overlap for all four
  (`figures/compare_obs_flags.png`). First rollout without starvation, i.e. PPO updates needed: full 5,
  no can_eat 6, neither 6, no in_reach 7 (49k-65k steps). One or two updates apart on one seed, so
  not a real difference yet. Training error over the last 10 rollouts 5.5-6.5 in every run.
- **can_eat is redundant in this env:** pellets spawn >= 10 apart and top speed is 10/s, so the next
  pellet is >= 1 s away, longer than the 0.5 s cooldown. Revisit if the cooldown becomes longer than
  the travel time between pellets (or food is clustered).
- **in_reach is used when given, not learned when hidden.** With the flag, P(EAT) steps up at the reach
  boundary; without it, P(EAT) is flat in distance and the EAT attempt rate drifts up during training
  (~0.4 with the flag vs ~0.7 without, by 1M steps). The agent never extracts the reach boundary
  (proximity > 1 - 2/141 ~ 0.986, a thin sliver) from proximity and bearing, because a failed EAT is free:
  holding EAT on every approach costs nothing. Testing whether reach *can* be learned needs an EAT cost.
- **The deterministic starvation of `hide_in_reach` is an evaluation artifact, not a learning failure.**
  Its stochastic policy eats all 20 pellets. The mean action with food ahead is move +0.81, turn -0.85
  (turning radius ~3 units), i.e. it orbits (see Known pitfalls); turn noise (std ~0.65) breaks the orbit
  in training. Every run has some turn bias with food ahead (full -0.38, neither +0.57); this one is just
  large enough to trap the mean policy. Single seed: do not attribute it to hiding in_reach.

## EAT cost: failed attempts restart the cooldown (2026-11-02)

Run `eat_cost` (`--eat-attempt-resets-cooldown`, full observation, seed 0, 1M steps) vs `ppo_logged` (same
config without the cost). Figures: `viz/compare_training.py --names ppo_logged eat_cost --out eat_cost`.

| run | first rollout w/o starvation | train error (last 10 rollouts) | eval error mean / sampled | eval glucose mean (mean action) | attempt rate (train, last 10) | out of reach (train) |
|---|---|---|---|---|---|---|
| no cost (`ppo_logged`) | 5 (~49k steps) | 6.5 | 3.7 / 7.0 | 50.7 | 0.47 | 0.97 |
| EAT cost (`eat_cost`) | 8 (~74k steps) | 7.0 | 10.6 / 6.6 | 58.7 | 0.42 | 0.91 |

- Learning is slower early (~3 updates later to stop starving; survival flat at ~51 s for rollouts 1-4),
  final homeostasis about the same (sampled eval 6.6 vs 7.0). One seed.
- The mean-action policy overeats (glucose ~59, eats ~20); sampled actions do not. Another case of
  deterministic evaluation diverging from the trained (stochastic) policy.
- The EAT rule barely changed: P(hold EAT) ~0.9 in reach, ~0.78 beyond, not glucose-gated, in both runs
  (probe, pellet straight ahead). It still holds EAT on approaches rather than tapping. What changed is the
  approach speed: with the cost, move falls with glucose (0.91 at 35 -> 0.61 at 65, pellet 20 ahead);
  without, it rises (0.83 -> 0.96). Likely why: a held EAT strikes every 0.5 s, and a pellet straight ahead
  is in reach for only ~0.2 s at full speed, so a slower approach raises the hit rate.
- **Strike metrics** (added 2026-11-02, `training/metrics.py`: `eat_strike_rate` per s alive,
  `eat_strike_miss`, raw `eat_strikes`). A strike = a press with the cooldown passed, counted as if each
  strike restarted the cooldown (own clock + the env's `ready`), so it is dt-independent with or without the
  cost, and equals `attempts & ready` when the cost is on (tested). Both runs were retrained (same seed,
  CPU) to log them; every existing metric reproduced exactly.
- **The cost raises strikes:** train (last 10 rollouts) 1.79/s vs 1.65/s, miss 0.908 vs 0.900; eval with
  the mean action 1.44 vs 1.06/s (no-cost values recounted 2026-11-03 with eats as strikes; were 1.54, 0.893, 0.93). Scripted forager: 1.32 vs 0.76/s (failing keeps it hungry, so it holds
  EAT more: attempt rate 0.62 vs 0.35). Reasons: a miss only costs if a pellet comes into reach within the
  next cooldown, so strikes far from food are free in practice (weak gradient; the slower approach targets
  the one part that does cost); and one press per 0.5 s window is enough to strike, so the cost agent's flat
  P(EAT) (~0.42-0.54 in every situation) strikes in more windows than the no-cost agent's concentrated one
  (0.64 food ahead, 0.31 no food). Training strike rates sit near the 2/s ceiling (sampled presses at
  p ~ 0.4 fill 92% of windows); the mean-action ordering is the same.
- Next options: `--eat-attempt-resets-cooldown --hide in_reach`; the stronger rule (presses during the
  cooldown also restart it), which removes the hold-and-slow solution (**built and run 2026-11-03**, next section); a reward penalty per missed strike
  (charges misses everywhere, not only near food; size must stay well below one pellet's reward); or less
  EAT exploration noise.

## Stricter EAT cost: every press restarts the cooldown (2026-11-03)

`ZebrafishEnv(eat_press_resets_cooldown=True)` / `train_ppo.py --eat-press-resets-cooldown` (default off).
Every EAT press restarts the cooldown, including presses made during it (`can_eat` is read before the
restart, so a ready press can still eat). Holding EAT therefore strikes once, at the start of the hold,
and eating needs a release of >= eat_cooldown followed by a tap. Implies the attempt rule. Run
`eat_press_cost` (full observation, seed 0, 1M steps). Figures: `viz/compare_training.py --names
ppo_logged eat_cost eat_press_cost --labels "no cost" "attempt cost" "press cost" --out eat_press_cost`.

| run | starvation ends at | eval error (mean action) | eval glucose | eval attempt rate | eval strike rate (/s) | eval strike miss | train attempt rate (last 10) |
|---|---|---|---|---|---|---|---|
| no cost (`ppo_logged`) | ~49k steps | 3.7 | 50.7 | 0.46 | 1.06 | 0.86 | 0.47 |
| attempt cost (`eat_cost`) | ~74k | 10.6 | 58.7 | 0.25 | 1.44 | 0.88 | 0.42 |
| press cost (`eat_press_cost`) | ~131k | 6.9 | 55.3 | 0.26 | 1.86 | 0.91 | 0.29 |

- **Baselines:** the scripted forager holds EAT whenever hungry, so under this rule it strikes once per
  hungry spell (usually far from food) and never eats: starves in 30/30 eval episodes (0 pellets). Random
  also starves (0.17 pellets). **Decision (2026-11-03): the scripted forager is dropped from the training
  evaluation** (`train_ppo.py` now prints random / PPO only). Comparisons are between trained agents from
  here on; `forage_action` stays only as the `viz/animate_env.py` demo of the movement repertoire. Its
  numbers in earlier sections are historical. No tapping forager will be built.
- **Learning is ~2x slower to stop starving** (~131k vs ~74k steps, ~16 vs ~9 rollouts); pellets eaten stay
  near 0 for the first ~100k steps, then catch up. Final training homeostasis matches the other runs (no
  starvation, ~19.7 pellets). Expected: the initial policy presses on ~50% of steps, and a strike needs
  4 press-free steps first (0.5^4 ~ 6% at dt = 0.1), so its own exploration noise keeps restarting the cooldown.
- **It learned a can_eat-locked tap.** Probe (glucose 45, pellet straight ahead): P(EAT) with
  can_eat = 1 / 0 is 0.84 / 0.20 in reach and 0.66 / 0.11 at d = 20 (the other runs do not gate on can_eat:
  `ppo_logged` 0.90 / 0.94, `eat_cost` 0.94 / 0.79). So the mean-action policy presses as the flag turns on,
  releases while it is off, and strikes once per cooldown: 1.86 strikes/s against the 2/s ceiling. The
  observation flag supplies the timing the memoryless policy otherwise lacks. Hiding `can_eat` under this rule
  would need the agent to time 0.5 s without memory, which a feedforward policy cannot (it would need
  recurrence or a frame stack): a sharp test of whether `can_eat` is needed.
- **Precision did not improve:** strike miss is 0.91 and with no food sensed P(EAT | ready) is 0.93, so it
  taps whenever ready, not when in reach. Same reason as for the attempt cost: a miss only costs if a pellet
  comes into reach within the next 0.5 s. Eval glucose overshoots (55 vs target 50), as with the attempt cost.
- **Metrics:** strikes still equal `attempts & ready` (a ready step had no press for a cooldown; tested in
  `test_metrics.py`). `eat_opportunities` / `eat_efficiency` assume one chance per cooldown of holding, but
  a hold now has one chance in total, so under this rule they are loose upper bounds; use the strike metrics.
- **dt:** the rule is physical (a press restarts a clock in seconds), but per-step exploration noise makes
  random press-free 0.5 s windows rarer at smaller dt, so early learning may be slower at smaller dt.
- Next options: `--eat-press-resets-cooldown --hide can_eat` (timing without the
  flag); a per-miss reward penalty to target precision.

## EAT costs with can_eat and in_reach both hidden (2026-11-03)

Same three EAT rules, `--hide can_eat in_reach`, seed 0, 1M steps. `nocost_hide_both` is `hide_both`
retrained to log strike metrics (every earlier metric reproduced exactly). Figures:
`viz/compare_training.py --names nocost_hide_both eat_cost_hide_both eat_press_cost_hide_both --labels
"no cost" "attempt cost" "press cost" --out eat_cost_hide_both`. Eval below uses **sampled** actions
(30 episodes, `model.predict(deterministic=False)`, `set_random_seed(0)`); the mean action is misleading here
(see the press-cost bullet).

| run | flags | starvation ends at | error | eaten | attempt rate | strikes/s | strike miss |
|---|---|---|---|---|---|---|---|
| no cost (`ppo_logged`) | both | ~49k steps | 7.0 | 20.0 | 0.49 | 1.67 | 0.90 |
| attempt cost (`eat_cost`) | both | ~74k | 6.6 | 19.5 | 0.44 | 1.79 | 0.91 |
| press cost (`eat_press_cost`) | both | ~131k | 6.5 | 19.6 | 0.29 | 1.21 | 0.87 |
| no cost (`nocost_hide_both`) | neither | ~57k | 6.1 | 19.6 | 0.73 | 1.91 | 0.91 |
| attempt cost (`eat_cost_hide_both`) | neither | ~74k | 7.4 | 19.7 | 0.33 | 1.23 | 0.86 |
| press cost (`eat_press_cost_hide_both`) | neither | **~172k** | 6.2 | 18.7 | 0.56 | **0.34** | **0.54** |

- **Homeostasis is the same in every run** (sampled error 6.1-7.4, no starvation). The costs change how
  the agent eats, not how well it regulates glucose. One seed each.
- **Reach is still not learned** under either cost: with both flags hidden, P(EAT) is identical at d = 1.5,
  1.9, 2.1 and 3 (pellet ahead), in all three runs. The open question from the ablation (can the reach
  boundary be extracted from proximity and bearing?) is answered "no" for these costs at 1M steps.
- **Attempt cost without flags: hunger-gated instead.** P(EAT), pellet ahead, glucose 35 / 45 / 55:
  0.89 / 0.65 / 0.32 (no-food-sensed 0.10 / 0.02 / 0.00); the no-cost run is milder (0.63 / 0.51 / 0.38),
  and with flags `eat_cost` is not glucose-gated at all (~0.94 at every glucose). Attempt rate 0.33 vs 0.73
  without cost. Mean-action eval works for this run (error 4.2, best mean-action error of the cost runs).
  **How its mean action eats (checked 2026-11-03, 30 eval episodes):** not by holding EAT. eat_cmd is above
  threshold only with the pellet within ~10 deg of dead ahead or beyond ~130 deg (bearing when pressing:
  quartiles 2 / 149 deg; when not: median 14 deg), so as the bearing drifts during steering EAT comes in short
  bursts (median 0.3 s, 16% single-step taps) separated by gaps of median 0.7 s (96% >= 0.5 s). Each burst
  therefore starts with the cooldown passed and strikes once (2.8 strikes per s of pressing, above the
  2/s of a continuous hold). Strikes happen at the pellet (median distance 0.2) but often with it beside or
  behind (median bearing 91 deg, 41% within 15 deg), hence miss 0.79. The timing comes from movement, not
  from a clock: holding EAT would also work under this cost (the scripted forager did), but this agent
  does not hold.
  **With the flags visible (`eat_cost`, same analysis):** much more tapping. 84% of bursts are single-step taps
  (16% without flags), gaps median 0.4 s, 57% of presses made with the cooldown passed (28%). But the taps are
  clocked by `can_eat`, not aimed by `in_reach`: it taps as the cooldown passes, wherever it is, so only 11% of
  strikes have a pellet in reach (18% without flags) and it strikes more (5167 vs 3093 over 30 episodes, for
  593 vs 543 eaten). `in_reach` is used (P(press | pellet in reach) 0.97 vs 0.22 without flags), but strikes
  far from food are almost free under this cost, so nothing stops the clocked taps. Video:
  `figures/ppo_eat_cost_seed10000.mp4` (mean action): dense regular taps while hungry, sparse while sated,
  and a steady tap rhythm after the arena is empty (~96 s on).
- **Press cost without flags: a stochastic tapper, broken under the mean action.** Mean-action eval:
  0 pellets in all 30 episodes, glucose 12.7, error 37.8 (survives 120 s only because decay is slow).
  Two stages (traced 2026-11-03, seed 10001, then checked on all 30): (1) on the approach the mean eat_cmd
  is above threshold (P(EAT) 0.65-0.97 with a pellet ahead or beside), so it holds EAT the whole way and
  the press rule keeps the cooldown from passing; it arrives unable to eat. (2) It overshoots onto the
  pellet (distance ~0, proximity 1.0, a state training rarely reaches because pellets are eaten before
  that) where the mean action is move 0, turn 0, EAT off: the observation stops changing (only glucose
  drifts), so the deterministic policy is at a fixed point and sits on an in-reach pellet that one tap would
  eat. 30/30 episodes end motionless on a pellet in reach (final distance median 0.00, max 0.19). The first
  note here ("holds EAT forever") was half right: eval attempt rate is 0.03 because it freezes within
  ~5 s (median). Sampled actions supply the release gaps (and break the freeze): without can_eat (and no
  memory) it cannot time a release, so noise does it. **Evaluate press-cost runs without can_eat with sampled actions only.**
- **Its low miss rate comes from bearing, through an inverted press rate.** P(EAT) by bearing (d = 10,
  glucose 45): 0 deg 0.65, 30 deg 0.85, 60-90 deg 0.93, 135 deg 0.87, 180 deg 0.45; the no-cost and attempt-cost runs
  are the reverse (highest ahead). Under the press rule a strike needs 4 press-free steps then a press, so
  the per-step strike hazard is h(p) = p (1 - p)^4 (max at p = 0.2): h = 2e-5 at p = 0.93 vs 8e-3 at p = 0.65.
  Pressing *more* while the pellet is off-axis keeps the cooldown pinned and suppresses strikes there,
  so strikes land mostly with the pellet ahead (miss 0.54). Distance does not enter (d = 1.5 and 10 give the
  same P), and it approaches slower than the no-cost run (move 0.65 vs 0.81 at d = 5). This is per-step
  noise doing timing work, so it is tied to dt = 0.1 (the number of press-free steps per cooldown).
- **Videos (2026-11-03):** `viz/animate_ppo.py --name eat_press_cost_hide_both --sampled` (new flag; actions
  sampled, sampler seeded with the episode seed) -> `figures/ppo_eat_press_cost_hide_both_seed10000_sampled.mp4`:
  20 eaten, error 6.8, EAT pressed 51% of the time as rapid irregular flicker, 44 strikes (miss 0.55). The same
  episode with the mean action (`..._seed10000.mp4`): 0 eaten, glucose 7.3, nearly motionless; also
  `..._seed10001.mp4` (mean action): same, freezes on top of its first pellet at ~4 s.
  Same pair for `nocost_hide_both` (mean / sampled: 20 / 20 eaten, error 6.5 / 8.6, EAT held 95% / 67%) and
  `eat_cost_hide_both` (20 / 20 eaten, error 3.8 / 6.9, EAT held 29% / 29%); only the press-cost run breaks
  under the mean action.
- **Not converged:** in training, strike miss is still falling at 1M steps (~0.75 at 0.7M -> ~0.57), and the
  attempt rate rises from ~0.3 to ~0.5 after ~0.6M while strikes fall (the strategy above taking over).
- **Strike metric fix (2026-11-03), affects the no-cost rows only.** Under no cost a failed strike does not
  restart the env's cooldown, so a held (or re-pressed) EAT can eat within eat_cooldown of a counted strike;
  66-73% of no-cost eats landed on uncounted steps (30 sampled eval episodes), so eats were not a subset of
  strikes and the old miss was slightly optimistic. `episode_metrics` now counts every eating step as a strike
  and restarts the strike clock there (eats restart the env cooldown under every rule). Decision: the strike
  metrics are **cost-rule accounting** (what pressing would cost if each strike were charged a cooldown); for
  a no-cost run they are a counterfactual, comparable across rules, and its native precision measure is
  `eat_out_of_reach` (fraction of EAT-held time). Cost-run values are unchanged (every eat was already a
  strike; verified). `ppo_logged` and `nocost_hide_both` retrained (same seed): every non-strike metric
  reproduced exactly. Strike rate can now exceed 1 / eat_cooldown slightly (an eat right after a miss).
  Figures `compare_eat_cost*`, `compare_eat_press_cost*`, `compare_eat_cost_hide_both*` regenerated;
  `compare_obs_flags*` not (its `hide_*` runs predate strike metrics).
- Next options: train `eat_press_cost_hide_both` longer (e.g. 3M) to see where miss settles; give the
  agent memory (frame stack or recurrent PPO) to test whether it then learns release-and-tap timing without
  can_eat; several seeds for the hunger-gating and bearing-inversion findings.

## Default run configuration (2026-11-03)

**Decision:** future runs default to `can_eat` and `in_reach` hidden and the attempt cost
(`train_ppo.py`: `HIDE_FLAGS = ("can_eat", "in_reach")`, `EAT_COST = "attempt"`). Reason: of the six
configurations above it is the middle ground that trains reliably (no starvation from ~74k steps, sampled
error 7.4) *and* whose mean action also works (error 4.2, 18.1 eaten), unlike the press cost without flags;
it learns a hunger-gated EAT rather than leaning on observation flags, and later changes (food regrowth,
limited sensing, memory) can build on it. Its equivalent run is `eat_cost_hide_both`.
- **Defaults live in `train_ppo.py`, not `ZebrafishEnv`.** Runs saved before this (`ppo`, `ppo_logged`, `eat_cost`,
  `eat_press_cost`, `hide_*`) wrote only non-default kwargs (`{}` for the baseline), so changing the env defaults
  would make `load_env_kwargs` rebuild them with the wrong observation layout. The env keeps all flags observed
  and no cost (GridWorld-like); `tests/` and the `viz/` demos use those.
- **New runs save every setting explicitly** (`run_env_kwargs`: both `observe_*` and both cost flags), so they
  replay the same whatever the defaults become.
- **CLI changed:** `--eat-cost none|attempt|press` replaces `--eat-attempt-resets-cooldown` /
  `--eat-press-resets-cooldown` (earlier sections quote the old flags: attempt = `--eat-cost attempt`,
  press = `--eat-cost press`). `--hide` alone observes both flags. To reproduce the old baseline
  (`ppo_logged`): `--hide --eat-cost none`.
- Careful: `--name` still defaults to `ppo`, so a run without `--name` overwrites `runs/ppo` (the first run,
  old configuration).

## Food regrowth (2026-11-03)

**Decision:** a deterministic timer, not a stochastic rate (asked for "a pellet respawns every 10 seconds").
`Arena(food_regrowth_interval=S, max_food=M)`: one pellet grows at t = S, 2S, ... since the episode began,
placed like the reset food (uniform, `food_wall_margin` from the walls, `food_min_distance` from the agent's
position after the move, so nothing appears in the mouth). A tick that finds the arena at `max_food`
(default `n_food`) grows nothing and is not saved for later. Called from `ZebrafishEnv.step` as step 3
(eat -> move -> regrow -> glucose -> reward -> end); info `n_grown`.
- **dt:** the clock subtracts the interval instead of restarting at 0, so there are exactly 120 / S ticks per
  120 s at any dt, each on the first step that reaches it (at most one step late when dt does not divide S);
  tested at dt = 0.1, 0.02, 0.3.
- **Replay:** `food_regrowth_interval=None` (the env default) returns before touching `np_random`, and
  `spawn_food` was refactored into `sample_food_positions` with the same draw order; `ppo_logged` and
  `eat_cost_hide_both` re-evaluate to identical `eval.npz` arrays.
- **Training default:** `FOOD_REGROWTH_INTERVAL = 10.0` (`run_env_kwargs`, `--food-regrowth-interval`, 0 = off),
  i.e. 0.1 pellets/s. Scale: staying at target needs ~0.13-0.15 pellets/s (basal ln2/30 * 50 = 1.16 glucose/s
  plus swimming, / 10 per pellet), ~17 pellets per 120 s. So regrowth alone is below the need: food becomes
  limiting only once the initial 20 are used up.
- **First check (no training):** the default-config agent `eat_cost_hide_both` (trained without regrowth),
  mean action, 30 eval episodes: eaten 18.1 -> 18.3, error 4.18 -> 4.00, with regrowth on. **In 120 s episodes
  the ceiling hardly binds**: this agent eats its need (~18) and rarely empties the arena; the ceiling mostly
  cut off the end of episodes (e.g. `eat_cost`'s mean action overeats and emptied the arena by ~96 s). To make
  food supply matter, lengthen episodes (supply 20 + 0.1 * T vs need ~0.14 * T: equal at T ~ 500 s) or
  lower n_food.
- **Batches (2026-11-05):** `food_per_regrowth=N` (default 1) grows N pellets at each tick, so food arrives
  in bursts of N every S s (mean rate N / S, the same as one pellet every S / N s; use it to vary burstiness
  at a fixed rate, not to raise the rate). The tick clock is unchanged. **Decision: a batch that does not fit
  under `max_food` grows partially** (`n_new = min(ticks * N, room)`), not all-or-nothing, so the cap acts as
  a plain ceiling as it does for single pellets, and N = 1 is exactly the old rule. Saved in `env_kwargs.json`
  by `run_env_kwargs` (`--food-per-regrowth`); older runs without the key get 1 and replay unchanged.
- Not yet: retraining with regrowth on (the new default), longer episodes, food decay (wef's step_food_decay),
  a stochastic (Poisson) rate.

## 300 s episodes: first run with all new defaults (2026-11-03)

Defaults now include `EPISODE_DURATION = 300.0` (saved in `env_kwargs.json` by `run_env_kwargs`; the env
default stays 120 s, so older runs replay unchanged). Why 300 s: with the 20 initial pellets used up by
~150-200 s, regrowth (0.1 pellets/s) becomes necessary. Check before training, with `eat_cost_hide_both`
(trained 120 s, no regrowth) in 300 s episodes: without regrowth 30/30 starve (~172-198 s); with it 0/30,
error 3.6 (mean action) / 9.3 (sampled), eaten 45.9 / 47.6 of at most 50 (20 + 30 ticks).

Run `default_300s` (flags hidden, attempt cost, regrowth every 10 s, 300 s, seed 0, 1M steps = 404 training
episodes). Starvation ends at ~73k steps (as for `eat_cost_hide_both`). 30 eval episodes in the 300 s env:

| agent | actions | error | glucose mean | eaten | move |
|---|---|---|---|---|---|
| `eat_cost_hide_both` (trained 120 s, no regrowth) | mean | **3.6** | 48.3 | 45.9 | 0.30 |
| | sampled | 9.3 | 47.3 | 47.6 | 0.40 |
| `default_300s` (trained in this env) | mean | 10.6 | 46.9 | 48.4 | 0.54 |
| | sampled | 11.2 | 46.0 | 48.3 | 0.55 |

- **The agent trained here does worse than the transferred one: it depletes the arena.** Mean action, per
  50 s window (glucose / pellets in arena / move): 0-50 s 53.4 / 17.1 / 0.41, 50-100 s 56.6 / 12.6 / 0.40,
  150-200 s 51.6 / 4.5 / 0.55, 200-250 s 39.9 / 1.7 / 0.72, 250-300 s 24.5 / 0.9 / 0.72. It overeats for the
  first 150 s, the arena is nearly empty by ~200 s, intake is then capped by regrowth (below its need), and
  it swims harder searching, which burns more. The 120 s agent eats near its need throughout (glucose
  47-49, 4.5 pellets left at the end), which happens to ration the supply.
- **Training plateaued:** error by 100k-step block 43, 10.4, 10.8, 9.9, 9.8, 8.7, 8.6, 8.2, 9.5, 10.0.
- **Likely cause: the 30 s planning horizon** (`HORIZON`, gamma = exp(-dt / 30)). Overeating now costs only
  ~100-150 s later, when the arena is empty, so with a 30 s horizon early eating looks nearly free (a small
  overshoot) and the later scarcity is heavily discounted. This is the first setup with consequences on
  a timescale longer than the horizon. Hypothesis, not yet tested; one seed.
- Figure: `viz/plot_training.py --name default_300s` -> `figures/training_default_300s.png`.
- Next options: a longer horizon (e.g. 100-300 s, gamma 0.9990-0.9997; more variance in returns, maybe more
  steps); check that the critic's value drops as food in the arena drops (it cannot see the count directly:
  with n_nearest = 1 it sees only the nearest pellet's distance, a weak proxy for food density); give the
  agent more of the food field (`n_nearest` > 1); several seeds.

## Limited sensing range sweep (2026-11-05)

`train_ppo.py --sensing-range R` (`SENSING_RANGE = None`: the arena diagonal, sees everything; saved in
`env_kwargs.json`, 0 = None). **Choosing R:** along `default_300s` eval episodes the nearest pellet is
within 5 units half the time; an agent with range R would see nothing for this share of the time:
R = 10: 44% (22% in 0-100 s), 20: 29% (7%), 25: 24% (4%), 40: 15% (1%). So R = 20-30 keeps early
foraging learnable and makes search matter once food is scarce. Runs `sense15`, `sense25`, `sense40` (all
other settings default: flags hidden, attempt cost, regrowth 1 / 10 s, 300 s, seed 0, 1M steps).
30 eval episodes (`figures/compare_sensing*.png`):

| run | actions | starved | error | eaten | move | pellets left at 250-300 s | blind at 250-300 s |
|---|---|---|---|---|---|---|---|
| `default_300s` (R = 141) | mean | 0/30 | 10.6 | 48.4 | 0.54 | 0.9 | 22% (empty arena) |
| | sampled | 0/30 | 11.2 | 48.3 | 0.55 | 0.9 | 20% |
| `sense15` | mean | 0/30 | **6.5** | 36.9 | 0.32 | 12.9 | 38% |
| | sampled | **8/30** | | | | 10.9 | 70% |
| `sense25` | mean | 5/30 | 8.6 | 39.7 | 0.36 | 7.9 | 26% |
| | sampled | 8/30 | | | | 6.4 | 45% |
| `sense40` | mean | 0/30 | 7.1 | 40.7 | 0.27 | 9.2 | 5% |
| | sampled | 4/30 | | | | 4.2 | 42% |

- **The mean action looks better than full vision, but the policy as trained does not.** With mean
  actions all three keep glucose near (just below) target all episode and never empty the arena, so the
  error is lower than `default_300s`'s (which overeats early and runs out by ~200 s). With sampled actions
  (as in training) all three starve in 4-8 of 30 episodes, late in the episode, and training episodes keep
  starving to the end (R = 15 most, R = 40 least; `compare_sensing.png`); `default_300s` stops starving at
  ~80k steps. The mean action again misrepresents the policy (cf. the press-cost runs).
- **Leaving food is not rationing.** Glucose stays below target (eating would still raise reward), so these
  agents eat ~0.13 pellets/s because they find food more slowly, not because they stop. Saving the arena is
  a side effect of slow foraging.
- **Blind search is the failure.** Sampled `sense15` is blind 70% of the last 50 s with ~11 pellets still
  in the arena: it loses food it cannot see. A memoryless MLP sees [glucose, 0, 0, 0] at every blind
  step, so its search is one fixed action per glucose level (mean `sense15`: |turn| 0.07, near-straight
  lines; `sense40`: |turn| 0.55, circling).
- `viz/animate_ppo.py` draws the sensing range as a faint disc around the agent (clipped to the walls;
  hidden when the range is the full diagonal). Sampled `sense25`, seed 10000 starves at 191 s with 24 eaten
  (`figures/ppo_sense25_seed10000_sampled_starved.mp4`): it ends circling at the right wall, blind, with 15 pellets
  in the left half. **EAT panel (2026-11-05):** the policy's mean eat_cmd per step (`policy_gaussian` on
  the recorded observations; draws no random numbers, so sampled episodes are unchanged) over the shaded
  region above `EAT_THRESHOLD`; in sampled replays a right axis converts it to P(EAT held)
  (`add_eat_probability_axis`, via `eat_probability`; exact because SB3's std is state-independent). Why:
  sampled actions flip EAT ~5 times/s (median on 0.2 s, off 0.1 s) and the sampled eat_cmd spreads over 0-1,
  so both the raw 0/1 trace and the raw eat_cmd fill the panel at video resolution; a 2 s held-fraction line
  was tried and dropped (a time fraction on a command axis read as a command). What the agent did at each
  step is in the arena (mouth cone, status text). `sense25`'s mean eat_cmd sits at 0.5-0.65, just above the
  threshold; its eat std is 0.367 (physical units; SB3's logged `std` averages all three actions), so P(held)
  ~ 0.58 at 0.57 (measured 55%): with in_reach hidden it leaves EAT to the noise.
- **Starving episodes** (30 eval seeds): sampled `sense15` 10005 10006 10010 10013 10014 10017 10020 10028,
  `sense25` 10000 10002 10004 10005 10008 10010 10021 10028, `sense40` 10010 10015 10022 10029; mean `sense25`
  10005 10007 10012 10024 10028 (mean `sense15` / `sense40`: none). Rendered (median starvation time):
  `ppo_sense15_seed10014_sampled_starved.mp4`, `ppo_sense25_seed10021_sampled_starved.mp4`,
  `ppo_sense40_seed10022_sampled_starved.mp4`, `ppo_sense25_seed10005_starved.mp4` (mean). `animate_ppo.py` now
  appends `_starved` to the file name when the episode ends in starvation (`save_animation(starved=)`). **All four die the same way: with 13-16 pellets in the arena, blind
  84-100% of the last 60 s, a third to half of it within 3 units of a wall**; the nearest pellet at death is
  47-51 away for R = 25 / 40 (sense15's has just come into range at 8, too late). Starvation is a search
  failure, not food scarcity.
- **Training curves** (`figures/compare_sense15_vs_full.png`, `compare_training.py --zoom 0`): `sense15`'s
  training starvation falls in every 200k block (0.96, 0.64, 0.59, 0.48, 0.29; eval sampled 8/30) and pellets
  eaten still rise at 1M: not converged. `sense25` worsens late (0.21 -> 0.43), `sense40` reaches 0.06, full
  vision 0 from 200k. Training (sampled) target error is higher for `sense15` than full vision (~15-30 vs ~10,
  closing by 1M), the reverse of the mean-action evaluation. `compare_OUT.png` now holds the target error
  (4th panel); the EAT panels moved to `compare_OUT_eat.png` (was `_homeostasis`).
- Next options: more seeds per R (one seed each so far); memory (frame stacking or a recurrent policy) so
  search can use history; a "nothing sensed" flag.

## Next step: 3d.2 make the task harder

1. **Remove the food ceiling** (first): respawn eaten pellets (wef has regrowth) and/or lengthen
   episodes, so `total_eaten` and the target error can separate policies again. Re-run
   `training/train_ppo.py` and compare with the first run.
2. Harder sensing: limited `sensing_range`, `n_nearest` > 1.
3. Several seeds per configuration before trusting small differences. **Deferred (2026-11-02):** while
   exploring qualitatively, one seed per configuration is enough; do the following for quantitative claims.
   - The training seed (`SEED` in `train_ppo.py`: initial weights, training arenas via `make_vec_env`,
     action sampling) is varied; evaluation seeds (`EVAL_SEED`) stay fixed, so every agent sees the same
     30 arenas. Needs a `--seed` flag in `train_ppo.py`.
   - Unit of analysis = the seed (one agent), not the episode: pooling episodes across seeds is
     pseudo-replication. Reduce each seed to one number per metric chosen in advance (e.g. area under the
     starvation curve over the first 100k steps, stochastic eval error, P(EAT) step at the reach boundary),
     then compare conditions on those numbers (mean + interval over seeds, individual seeds shown).
     Curves: per-seed rollout means as thin lines, mean over seeds bold, band = SE over seeds.
   - How many: 3 suffices for large, per-agent qualitative effects; for small differences (e.g. 1-2 PPO
     updates) use >= 5 (a 3-vs-3 permutation test cannot reach two-sided p < 0.1) and a continuous metric
     rather than "updates to no starvation" (an integer).
4. Optional: a small cost per EAT attempt, if precise eating (tapping) should emerge.

Sector sensors (option B, wef style) remain an alternative `obs_mode`: S angular sectors, each
reporting `1 - d / range` of the nearest pellet in range (`EFishAgent._update_sensors` in
`wef/onpolicy/custom/fish/MAEFish.py`).

## Design decisions (and why)

- **Food-rich wedge as a second regrowth clock (2026-12-04).** The user's choices: a wedge in the top-right
  of the circle arena, no food cap, fast regrowth in the wedge and slow uniform regrowth elsewhere, current
  observation unchanged. Built as a second deterministic clock beside the existing one (same tick rule, so
  dt-independent) rather than a probabilistic placement split, so each region's rate is set directly in
  pellets per second. The background excludes the wedge so the two rates are per region (density ratio =
  rate ratio x area ratio). Circle only: a sector of a rectangle is not uniform to sample and not needed.
  No cap is `max_food: .inf` rather than a new meaning for `None` (which means "n_food" in older runs).

- **Eating is an explicit action** (`eat_cmd > 0.5`), as in GridWorld's EAT, rather than automatic on
  contact as in wef. More ethologically realistic: the agent chooses when to eat instead of steering
  away from food to avoid overeating.
- **One pellet per EAT**, the nearest in reach (GridWorld: one `intake_amount` per EAT).
  `update_glucose` still accepts `n_eaten > 1` so metabolism stays independent of the eating rule.
- **Mouth cone:** a pellet must be within `eat_radius` and within `mouth_angle / 2` of the heading
  (full-width convention, as in wef's `eating_angle`). Defaults: `eat_radius = 2`, `mouth_angle = 90°`.
- **Eating cooldown in seconds** (`EAT_COOLDOWN = 0.5 s`, placeholder handling time) so the maximum
  eating rate does not depend on `dt`. **Failed EAT attempts do not restart the cooldown** (only
  successful eats count); deliberate, simpler for early learning.
- **Eat and move in the same step**, with eat first (at the pose the agent observed), then move.
  More realistic than GridWorld's either/or at `dt = 0.1 s` (a capture strike includes forward motion).
- **Glucose dynamics:** exact exponential basal decay `g * exp(-k dt)` (k from a half-life), plus
  movement cost `(c_m * move^p + c_turn * |turn|^p) * dt`, plus intake, clamped to `[0, glucose_max]`,
  snapped to 0 below the starvation threshold. Turning costs glucose (otherwise RL agents spin for free).
  Decay and movement cost are applied sequentially (operator splitting), not via the exact joint
  solution `g e^{-k dt} - (c/k)(1 - e^{-k dt})`; kept for simplicity since the error is ~k*dt/2
  (~0.1% per step at the current half-life and dt = 0.1 s). Revisit if dt grows or the half-life shrinks.
- **Reward** = reduction in drive (Gutkin / GridWorld); no separate starvation penalty.
  `terminated` = starved, `truncated` = time limit (episode length in seconds).
- **Homeostatic-range reward** (2026-11-10, `reward_mode="range"`, an alternative to the set point; the
  default stays `"drive"`, so earlier runs replay unchanged): reward `in_range_reward_rate` (1) **per
  second** while glucose (after the step) is inside `glucose_range` (default (40, 60), bounds included),
  0 outside, and `-starvation_penalty` (default 100) once on the starving step. Reasons:
  - **A rate, not +1 per step:** +1 per step would make the return scale with 1/dt (10x more reward at
    dt = 0.01); `rate * dt` keeps the reward summed over a time interval dt-independent. At dt = 0.1
    that is +0.1 per in-range step.
  - **Penalty size:** with the 30 s horizon, staying in range forever is worth ~30 (rate x tau), and
    starving already forfeits that; 100 makes starving clearly worse than any stretch outside the range.
    Placeholder, set per run with `--starvation-penalty`.
  - `reward_scale` defaults to 1 in this mode (the reward is already of order 1); `glucose_target` is
    then only used by the metrics (`glucose_target_error`).
  - `run_env_kwargs` now records `reward_mode` (and the range and penalty when it is `"range"`).
  - Open: the reward is flat inside the range and outside it, so it carries no gradient toward the range
    from outside except through the starvation penalty.
- **`in_range_time` metric** (2026-11-10, `episode_metrics(..., glucose_range=GLUCOSE_RANGE)`): seconds
  with glucose (after each step) inside the range; time after starvation counts as outside. Equals the range
  reward's undiscounted return at rate 1, before the starvation penalty. Computed for every run (drive runs
  with the default range). `viz/plot_training.py` plots it for runs that saved it. `sense15_range` was
  retrained with it (same seed and settings): weights, eval and training episodes identical to the first run.
  Eval: PPO 89 s, random 7 s (of 300); training curve rises from ~5 s to ~120-150 s by 1.5M steps.
  - **Seconds, not a fraction** (user's choice): first built as `in_range_fraction` (seconds / episode
    duration); switched to seconds since every current run uses 300 s episodes. Return to the fraction
    (or divide when plotting) to compare runs with different episode lengths. `sense15_range`'s saved
    files were converted in place (fraction x 300 s, the same value).
- **Intake per pellet as a run setting** (2026-11-12, `train_ppo.py --intake-amount G`): set through
  `ZebrafishEnv(intake_amount=)` and always recorded in `env_kwargs.json`, rather than by editing
  `INTAKE_AMOUNT`, which would silently change the replay of every earlier run (their `env_kwargs.json`
  do not record it, so they rebuild with the module default, 10). Halving it halves glucose per pellet,
  so holding the range needs about twice the pellet rate (regrowth stays 1 per 10 s).
  First run `sense15_range_intake5` failed: the deterministic policy barely moves (move_cmd 0.01,
  |turn| 0.09) and starves in every eval episode, but ~3x later than random (157 s vs 50 s). Likely
  cause: with half the intake the in-range reward is rarely reached (in-range time 6-18 s per episode
  throughout training), so the return is dominated by the starvation penalty, and conserving glucose
  to push that penalty further into the discounted future pays more than foraging. Training episodes
  did learn some foraging first (0.6-0.7M steps: 15 eaten, 14% survive) and then lost it.
  **The range is out of reach once the first 20 pellets are gone:** regrowth supplies 0.1 pellets/s x 5
  = 0.5 glucose/s, and basal decay (ln 2 / 30 s ~ 0.023/s) balances that at ~22 glucose before any
  movement cost, below the 40-60 range (at intake 10 the balance is ~43, just inside it). To test smaller
  intake fairly, raise the pellet rate with it (e.g. `--food-regrowth-interval 5`) so that glucose x pellets/s stays the same.
  Run `sense15_range_intake5_regrow5` (2026-11-12, regrowth every 5 s, i.e. the same 1 glucose/s
  supply as `sense15_range`): det. eval starved 0.87 (vs 0.27 for `sense15_range`), 18 eaten (26),
  224 s alive (281), in range 37 s (89), glucose mean 19 (30); random 1.00 / 0.4 / 50 s / 6 s. It
  forages (move_cmd 0.21, EAT attempt rate 0.85) but barely turns (|turn| 0.06 vs 0.36). Training episodes
  (`figures/training_sense15_range_intake5_regrow5.png`) rise until ~0.2M steps, then improve slowly and
  noisily (only ~6 episodes end per rollout): survival 150-250 s, in-range time climbing to ~30-40 s by
  1.3-1.5M; a dip around 1.1-1.2M recovers, so no clear collapse (unlike the intake-5 run). Not plateaued:
  more steps may help. So matching the supply rate is not enough:
  smaller, more frequent pellets make the task harder (twice the pellets to find, each worth less).
  Run `sense15_range_intake5_regrow5_start0_100` (2026-11-12, starting glucose (0, 100), `--glucose-start`;
  ~1% of episodes start below the starvation threshold and starve on the first step). Both models
  evaluated on both start ranges (same 30 seeds; deterministic):

  | model trained on | eval start | starved | eaten | time (s) | in range (s) | glucose mean |
  |---|---|---|---|---|---|---|
  | (20, 80) | (20, 80) | 0.87 | 18.2 | 224 | 37 | 19 |
  | (20, 80) | (0, 100) | 0.93 | 15.3 | 199 | 32 | 17 |
  | (0, 100) | (20, 80) | 0.97 | 12.5 | 208 | 30 | 17 |
  | (0, 100) | (0, 100) | 0.97 | 10.8 | 193 | 26 | 16 |

  The wider start range did not help, even on its own episodes: it forages less (move_cmd 0.12 vs 0.21,
  EAT attempt rate 0.44 vs 0.85), and its training episodes trail the (20, 80) run at every stage
  (1.2-1.5M: 88% starved, 12 eaten vs 82%, 19). One seed each, so the gap may partly be seed noise.
  In its one surviving eval episode (seed 10022) no food grows after ~200 s: the agent stops eating, the
  arena refills to `max_food` (= `n_food`, 20) and regrowth only fills up to that cap.
  Run `sense141_range_intake5_regrow5_start0_100` (2026-11-12): same settings with full sensing
  (`--sensing-range 141`, ~ the 100 x 100 arena's diagonal). Det. eval: starved 0.03 (1/30: seed 10029,
  at 2.4 s, so it started near 0 and could not have been saved), 71 eaten, 290 s, in range 99 s, glucose
  mean 37, move_cmd 0.55 (sensing 15: 0.97, 11, 193 s, 26 s, 16, 0.12). It solves survival by 0.3M
  steps (training: 4% starved) and keeps raising in-range time (37 -> 76 s per episode from 0.3M to
  1.5M). 71 eaten is near the most on offer (20 at the start + 60 regrown over 300 s = 80), so with
  full sensing intake 5 is limited by the food supply, not by the reward; with sensing 15 it is search.
  Runs `sense141_range_intake10_regrow10_start0_100` and `sense15_range_intake10_regrow10_start0_100`
  (2026-11-19; the default intake 10 and regrowth every 10 s, start (0, 100), range reward, 1.5M steps,
  ~4 min each). Det. eval (30 seeds):

  | sensing | starved | eaten | time (s) | in range (s) | glucose mean | move_cmd |
  |---|---|---|---|---|---|---|
  | 141 | 1.00 | 0.0 | 156 | 9 | 12 | 0.00 |
  | 15 | 0.73 | 13.7 | 218 | 64 | 20 | 0.16 |

  Full sensing **failed**, unlike its intake-5 counterpart: training episodes ate ~0.4 pellets in the
  first ~50k steps, then none for the rest of the run (100% starved throughout); survival rose 40 -> 170 s
  only by moving less (movement cost). The policy holds EAT (attempt rate ~1) and sits still, starving
  slowly; actions sampled from its Gaussian do no better (seed 10011: 0 eaten, move_cmd 0.01). So it fell
  into the sit-still local optimum seen in `sense15_range_intake5` early and never got out. Retrained with
  another seed (`train_ppo.py --seed 1`, new flag: training envs + network; eval seeds fixed), run
  `sense141_range_intake10_regrow10_start0_100_seed1`: the same failure (starved 30/30, 0 eaten, 155 s,
  move_cmd 0.00, but EAT attempt rate 0.00 instead of ~1); training ate a pellet now and then until ~0.6M
  steps, then never. (Two seeds failing alike suggested the settings; a third seed, below, succeeds.) Open question: why full
  sensing fails here while sensing 15 (same settings) learns and full sensing with intake 5 / regrowth 5 s
  succeeds. The runs split in the first ~100k steps (training episodes, mean eaten / fraction that ate
  at least one, over 0-50k, 50-100k, 100-200k steps): intake 5 0.45/0.32, 1.20/0.61, 18.4/0.89;
  intake 10 seed 0 0.19/0.16, 0.02/0.02, 0.00/0.00; seed 1 0.25/0.21, 0.16/0.14, 0.03/0.03. The intake-5
  run ate about twice as often from the start and built on it; the intake-10 runs' rare early meals
  died out. Second intake-5 seed, run `sense141_range_intake5_regrow5_start0_100_seed1`: succeeds again
  (det. eval starved 0.03, the same seed-10029 episode that starts near 0; 70 eaten, 290 s, in range
  151 s vs 99 s for seed 0, glucose mean 41, move_cmd 0.46). Early training matches seed 0 (0.47/0.32,
  0.64/0.49, 10.3/0.78), starved < 10% by 0.2-0.3M steps.
  Third intake-10 seed, run `sense141_range_intake10_regrow10_start0_100_seed2`: **succeeds** (det. eval
  starved 0.03, seed 10029 again; 38 eaten, 290 s, in range 281 s, glucose mean 49 +- 4.7, move_cmd 0.22),
  holding glucose in range far better than either intake-5 seed (99, 151 s). Its first 50k steps look like
  the failed seeds (0.19/0.15), but 50-100k it ate more (0.59/0.34 vs 0.02/0.02 and 0.16/0.14) and took
  off (100-200k: 21/0.87, starved 0.50; < 5% from 0.2M on). So whether a run learns to eat is decided by
  chance in the first ~100k steps: intake 10 / regrowth 10 s succeeds 1/3 seeds, intake 5 / regrowth 5 s
  2/2. The earlier conclusion "the settings, not bad luck" (from 0/2 intake-10 seeds) was wrong: intake 10 is
  more fragile, not impossible. When it does learn, intake 10 stays in range better. Its training survival
  jumps to 300 s at ~0.15M steps; in-range time rises in two stages (~150 s by 0.2M, ~280 s by 0.9M) while
  pellets eaten drift down from ~47 to ~40 (it learns to eat less, not more). Figures:
  `figures/training_<run>.png`, `figures/ppo_<run>_seed{10011,10025,10029_starved}.mp4`. Sensing 15 learns by ~0.2M steps, then stays noisy
  (rollout survival 100-300 s) with no clear upward trend; its eval splits into episodes that never eat
  (seeds 10003-5, 10012, 10014, ...: low start glucose, starved by ~130 s), ones that eat and still
  starve, and 9 that survive (24-41 eaten). Figures: `figures/training_<run>.png`, animations
  `figures/ppo_<run>_seed{10020,10018_starved,10003_starved}.mp4` (sensing 15) and
  `figures/ppo_<run>_seed10011[_sampled]_starved.mp4` (sensing 141).
- **Observation (`obs_mode="nearest"`, default)** = `[glucose / glucose_max, can_eat]` followed by,
  for each of the `n_nearest` (k, default 1) nearest pellets within `sensing_range`,
  `[proximity, cos(bearing), sin(bearing), in_reach]`. With k = 1 this is the continuous port of
  GridWorld's Q-agent state (nearest-food distance + direction + glucose). Reasons:
  - **proximity `1 - d / range`**, not raw distance: inputs of order 1 for the network, and "nothing
    sensed" is naturally 0 (raw d has no natural value for absence). Equivalent to `d / range` up to a
    flip; proximity matches wef's sector sensors.
  - **No "food present" flag:** unsensed slots are all zeros ("nothing detected"), which is what a
    real sensor reports. The agent cannot know whether food exists beyond what it senses.
  - **Egocentric bearing as cos/sin:** continuous across +-pi (behind), and maps directly onto turn
    actions (GridWorld's allocentric N/S/E/W has no heading to refer to).
  - **`in_reach`** reuses `feeding.food_in_reach`, so it is 1 exactly when EAT could succeed
    (GridWorld's `O`); easier than learning the radius/cone threshold from dist and bearing.
  - **`sensing_range` defaults to the arena diagonal** (sees everything, closest to GridWorld) so a
    failed first training run is not due to limited sensing. A shorter range is more biological.
  - `obs_mode="internal"` (glucose, can_eat only) is kept as a blind baseline.
- **Wall-contact flag** (2026-11-20, `observe_wall=True`, `train_ppo.py --observe-wall`; default off):
  `hit_wall` is appended to the internal state, `[glucose, can_eat, hit_wall]`, before the food rows.
  It is 1 if the last move was clipped by a wall (`movement.enforce_bounds`), i.e. the agent pushed into
  it; swimming exactly parallel to a wall or sitting still against one gives 0; 0 after reset. Reason:
  with limited sensing, a blind agent sees `[glucose, 0, 0, 0]` in open water and when stuck at a wall,
  so a memoryless policy has one blind action per glucose level; starving `sense*` agents spent a third
  to half of their last blind minute within 3 units of a wall. A touch sense, binary and without
  direction, chosen as the simplest fix; if agents still get stuck (e.g. in corners), the next step is a
  wall sensor in the food-row format (proximity and cos/sin bearing of the nearest wall point within a
  range, like the lateral line). A state, not a rate, so dt-independent. Off by default in both the env
  and `train_ppo.py`, so older runs (no `observe_wall` in `env_kwargs.json`) replay unchanged. Wall
  contact time is not yet an evaluation metric.
- **Reward scale:** reward = drive reduction / `reward_scale`, default = one pellet's worth
  (`drive(target - intake, target)` = 100 at the current defaults): eating from 40 to 50 gives +1,
  near starvation (5 -> 15) +8, starving totals about -25. A positive constant keeps every ratio
  between rewards (the drive's convexity, `drive_n`, is what makes hungry pellets worth more) and the
  optimal policy. Avoid reward *clipping* (SB3 `VecNormalize` clips at 10 by default), which would
  flatten near-starvation rewards.
- **First-order movement** (commands set velocities directly), turn-then-move within a step (as in
  wef). Walls clip each axis (agent slides). Second-order dynamics (momentum, drag) not ported yet.
- **Training setup** (`training/train_ppo.py`, SB3 PPO, MlpPolicy: separate tanh actor/critic, 64x64 each by default;
  `ppo.net_arch` / `ppo.critic_net_arch` in the config change the widths):
  - **gamma = exp(-dt / tau), tau = 30 s** (~0.9967 at dt = 0.1), so the planning horizon is in
    seconds; SB3's default 0.99 is a 10 s horizon at dt = 0.1, shorter than the glucose half-life.
  - **Actions rescaled to [-1, 1]** with `RescaleAction` in `make_ppo_env`, used for both training and
    evaluation (one place for the translation). PPO's Gaussian starts at mean 0, std 1; on the raw
    [0, 1] move/eat ranges half the samples would clip to move = 0. The env keeps physical units.
  - **`glucose_start=(20, 80)`** in training and evaluation so the agent also experiences satiety;
    the env default stays at the target (tests and animations rely on it).
  - **No VecNormalize:** observations are already in [-1, 1] and the reward is scaled in the env.
  - 8 envs x `n_steps` 1024 = 8192 transitions per update, minibatch 256, 10 epochs, lambda 0.95,
    CPU (small MLPs). Evaluation seeds start at 10000, which training never uses.
- **YAML run configs instead of command-line flags** (2026-11-30, `training/config.py`, `configs/`). Reason:
  each new setting needed a flag, a constant, a `run_env_kwargs` argument and a docstring line, and only env
  settings were recorded (PPO settings such as `n_steps` were not). Now:
  - Sections `env` (ZebrafishEnv kwargs passed straight through, so a new env argument needs no training
    code; checked against the signature so a typo fails), `ppo` (`PPOConfig`: SB3 hyperparameters, `horizon`
    in seconds for gamma, MLP widths) and `run` (`timesteps`, `seed`). `dt` is in `env`; gamma is computed
    from it, so it stays dt-independent.
  - Every file is layered on `configs/default.yaml` (or a `base:` file), so experiment files list only what
    they change; `--set section.key=value` for one-offs, `--seed` for seeds of one config (run name gets
    `_seedS`, matching the existing seed runs).
  - The env section uses ZebrafishEnv's names directly (`observe_can_eat: false`, two cooldown booleans)
    instead of the flags' `--hide` / `--eat-cost` translation layer.
  - Each run saves its resolved config to `runs/NAME/config.yaml` (with the command as a comment), replacing
    `env_kwargs.json`. `load_run_config` falls back to `env_kwargs.json` and to `PPOConfig` / `RunConfig`
    defaults, which are therefore frozen at the pre-config values (8 envs x 1024 steps etc.); current
    defaults are changed in `default.yaml`.
  - Plain YAML, not Hydra: Hydra changes the working directory and output layout and adds more than one
    script needs. A custom loader reads `1e6` / `3e-4` as numbers (PyYAML alone reads them as strings).
- **Circular arena** (2026-11-30, `arena_shape="circle"`; `ZebrafishEnv`'s default stays `"rectangle"` so older
  runs replay unchanged; new runs get it from `configs/default.yaml`). Reason: user request (a round tank, no
  corners to get stuck in).
  - The circle is the disc **inscribed in `arena_size`** (center (50, 50), radius 50 for the default 100 x 100),
    so coordinates, drawing and `arena_size` keep their meaning; a circle needs a square size. Its area is
    pi/4 of the square (7854 vs 10000), so 20 pellets are ~27% denser; `arena_size: [112.8, 112.8]` gives the
    square's area if the comparison with rectangle runs needs equal density.
  - **Wall:** a position past radius - body_radius is pulled radially back onto it; this keeps the
    tangential part of the move, so the agent slides around the wall as it slides along a straight one.
    `hit_wall` is set the same way (position changed by the wall).
  - **Placement:** agent start and food are uniform over the disc shrunk by the margin (radius sqrt(u)).
    The rectangle draws x then y as before, so rectangle episodes are unchanged.
  - **Default `sensing_range`** = the arena's largest distance (`Arena.max_distance`): the diameter (100) for
    the circle, the diagonal (141) for the rectangle. Proximity = 1 - d / range, so with full vision the same
    pellet distance gives a different proximity in the two shapes.
- **Torus arena** (2026-12-14, `arena_shape="torus"`; not the default). Reason: user request (walls that are
  not boundaries: the agent leaves through one edge and comes back at the opposite one, like Pac-Man).
  - The **`arena_size` box with periodic edges**, any width and height. Wrapping is `np.mod` on the position
    after the move; heading is unchanged.
  - **Distances wrap too** (`movement.displacement`, minimum image): eating, sensing (proximity and bearing)
    and food placement's `food_min_distance` use the short way across the edges, so a pellet just past an
    edge is as close as it looks on the surface. Without this the agent could swim onto a pellet it cannot
    sense or eat. Each pellet is sensed once, at its nearest image.
  - **No walls:** `hit_wall` is always 0 (an `observe_wall: true` input stays constant 0; `default.yaml` sets
    it true, so torus runs should set `observe_wall: false` unless the constant input is wanted), and
    `start_margin` / `food_wall_margin` are not used (start and food uniform over the whole box).
  - **Default `sensing_range`** = `Arena.max_distance` = half the diagonal (70.7 for 100 x 100), the
    farthest any point can be.
  - `observe_position` keeps the [-1, 1] scaling, so x or y jumps between 1 and -1 at an edge (the place is
    the same). (cos, sin) of 2 pi x / width per axis would be continuous; not done until a torus run needs it.
  - `food_wedge` stays circle only. Food density: the torus has the full box area (as the rectangle), 1.27x
    the circle's, so `n_food` / regrowth comparisons with circle runs need scaling.
- **Package layout** (2026-10-26): `zfo/` (env, pure modules, scripted baselines in `policies.py`),
  `training/` (`train_ppo.py`, `metrics.py`), `viz/` (visual checks, shared `style.py`), `tests/`.
  Dependencies point one way (`training`, `viz` -> `zfo`), so the env can be used without SB3 or
  plotting code. Before this, `train_ppo.py` imported its scripted baseline from a video script.
  Editable install (`-e .` in `environment.yml`, packages listed in `pyproject.toml`) so imports work
  from any directory; output dirs (`figures/`, `runs/`) are anchored to the repo root.
- **Step info for metrics:** `info` reports the applied (clipped) `action`, plus `eat_ready` and
  `food_in_reach` recorded before eating (= the agent's observed can_eat / in_reach).

- **Evaluation metrics** (`training.metrics.episode_metrics`, shared by the training logs and the final
  random / scripted / PPO table on the same seeded episodes):
  - `glucose_target_error` = mean |g - target| over the **full episode duration**, counting time after
    starvation at error = target. A per-step mean over alive time made starving early look good.
  - `starved` (0/1, averages to the starvation rate), `time`, `total_eaten`.
  - Diagnostics, averaged over alive time: `glucose_mean`/`glucose_std` (read only with `starved`),
    `mean_move_cmd`, `mean_abs_turn_cmd`, `eat_attempt_rate`.
  - `eat_efficiency` = eats / sum over EAT bouts of ceil(bout duration / eat_cooldown), in [0, 1].
    Bout-based because the first eat of a bout needs no wait: the time-based version
    (eats * cooldown / EAT-held time) gave a precise tapper 5 at dt = 0.1 and 10 at dt = 0.05.
    Scripted forager ~0.19, precise tapper 1.0 at every dt.
    The denominator counts eat opportunities (a one-step tap is one), scoring each bout as if the
    cooldown were ready at its start. So it is an upper bound on eats, not the achievable count:
    a bout started during the cooldown from an earlier eat is a wasted opportunity. Decided to
    keep this, since the metric is meant to reward eating when eating is possible and to penalize
    presses spent on eats that cannot happen.
  - Why EAT presses fail, as fractions of EAT-held time, reach first: `eat_out_of_reach` (no pellet in
    the mouth cone) and `eat_during_cooldown` (pellet in reach, cooldown running: spamming at the food).
    The rest (~eats * dt) are successful presses. Uses `info["food_in_reach"]` / `info["eat_ready"]`,
    recorded before eating (= the agent's in_reach / can_eat). Scripted: 0.96 / 0.00; tapper: 0 / 0.
    Spamming through the cooldown costs the agent nothing (failed EATs do not restart it), so do not
    expect `eat_during_cooldown` to fall unless EAT is given a cost.
  - Every metric is a time average, an integral (sum * dt), or a physical count; step counts are not
    dt-independent.
  - **Per-episode results are kept** (2026-10-27): `evaluate` returns `{metric: array (n_episodes,)}`
    plus `seed`, and `summarize` takes the means for the table. `train_ppo.py` saves them to
    `runs/NAME/eval.npz` (keys `policy/metric`). Reason: means hide bimodal outcomes (starved vs not)
    and are misleading for ratio metrics, so later analysis (conditioning on survival, pooled ratios,
    finding a bad seed to replay with `animate_ppo.py --seed`) needs the raw episodes.
  - **Training episodes are kept too** (2026-10-27): `HomeostasisCallback` still logs one summary
    per rollout to `progress.csv`, and also saves every training episode to
    `runs/NAME/train_episodes.npz`, one entry per episode: `timestep` (total env steps when it
    ended), `env` (which parallel env) and its `episode_metrics`. Re-saved every rollout. Learning
    curves are built from it afterwards (bin by timestep, choose the statistic per metric).
  - **Undefined ratios are nan** (2026-10-27): `eat_efficiency`, `eat_out_of_reach` and
    `eat_during_cooldown` are nan for an episode without EAT presses (was 0.0, which read as "ate
    badly" / "aimed perfectly"); `summarize` averages over the episodes where a metric is defined.
  - **Raw totals** (`RAW_KEYS`, 2026-10-27): `eat_opportunities` (count), `eat_held_time`,
    `eat_out_of_reach_time`, `eat_during_cooldown_time` (s), so ratios can be pooled over episodes
    (sum of numerators / sum of denominators). Left out of the printed table.
  - **Summaries stay simple; analysis is separate** (2026-10-27): `summarize` only gives the
    per-episode means needed by the printed table and `progress.csv`. Pooling, conditioning on
    survival and distributions are done later on the saved `.npz` files (an analysis notebook);
    `POOLED_RATIOS` in `metrics.py` lists which totals pool each ratio.
  - `tests/test_metrics.py` checks the metrics on hand-built step infos (tap, one-cooldown bout,
    no presses, failure split, starved error, dt-independence of opportunities, summarize).

## Open questions / to do

- **Food-rich wedge: further controls (2026-12-04).** The uniform-food re-evaluation (Status row) shows the
  occupancy is food-following. Setup and `in_wedge_time` are built (Status row, decision below). Time in the wedge vs. its area fraction (1/4) is the measure, but a pure food-chaser also
  ends up there more, since that is where the food is: candidate controls are a uniform-food agent and the
  random policy evaluated on the wedge arena. The observation has no position, world-frame heading or
  memory, so any extra time in the wedge can come only from local food density, not place learning.
  With (x, y) added (`sense15_wedge_xy`, 2026-12-09, Status row) the uniform-food occupancy is 0.28 vs 0.25
  (sampled actions), so position alone gives little place preference. With world-frame heading added as
  well (`sense15_wedge_xy_heading`) it is 0.43 on uniform food, at a cost in starvation: a learned place
  preference (Status row). Homing vs staying is now tested (release test, 2026-12-11, Status row): the x,y + heading
  agents do both. Open: the steering-field probe (`probe_observations(x=, y=, heading=)` with no food sensed),
  whether homing depends on glucose (seed 1 homes at 70, not at 40), the release test on `sense15_wedge_xy`
  (position alone), and whether memory (e.g. a recurrent policy) does the same without position input.

- ~~Notebook outputs in git~~ decided (2026-10-29): the replay video is saved to `figures/` and not
  embedded, so a run notebook stays small (~0.2 MB with plots). `nbstripout` only if that grows.
- **What the first PPO agent learned (probes, run `ppo`, 2026-10-29):** EAT depends on food geometry,
  hardly on glucose: mean eat_cmd > EAT_THRESHOLD whenever food is ahead (0.6-0.8 far, 0.9-1.1 in reach,
  falling only slightly with glucose), < threshold when food is behind; so it holds EAT on every
  approach (explains eat_out_of_reach ~0.97), as a failed press is free. Unclipped move and turn means
  shift roughly linearly with glucose, by about the same amount in every food geometry (an additive bias:
  move up, turn rightward, ~-0.02 turn per glucose unit). **Corrected 2026-10-30:** most of that shift is
  invisible in behavior. (1) The agent spends ~90% of the time at glucose 44-59 (1st-99th percentiles
  35-65, over 20 eval episodes); the rest of the 0-100 sweep is extrapolation. (2) There, move is clipped
  to 1 (food ahead) or 0 (food to the side, behind or in reach), and turn to -1 (food behind or in reach),
  whatever the glucose. The glucose burn rate of clip(mean) is flat or *falls* with glucose, so the earlier
  reading "swims faster above target to burn excess" does not hold. What survives clipping is a turn bias
  when food is ahead or to the side (food ahead far: turn +0.13 at 45, -0.15 at 58). Open: does that bias
  matter? Test by ablation: evaluate with the glucose input clamped to the target.

- **Literature values** for the placeholders in `metabolism.py` (glucose half-life, movement and
  turning cost rates, cost exponent; drag-based power suggests p ~ 3), `INTAKE_AMOUNT` (glucose per
  prey item; current +10 causes a ~5-7 overshoot sawtooth around the target), and `EAT_COOLDOWN`.
  Changing the half-life shifts the balance with movement cost; revisit both together.
- **Speed-dependent eating** (option, not built): success probability `1 - move_cmd` (wef's
  `probabilistic_eating`) or a speed threshold. Open sub-question: use this step's `move_cmd` or the
  previous step's (the latter needs the last action in the observation).
- **Handling freeze** (wef stops movement during the eat cooldown): optional, not built.
- **Second-order movement** (`motion_order=2` in wef) not ported.
- ~~dt-independence check for the full env~~ done (2026-10-26): `forage_action` on the same 10 seeded
  episodes at dt = 0.1, 0.05, 0.02 gives the same metrics within ~1-3% (target error ~3.5, 18.3
  pellets, no starvation). Per-step counts are not dt-independent (EAT success per *step* scaled with
  dt), hence the bout-based `eat_efficiency`.
- **Training settings that are per step** (not yet tied to seconds): GAE `lambda` (0.95 ~ a 2 s blend
  at dt = 0.1), `n_steps` (1024 = 102 s per env per rollout), total timesteps, and per-step Gaussian
  exploration noise (averages out faster at smaller dt). Gamma is already set from seconds.
- **Food runs out:** the scripted forager eats ~18-19 of 20 pellets in 120 s and PPO up to all 20, so
  `total_eaten` hits a ceiling and food limits performance (next step).
- **EAT is free:** failed attempts cost nothing, so PPO holds EAT whenever hungry (~46% of the time).
  A small per-attempt cost, or restarting the cooldown on failed attempts, would reward precision.
  **Built (2026-11-02):** `ZebrafishEnv(eat_attempt_resets_cooldown=True)` / `train_ppo.py
  --eat-attempt-resets-cooldown` (default off, so earlier runs replay unchanged). Decision: an *attempt* is
  a press made once the cooldown has passed; it restarts the cooldown eaten or not. Presses during the
  cooldown cost nothing (the stronger option, where they also restart it, would make holding EAT never
  succeed and force release-then-tap; harder exploration since the initial policy presses ~50% of steps).
  So holding EAT strikes once per eat_cooldown, which keeps `eat_efficiency`'s one-opportunity-per-cooldown
  accounting exact. Baselines under the rule (30 eval episodes): scripted (holds EAT when hungry) still
  survives, error 3.74 -> 5.42, eaten 17.9 -> 17.4, efficiency 0.198 -> 0.111; random unchanged (starves).
  This also makes `can_eat` informative (the cooldown now follows the agent's own presses), so the
  hide_can_eat ablation is worth rerunning under it.
  It is also why hiding `in_reach` changes nothing (ablation, 2026-11-02): rerun that ablation with an
  EAT cost to see whether reachability is learned from proximity and bearing.
- **Learning-curve points mix two policy versions** (2026-11-02, kept as is): episodes (1200 steps) are
  longer than a rollout per env (1024), so each env ends 0-1 episodes per rollout (5-8 per rollout,
  mean 8 * 1024 / 1200 = 6.83, set by the envs' phase offsets from early starvations), and each episode
  spans policies k-1 and k. Blur <= 1 update and identical across runs, so fine for relative comparisons;
  not for exact "updates needed" counts (resolution ~ +-1 update). Options, at the next config change
  (rerun all conditions then): `n_steps = round(episode_duration / dt)` (whole episodes per rollout while
  none starve; batch_size must divide 9600, e.g. 320), and/or log the rollout each episode *started* in
  (`HomeostasisCallback`), which stays correct with early termination or longer episodes.
- **`eat_efficiency` on training episodes is noise-dominated** (2026-11-02): with sampled actions (eat
  std ~0.47) EAT flickers into 2-3 step bouts, each counting as one opportunity, so opportunities
  (~275-286 per episode) track the press flip rate, not held time (48-83 s): efficiency is ~0.07 in all
  four ablation runs, while deterministic eval separates them (0.156 full vs 0.075 neither). Read
  `eat_attempt_rate` for training curves; efficiency only for deterministic or low-noise policies.
- **Deterministic evaluation can mislead** (2026-11-02): a policy whose mean action orbits can look
  starved in `evaluate(ppo_policy(model), ...)` while its sampled actions forage fine. Report both
  deterministic and stochastic evaluation when comparing runs, and use several seeds.

- **k > 1 and a limited sensing range:** try after the first training run. With k = 1 the
  "nearest" pellet can switch between steps when two are equidistant (dithering).
  With a limited range, food out of sight may call for a recurrent policy (memory).

- SB3's `check_env` still warns that the env's action space is not symmetric [-1, 1]; expected,
  since the rescale lives in `make_ppo_env` (see Training setup).

## Known pitfalls

- **Orbiting:** with any forward speed while turning hard, the turning radius (v / omega) can equal
  the distance to a nearby pellet, so the agent circles it with the pellet stuck outside the mouth
  cone and starves. Scripted policies must pivot in place (move = 0) when a nearby pellet is outside
  the cone (see `forage_action` in `zfo/policies.py`). The first PPO agent learned to pivot in place
  by itself (see Behaviour), but watch for this when changing movement or sensing.
- `food_positions` is a numpy array: remove pellets with `Arena.remove_food(indices)` (all at once),
  never `del` or one-at-a-time removal.
- Use numpy (not `math`) in anything that may receive arrays; `wrap_angle` was switched to numpy for this.
- `ZebrafishEnv.can_eat` uses a 1e-9 tolerance so float sums of `dt` do not add an extra cooldown step.
- Gymnasium 1.x wrappers do not forward attributes: on a `RescaleAction`-wrapped env use
  `env.unwrapped.dt` etc. (`info` passes through unchanged).
- `WaypointFish` (in `animate_movement.py`): its `noise` parameter's effective std is
  `noise / sqrt(1 - smoothing^2)` (~0.34 for the defaults), not `noise`.
