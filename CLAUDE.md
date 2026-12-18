# embodied_zfo

Continuous-space, continuous-time homeostatic foraging environment for a zebrafish-like agent.
It ports the discrete-time `GridWorld` from `../embodied_organs` to the continuous setting of
`../wef` (`wef/onpolicy/custom/fish/`), keeping embodied_organs' structure and dropping wef's
multi-agent, electric-sensing and curriculum code.

**Read `docs/PORTING_NOTES.md` at the start of a session**: it holds the current status,
the design decisions (with reasons), open questions and the next step.

## Layout

Four packages, with dependencies pointing one way: `training/` and `viz/` import from `zfo/`;
`zfo/` imports from neither. The repo is installed editable (`pyproject.toml`, via `environment.yml`),
so `import zfo` works from any directory and scripts can be run by path.

| Path | Role |
|---|---|
| `zfo/movement.py` | Pure functions: `wrap_angle`, `propose_pose` (first-order kinematics), `enforce_bounds` (shape `"rectangle"`: per-axis clip; `"circle"`: radial pull-back onto the wall; `"torus"`: wraps to the opposite edge, never hits a wall), `step_pose`, `check_arena_shape`, `circle_geometry`, `displacement` (vector to points; with `period` = box size, the short way across a torus's edges) |
| `zfo/feeding.py` | Pure functions: `food_in_reach`, `nearest_food_in_reach` (eat radius + mouth cone; `period=` for a torus) |
| `zfo/metabolism.py` | Pure functions: glucose dynamics (`basal_decay`, `movement_cost`, `update_glucose`), `drive`, `drive_reward`, `in_range`, `range_reward` (homeostatic-range reward); placeholder rate constants at the top |
| `zfo/sensing.py` | Pure functions: `egocentric_bearing`, `nearest_food_observation` (k nearest pellets as proximity, cos/sin bearing, in_reach; `period=` for a torus) |
| `zfo/arena.py` | `Arena`: walls (`shape` `"rectangle"` = the box `size`, `"circle"` = the disc inscribed in it, or `"torus"` = the box with periodic edges and no walls, `period` = `size` (else None), no wall margins; `max_distance`, `outline`), food as an `(N, 2)` array, `spawn_food`, `sample_food_positions`, `regrow_food` (`food_per_regrowth` pellets, default 1, every `food_regrowth_interval` s up to `max_food` (`.inf`: no cap); off by default; with `food_wedge` (circle only) a second clock grows a pellet in that sector every `wedge_regrowth_interval` s and the first places its pellets outside it), `in_wedge`, `remove_food`, `draw` |
| `zfo/env.py` | `ZebrafishEnv(gymnasium.Env)` (also `from zfo import ZebrafishEnv`): combines the modules above; step order is eat -> move -> regrow -> glucose -> reward -> end; `reset(options=)` can set the start `position` / `heading` / `glucose`; `reward_mode` `"drive"` (default) or `"range"`; observation flags `observe_glucose` (on by default) / `observe_can_eat` / `observe_in_reach` / `observe_wall` / `observe_position` (x, y scaled to [-1, 1] about the center) / `observe_heading` (world-frame cos, sin; both off by default); with a `food_wedge`, info has `in_wedge` (-> metric `in_wedge_time`, wedge runs only) |
| `zfo/policies.py` | Scripted policies as `policy(env, obs)`: `forage_action` (reads env state; drives the `viz/animate_env.py` demo, no longer a training baseline), `random_policy` (lower bound in the training table) |
| `training/train_ppo.py` | SB3 PPO training from a YAML config: `make_env` / `make_ppo_env` (RescaleAction to [-1, 1]; take env kwargs), `load_env_kwargs`, `HomeostasisCallback`; writes `runs/NAME/` (gitignored) |
| `training/config.py` | Training configs: `TrainConfig` (`env` = ZebrafishEnv kwargs, `ppo` = `PPOConfig`, `run` = `RunConfig`), `load_config` (file layered on `configs/default.yaml` or its `base:`, then `section.key=value` overrides; unknown keys fail), `save_config`, `load_run_config` (a run's `config.yaml`, or `env_kwargs.json` + pre-config defaults for older runs), `RUNS_DIR` |
| `configs/*.yaml` | Run configs: `default.yaml` (every default, commented) and experiment files listing only what they change |
| `training/metrics.py` | `episode_metrics`, `evaluate` (per-episode metrics on the same seeded episodes for every policy), `stack_episodes`, `summarize` (means for the table and logs only; analysis uses the saved per-episode arrays), `POOLED_RATIOS`, `ppo_policy`, `print_comparison` |
| `training/evaluate_run.py` | Re-evaluates trained runs on changed env settings: `--names RUN ... --tag TAG --set env.KEY=VALUE ...` writes `runs/RUN/eval_TAG.npz` (layout of `eval.npz`, via `metrics.save_evals`) and `eval_TAG.yaml` (env used, `actions`); `--sampled` draws PPO's actions from its Gaussian as in training (default: the mean, as `eval.npz`), and `compare_eval.py` puts the action mode in its title; only env settings may change, and the observation must match the model. `compare_eval.py --names RUN:TAG` reads it |
| `training/homing.py` | Release (homing) test for wedge runs: `--names RUN ...` releases the model in the run's env with no food from a rotation-symmetric start set (radii x angles x headings, two glucose levels, sampled actions) and writes `runs/RUN/homing.npz` + `homing.yaml`; `homing_metrics` / `true_vs_phantom` compare reach, latency, early approach and exit time for the true wedge vs its rotated copies (phantoms); `viz/plot_homing.py --names ... --labels ... --out OUT` draws `figures/homing_OUT.png` and `_map.png`; `viz/plot_homing_tracks.py --names ... --labels ... --out OUT [--glucose G]` plots one release per start (4 starts outside the wedge) per seed, a row per setting, in `figures/homing_tracks_OUT.png` |
| `training/probe.py` | Policy probing: `probe_observations` (hand-built observations, one feature swept), `policy_gaussian` (actor mean and std in physical action units, unclipped), `eat_probability` |
| `viz/style.py` | Shared palette, `style_trace`, `trail_segments` (drops segments that cross a torus edge), `periodic_offsets` (shifts for drawing the agent's periodic copies in a torus), `FIGURES_DIR` (repo-root `figures/`, gitignored) |
| `viz/plot_*.py`, `viz/animate_*.py`, `viz/compare_steering.py` | Visual checks. `animate_torus.py` runs a sensor-driven scripted agent in a torus (`figures/torus_demo.mp4`; periodic copies of the agent and its sensing disc show both sides of an edge). `animate_ppo.py` replays a trained model on an evaluation episode; `plot_training.py --name NAME` draws learning curves from `train_episodes.npz` (one row: survival, starved, eaten, and `in_range_time` (s) for runs that saved it; per-rollout mean ± standard error, x = env steps over all envs); `compare_training.py --names A B ... [--labels ...] --out OUT` overlays up to 4 settings in `compare_OUT.png` (runs with the same label are seeds of one setting: line = mean across seeds of per-seed rollout means, band = ±1 SE across seeds) (survival, starved, eaten, time in glucose range; whole run, plus a zoomed row of the first N steps with rollout boundaries if `--zoom N`) and `compare_OUT_eat.png` (EAT attempt rate, strike rate, strike miss; `_homeostasis` in figures made before 2026-11-05); `compare_eval.py --names A B ... [--labels ...] --out OUT` compares final models on their `eval.npz` episodes in `compare_OUT_eval.png` (per-episode dots, random policy mean; any number of runs; runs with the same label are seeds of one setting: open markers are per-seed means and the black marker is mean ± SE across seeds (a single run: SE over episodes); `\n` in a label breaks the line) |
| `notebooks/*.ipynb` | Analysis notebooks (`ppo_analysis.ipynb`: evaluation episodes, replay video saved to `figures/` (not embedded), policy probing). Thin: they import from `training/` and `viz/`, so reusable code goes in those packages, not in cells |
| `tests/test_*.py` | pytest suites, one per `zfo` module, plus `test_metrics.py`, `test_config.py`, `test_train_ppo.py`, `test_probe.py` and `test_homing.py` for `training/` |

## Conventions

- **Pure modules + thin env.** Physics, feeding and metabolism are pure functions that take state as
  arguments and return new values (never mutate inputs). `zfo/env.py` only orchestrates them;
  `Arena` owns world state. Keep new logic in this shape.
- **Time is physical.** All rates are per second and `dt` is explicit; never bake `dt` into
  constants (wef's `cfg.py` does; we deliberately don't). Durations such as the eating cooldown and
  episode length are in seconds. A change should not alter the dynamics when `dt` changes, beyond
  sampling; check this when adding anything time-dependent. This applies to evaluation metrics too:
  use time averages, integrals (sum * dt) or physical counts, never raw step counts; and to training
  settings (gamma is set from a horizon in seconds).
- **Angles:** radians, 0 = +x, counterclockwise positive, wrapped to [-pi, pi] with `wrap_angle`
  (numpy-based, works on arrays). Observations should be egocentric (relative to heading).
- **Placeholders are labeled.** Metabolic rates in `zfo/metabolism.py` and `EAT_COOLDOWN` in `zfo/env.py` are
  placeholders until set from the zebrafish literature; keep them named and documented.
- **Style:** match the existing code (docstrings on every function, short inline comments,
  descriptive names, numpy vectorization over loops).

## Environment and commands

- Conda env `embodied_zfo`, defined by `environment.yml`. Run everything with
  `conda run -n embodied_zfo ...`.
- **Every package must be tracked in `environment.yml`.** Installing is fine, but do it by adding the
  package to `environment.yml` first (conda-forge, or under a `pip:` section if it is pip-only) and
  then running `conda env update -n embodied_zfo -f environment.yml --prune`. Never `conda install` or
  `pip install` directly, so the file stays the single record of dependencies. Mention new
  packages to the user.
- Tests: `conda run -n embodied_zfo python -m pytest -q` (all should pass before committing).
- Visual checks: `conda run -n embodied_zfo python viz/animate_env.py` (and the other `viz/` scripts);
  outputs go to the repo-root `figures/` from any working directory.
- Training: `conda run -n embodied_zfo python training/train_ppo.py [--config CONFIG] [--name NAME] [--seed S] [--set SECTION.KEY=VALUE ...]` (~4 min for
  the default 1.5M steps). **Every setting is in a YAML config, not a flag:** `configs/default.yaml` holds the defaults (both flags hidden, wall flag on,
  attempt cost, 15 pellets with one regrown every 10 s, 300 s episodes, start glucose 0-100, range reward (+1/s in 40-60, -100 on starving);
  64x64 actor and critic, 1.5M steps), and an experiment file in `configs/` lists only what
  it changes (`base: OTHER.yaml` to layer on another config). `--config` takes a path or a name in `configs/`; `--name` defaults to the config's name
  (+ `_seedS` if the seed is not 0); `--set` overrides values for one run (parsed as YAML, e.g. `--set env.sensing_range=15 ppo.net_arch=[256,256]`).
  **New settings:** a ZebrafishEnv argument needs no code (add it under `env:`; give it a value in `default.yaml` if training should differ from the env
  default); a PPO or run setting is a field in `PPOConfig` / `RunConfig` (`training/config.py`; their defaults are the pre-config values, keep them) plus
  a line in `default.yaml`. `ZebrafishEnv`'s own defaults stay all-observed (but no wall flag) / no cost / no regrowth / 120 s, so older runs whose
  `env_kwargs.json` is `{}` replay unchanged. Writes `runs/NAME/model.zip`, `config.yaml` (the resolved config; read back by `load_run_config` /
  `load_env_kwargs`, so replay, probes and plots rebuild the same observation and rollout size; runs before 2026-11-30 have `env_kwargs.json` instead),
  `progress.csv`, `train_episodes.npz` (every training episode's metrics, with timestep and env) and `eval.npz` (per-episode evaluation metrics), then prints the random /
  PPO table). SB3 prints a table every update, so redirect stdout to a log file.
  Replay a trained agent: `conda run -n embodied_zfo python viz/animate_ppo.py --name NAME [--seed S] [--sampled]` (`--sampled`: actions drawn from the policy's Gaussian, as in training; needed when the mean action misrepresents the policy; `--tag TAG --set env.KEY=VALUE ...`: replay on changed env settings, as `training/evaluate_run.py`, saved as `ppo_NAME_TAG_seedS.mp4`).
- Notebooks: open `notebooks/*.ipynb` with the `embodied_zfo` kernel (VS Code, or
  `conda run -n embodied_zfo jupyter lab`). To check one runs headless: `conda run -n embodied_zfo jupyter
  nbconvert --to notebook --execute NB.ipynb --output-dir <scratch dir>` (keeps outputs out of the repo copy).
- New modules go in the package they belong to; keep `zfo/` free of training and plotting code.
  If `pyproject.toml` gains a package, re-run the `conda env update` above.

## Keeping notes current

When a porting step is completed or a design decision is made, update `docs/PORTING_NOTES.md`
(status, decision + reason, open questions, next step) in the same session.

Claude edits only the docs it maintains: `docs/PORTING_NOTES.md` and this `CLAUDE.md`. Other files in
`docs/` (e.g. `docs/PPO + Env Notes.md`) are the user's own notes: read them, but never modify them;
point out anything outdated in the reply instead.
