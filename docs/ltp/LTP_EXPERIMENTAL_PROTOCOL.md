# LTP Texture Experiments: Experimental Protocol

The protocol for the Local Ternary Pattern (LTP) texture-feature experiments: what is
being tested, how the object models are trained, how recognition is evaluated, how LTP
enters the matching decision, and which conditions are swept.

Two studies share this protocol:

- **BICA study** (grayscale `ltp` on retextured YCB). Archived in full -- configs,
  analysis, paper source, and the original chi-square vs Hellinger branch analysis --
  on the `bica-exp` branch.
- **Journal follow-up** (this branch, `journal-rgb-ltp`): per-channel color texture
  (`ltp_rgb`, `ltp_hsv`) and a second dataset, 3DCoMPaT++.

Companion documents: `EVIDENCE_ACCUMULATION.md` (how tolerance/weight enter the
evidence computation), `3DCOMPAT_EXPERIMENTS.md` (the 3DCoMPaT++ dataset pipeline and
its failure modes).

---

## 1. Objective

Test whether a rotation-invariant LTP texture feature lets Monty discriminate objects
that are **geometrically identical and differ only in surface texture** — the case
where pose and curvature evidence are provably uninformative, so any discrimination
must come from texture.

## 2. Object sets

**Primary — retextured YCB** (`$MONTY_DATA/retextured_ycb`), 11 objects:

| Group | Objects | Role |
|---|---|---|
| Reskinned baseballs | `baseball`, `porous_baseball`, `matted_baseball`, `flecked_baseball` | Identical geometry; texture is the only discriminator |
| Reskinned softballs | `softball`, `blotchy_softball`, `woven_softball`, `zigzagged_softball` | Same |
| Distinct controls | `mug`, `bowl`, `banana` | Verify the rest of the pipeline still works |

**Secondary — 3DCoMPaT++** (`$MONTY_DATA/compat3d_ltp`), 11 objects, same design:

| Group | Objects | Role |
|---|---|---|
| Ottomans (one geometry, four leathers) | `ottoman_000_leather{00,03,09,16}` | Texture is the only discriminator |
| Benches (one geometry, four woods) | `bench_000_wood{10,04,33,44}` | Same |
| Distinct controls | `chair_000_regression`, `table_002_regression`, `boat_000_regression` | Pipeline check |

See `3DCOMPAT_EXPERIMENTS.md` for how the dataset is built. (An earlier vase/jug set,
`compat3d_habitat`, is still configured for the distant-agent experiments described
there, but no RGB-LTP arm uses it.)

## 3. Sensing and the LTP feature

Habitat **surface agent** (a distant-agent variant exists for the same objects), with a
64×64 patch sensor at zoom 10 and a 64×64 view-finder.

`CameraSM` emits, per observation: pose vectors (surface normal + curvature
directions), HSV, principal curvatures (raw and log), and one texture histogram:
`ltp`, `ltp_rgb` or `ltp_hsv`, depending on the sensor-module config.

LTP extraction (`utils/sensor_processing.py`), following the split formulation of
Tan & Triggs:

- positive codes: neighbor ≥ center + 5; negative codes: neighbor ≤ center − 5
  (8 neighbors, radius 1, on a 0–255 channel)
- each code map is encoded rotation-invariantly, by one of two schemes:
  - **`ror`** (rotate-to-minimum): every 8-bit pattern is replaced by its smallest
    circular rotation → 36 classes per sign → **72 bins**. Used by the BICA configs
    (`camera_surf_rgba_ltp`).
  - **`uniform`**: ROR, then every pattern with more than two 0/1 transitions is
    lumped into one "non-uniform" bin → 10 classes per sign → **20 bins**. Used by
    all journal-study arms (`*_uniform` sensor modules).
- the two histograms are concatenated and L1-normalized
- only **on-object pixels** contribute to the histogram

The three texture features differ only in which channels are histogrammed:

| Feature | Channels | Bins (`uniform`) |
|---|---|---|
| `ltp` | grayscale | 20 |
| `ltp_rgb` | R, G, B, each separately | 3 × 20 = 60 |
| `ltp_hsv` | H, S, V, each separately | 3 × 20 = 60 |

Each channel keeps its own normalization. In `ltp_hsv` the hue channel gets two
corrections by default: hue differences are wrapped around the color circle (so red
at 250 → 5 is a step of +10, not −245), and each pixel's hue vote is weighted by its
saturation (hue is meaningless on gray pixels). `hue_handling: linear` and
`hue_saturation_weighting: false` switch both off
(`camera_surf_rgba_ltp_hsvchan_linear_uniform`).

For grayscale `ltp` only, the sensor module also reports `ltp_pixel_stats` (patch
mean intensity and variance). This is metadata about the observation, not a matched
feature; the matching step uses it to decide whether to trust the texture signal (§5).

---

## 4. Training — building the object models

Training is **not** learning a classifier. It builds a graph model of each object, and
it is fully supervised: the object's identity and ground-truth pose are handed to the
model, so no matching or recognition happens at all.
`MontySupervisedObjectPretrainingExperiment.run_episode` calls
`switch_to_exploratory_step()` up front and skips the matching machinery entirely. The
episode is pure data collection.

**Episode = one object in one rotation.** Habitat places the object; a `GetGoodView`
positioning procedure on the view-finder walks the agent in until the object is at a
usable distance. The surface agent then crawls over the object under
`SurfacePolicyCurvatureInformed` with `use_goal_driven_actions: false` (the `goal0`
policy — during training there is no hypothesis to test, so the curvature-following
policy runs unguided). It holds a 0.025 m standoff, follows principal-curvature
directions with a bias that decays after 32 steps, and takes at least 8 general /
12 heading steps before changing course.

**Each step** yields a feature dict at a 3D location (pose vectors, HSV, curvatures,
texture histogram) which goes into the LM's buffer.

**Step budget.** `num_exploratory_steps: 1000` is the *length* of the exploration
phase, not a ceiling on it: `min_steps` returns it for the exploratory step type, and
the episode ends as soon as `exploratory_steps > 1000`. Only steps the sensor and LMs
actually process increment that counter — a **motor-only step** (e.g. the patch has
come off the object and the agent must get back on it) bumps `episode_steps` and
`total_steps` but not `exploratory_steps`. So an episode always yields 1000 processed
observations, but may take more than 1000 simulator steps to get them.
`max_total_steps` is the safety net for exactly that gap: the loop breaks on
`model.episode_steps >= max_total_steps`, and `episode_steps` counts everything,
motor-only steps included. Its job is to stop an episode where the agent is thrashing
on a thin or awkward object and never accumulating its 1000 useful observations; in
the normal case it never fires.

> Note on the two `max_total_steps`. `monty_args.max_total_steps: 2500` (from the
> `graph_exp1000_e3_t3_tot2500` group) is stored on the Monty model but is **not** what
> the loop reads. The experiment reads `config["max_total_steps"]`, set directly in the
> experiment yaml — **6000** in the LTP configs. That is the value in force; the 2500 is
> inert. `max_train_steps: 1000` bounds the *matching* phase and is therefore also dead
> weight in pretraining, which never enters matching. (`MontyExperiment` auto-raises
> `max_total_steps` if it is ever configured below `num_exploratory_steps`, so the two
> cannot contradict each other.)

**Turning the buffer into a graph.** At episode end the ground-truth label, position
and rotation are written into the LM (`detected_object`, `detected_rotation_r` from the
target quaternion), so the collected points are placed into the object's model frame
exactly, with no pose-estimation error. `post_episode` then hands the buffer to
`GraphMemory._build_graph` → `GraphObjectModel.build_model`, where
`graph_delta_thresholds` decide whether an observation is distinct enough from what is
already stored to become a new node. In `displacement_delta_d0001_ltp.yaml` a point is
kept if it differs by more than:

- 1 mm in space, **or**
- π/8 in surface normal, **or**
- 1 in either log curvature, **or**
- 0.1 in hue.

Everything else is a redundant re-observation and is dropped. This is why LTP must be
*sensed* during training even though it is not *matched*: every stored node carries the
LTP histogram observed there, and that is what evaluation later compares against.

**Repeats.** Each object is visited once per epoch for **14 epochs** — one per rotation
in `rotations_all`, the 14 fixed viewpoints that jointly give good coverage. Successive
epochs *extend* the same graph (`_extend_graph`), so all 14 views accumulate into one
model per object. Seed 42, `min_train_steps: 3`.

**Output.** 11 graphs in
`$MONTY_MODELS/my_trained_models/<run_name>/pretrained/model.pt` (e.g.
`surf_pre_training_11retextured_obj_ltp`, `surf_pre_training_3dcompat_ltp_rgb`), each
a point cloud of nodes carrying (location, pose vectors, HSV, curvatures, texture
histogram).

**Which conditions need their own training run.** Anything that changes *what gets
stored in the nodes* — LTP encoding (ROR / uniform), grayscale vs
per-channel `ltp_rgb` / `ltp_hsv`, hue handling, on-object masking, ambient vs default lighting — requires
re-running pretraining, because the stored histograms themselves change. Anything that
only changes *how stored histograms are compared* — distance metric, tolerance, feature
weight — is an eval-time knob and reuses a single pretrained model. This is why the
metric/tolerance/weight sweep is cheap and the encoding/lighting sweep is not.

---

## 5. Evaluation — object recognition

The pretrained graphs are loaded and frozen. Each episode presents one object in a
**random rotation** (`RandomRotation` sampler, so essentially never one of the 14
training rotations), and Monty must recognize both *which object* it is and *what pose
it is in*, from scratch, by moving over it. **10 epochs × 11 objects = 110 episodes**,
seed 42.

**Hypothesis space.** `MontyForEvidenceGraphMatching` with `EvidenceGraphLM` maintains,
for every known object, a large set of hypotheses of the form *"I am on object X, at
node location L, with the object in rotation R."* The space is seeded at the first
observation from graph nodes consistent with the sensed pose; thereafter each
hypothesis is displaced by the agent's actual movement and rescored.

**Scoring a step.** For each hypothesis, `BurstSamplingHypothesesUpdater`
(`max_nneighbors: 5`) looks at the up-to-5 stored nodes nearest to where that
hypothesis predicts the sensor now is; nodes farther than `max_match_distance: 0.01`
(1 cm) are excluded outright. For each candidate node, two quantities are computed and
**added**:

1. **Pose evidence**, roughly in [−1, +1], from the angular agreement between the
   observed surface normal / curvature direction and the stored node's (scaled by the
   `pose_vectors` weight).
2. **Feature evidence**, in [0, 1]: the weighted average over HSV, log curvatures and
   `ltp`, where each feature contributes
   `clip(tolerance − distance, 0, ∞) / tolerance`.

The **best** of the ≤5 neighbouring nodes represents that hypothesis for the step, and
the hypothesis's running evidence is updated as a weighted blend of its old evidence and
this step's score. With `evidence_threshold_config: all`, every hypothesis is updated
each step rather than only the top ones. Evidence is therefore an accumulating vote
across the trajectory: the correct object/pose keeps collecting positive increments,
while wrong ones stall as soon as geometry or texture stops agreeing. (Full derivation
in `EVIDENCE_ACCUMULATION.md`.)

**The LTP term.** Its distance is the **Hellinger** distance between the stored and
observed histograms — bounded in [0, 1], which replaced the original unbounded,
asymmetric chi-square. Current operating points:

| Feature | Weight | Tolerance |
|---|---|---|
| `ltp` | 2.0 | 0.50 |
| `ltp_rgb` | 2.0 | 0.23 |
| `ltp_hsv` | 2.0 | 0.23 (borrowed from `ltp_rgb`, not recalibrated) |
| `hsv` | [2, 0.5, 0.5], or [0, 0, 0] in texture-only arms | [0.1, 0.2, 0.2] |
| `pose_vectors` | 1, 1, 1 | — |
| `principal_curvatures_log` | 1, 1 | 1, 1 |

A **reliability gate** (grayscale `ltp` only) forces the LTP weight to 0 *for that
observation* when the patch
is dark (mean intensity < 60), saturated (mean > 230), or nearly uniform (variance
< 400) — regimes where the texture signal is dominated by sensor noise.

**Why LTP is the whole game here.** For the eight same-geometry objects in either
dataset, pose evidence is by construction *identical* across the four members of a
group: the geometry is the same mesh. The only terms that can separate them are
texture and color. This is why the no-texture arm is the meaningful control — it
reduces the model to geometry-only and should collapse the groups
(`ablgrid_*_neither`, `randrot_3dcompat_ltp_none`).

**Deciding a match.** `_threshold_possible_matches` sums evidence per object and keeps
every object within `x_percent_threshold` (20%) of the maximum:
`th = max_evidence − 0.20 × max_evidence`. When exactly one object survives that margin
(and the pose has converged), the LM enters terminal state `match`; the episode ends
once `min_lms_match: 1` LM is in that state, but never before `min_eval_steps: 20`. If
no object clears the bar, the state is `no_match`. If neither happens within
`max_eval_steps: 500` matching steps (or 6000 total steps), the episode is a `time_out`,
and the most-likely hypothesis at that moment is still recorded.

**Active sensing.** Unlike training, evaluation uses the `goal1` policy
(`use_goal_driven_actions: true`) with the `EvidenceGoalGenerator`. Once the LM is
partway to a decision it proposes *where to move next* to maximally disambiguate the
remaining candidates (`goal_tolerances.location: 0.015`, `x_percent_scale_factor: 0.75`
so hypothesis-testing starts before the full classification margin is reached). The
trajectory is not a passive scan — the model steers the sensor toward locations it
expects to be discriminative.

**The key asymmetry to keep in mind:** training sees 14 fixed rotations *and is given
the labels*; evaluation sees unseen random rotations and gets nothing. That gap is why
the encoding must be rotation-invariant: a histogram that depended on patch
orientation would only be valid at the training viewpoints. Both `ror` and `uniform`
are rotation-invariant; the ROR-vs-uniform ablation tests histogram granularity
(72 vs 20 bins), not invariance.

---

## 6. Tolerance calibration

The tolerance is not guessed. `MontyLTPDistanceExperiment` (`plot_ltp_distances*`)
loads a pretrained model and measures the **within-object** vs **across-object**
histogram-distance distributions under each candidate metric (Hellinger, plus
chi-square, L1/L2/intersection/Bhattacharyya/correlation/KL/Jensen-Shannon for
comparison). The Hellinger implementation is the one Monty matches with, so its
plotted distances are exactly what Monty computes.

Only the grayscale `ltp` tolerance (0.50) was calibrated this way, on the BICA model.
The `ltp_rgb` / `ltp_hsv` tolerance (0.23) has not been recalibrated against the
journal models; pooling three channels changes the distance distribution, and hue
behaves differently from R/G/B.

Because feature evidence is non-negative and additive, a mismatching node is never
*penalized* — all of LTP's discriminative work is done by the **gap** between the
evidence a correct node accrues and what a wrong one accrues. The tolerance is therefore
chosen to maximize that gap (`best_tolerance`), not by a hard separating threshold
(`best_threshold`, Youden's J, is retained only as a reference; it picks systematically
too-tight values that clip correct-object nodes to zero).

---

## 7. Conditions swept

| Axis | Values | Retrain needed? |
|---|---|---|
| Distance metric | chi-square (original, BICA only) vs Hellinger | No |
| Tolerance | Hellinger {0.03 … 0.50} (BICA); 0.23 for `ltp_rgb` / `ltp_hsv` | No |
| LTP weight | {0, 1, 2, 5, 20} (BICA); 2.0 in the journal arms — **weight 0 = no-texture control** | No |
| HSV point feature | on ([2, 0.5, 0.5]) vs off ([0, 0, 0]) | No |
| Encoding | `ror` (72 bins) vs `uniform` (20 bins), both rotation-invariant; multi-scale radii 1/2/3 on `bica-exp` only | **Yes** |
| Color texture | grayscale `ltp` vs per-channel `ltp_rgb` vs `ltp_hsv` | **Yes** |
| Hue handling (`ltp_hsv`) | circular + saturation-weighted vs linear | **Yes** |
| On-object masking | masked vs unmasked histograms | **Yes** |
| Illumination | default Habitat lighting vs `AMBIENT_LIGHTS` | **Yes** |
| Agent | surface vs distant | **Yes** |
| Dataset | retextured YCB vs 3DCoMPaT++ (`compat3d_ltp`) | **Yes** |

The journal-study 3DCoMPaT++ arms (all surface agent, `uniform` encoding, 11 objects ×
10 random rotations):

| Texture feature | HSV point feature | Eval config | Pretrained model |
|---|---|---|---|
| none | off | `randrot_3dcompat_ltp_none` | `surf_pre_training_3dcompat_ltp_gray` |
| none | on | `randrot_3dcompat_ltp_hsv` | `surf_pre_training_3dcompat_ltp_gray` |
| `ltp` | off | `randrot_3dcompat_ltp_gray` | `surf_pre_training_3dcompat_ltp_gray` |
| `ltp_rgb` | off | `randrot_3dcompat_ltp_rgb` | `surf_pre_training_3dcompat_ltp_rgb` |
| `ltp_rgb` | on | `randrot_3dcompat_ltp_rgb_hsv` | `surf_pre_training_3dcompat_ltp_rgb` |
| `ltp_hsv` (circular hue) | off | `randrot_3dcompat_ltp_hsvchan` | `surf_pre_training_3dcompat_ltp_hsvchan` |

The linear-hue `ltp_hsv` sensor module exists, but no experiment uses it yet.

---

## 8. Measures

Each episode writes a row to `eval_stats.csv` with `primary_performance` ∈ {`correct`,
`correct_mlh`, `confused`, `confused_mlh`, `no_match`, `time_out`, `patch_off_object`},
plus `num_steps` and `rotation_error`. Two accuracies are reported:

- **strict** — `primary_performance == "correct"`: converged on the right object within
  the 20% margin.
- **inclusive** — also counts `correct_mlh`: the right object was leading at timeout but
  never opened a 20% gap.

The difference between the two is itself informative: a texture feature that is
discriminative but *weak* shows up as `correct_mlh` rather than `correct`. Also reported:
mean steps to convergence and mean rotation error. `scripts/compare_eval_runs.py`
tabulates these across runs; everything is mirrored to wandb.

The headline contrast is accuracy on the **eight same-geometry objects** (reskinned
balls, or ottomans + benches) versus the **three distinct controls**, since only the
former isolates the texture feature.

---

## 9. Running it

```bash
conda activate tbp.monty
cd ~/Projects/tbp.monty

# Retextured YCB: train (once per sensing condition), then evaluate
python run.py experiment=surf_pre_training_11retextured_obj_ltp
python run.py experiment=randrot_11retexturedobj_surf_agent_ltp

# 3DCoMPaT++: three pretraining runs back all six eval arms (table in §7)
python run.py experiment=surf_pre_training_3dcompat_ltp_gray
python run.py experiment=surf_pre_training_3dcompat_ltp_rgb
python run.py experiment=surf_pre_training_3dcompat_ltp_hsvchan
python run.py experiment=randrot_3dcompat_ltp_rgb   # ...and the other randrot_3dcompat_ltp_* arms

# Calibrate the tolerance against the stored histograms (BICA multiscale model; see §10)
python run.py experiment=plot_ltp_distances_surf_multiscale

# Compare runs
python scripts/compare_eval_runs.py <results_dir> [<results_dir> ...]
```

Every yaml in `conf/experiment/` is snapshot-tested. After editing an experiment (or
anything it composes), regenerate with
`python src/tbp/monty/conf/update_snapshots.py` and commit the diff.

---

## 10. Known inconsistencies

- `randrot_11retexturedobj_surf_agent_ltp.yaml` has `run_name: ..._t050` while the LM
  config sets tolerance 0.50 and weight 2.0. Currently consistent, but the name will not
  track a retune.
- `amb_randrot_11retexturedobj_surf_agent_ltp.yaml` has `run_name: ..._t018` while
  composing the same tolerance-0.50 LM config — the run name encodes a tolerance it is
  not actually using.
- The only calibration config, `plot_ltp_distances_surf_multiscale.yaml`, loads the
  BICA multiscale grayscale model (whose pretraining config lives on `bica-exp`). There
  is no calibration config for an RGB/HSV model yet; one is needed (with `feature:
  ltp_rgb` or `ltp_hsv`) to calibrate the 0.23 tolerance.
