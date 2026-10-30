# 3DCoMPaT++ Experiments: Config Guide & Troubleshooting

How to run the 3DCoMPaT++ experiments on this branch (`journal-rgb-ltp`), how the
configs fit together, and how to recognize and fix the issues this dataset runs into.

The goal: test rotation-invariant LTP (local ternary pattern) texture features on
objects that share geometry but differ in material. 3DCoMPaT++ provides exactly that
via "compositions" -- the same mesh with different materials assigned to its parts.
The experimental design (conditions, measures, operating points) is in
`LTP_EXPERIMENTAL_PROTOCOL.md`; this document covers the dataset and configs.

There are three datasets, all converted from 3DCoMPaT++ into Habitat's layout:

| Dataset (`$MONTY_DATA/...`) | Objects | Used by |
|---|---|---|
| `compat3d_ltp` | ottoman ×4 leathers, bench ×4 woods, chair / table / boat controls | **The RGB-LTP study** (surface agent) |
| `compat3d_habitat` | vase ×4, jug ×4 compositions, planter / stool / basket | Older distant-agent experiments |
| `compat3d_habitat_test` | boat ×3, chair ×3 compositions, 2 rotations each | Rendering smoke tests (`scripts/compat3d_test/`) |

## The RGB-LTP experiments (`compat3d_ltp`)

```bash
export MONTY_DATA=~/tbp/data   # wherever compat3d_ltp lives

# Pretraining: one run per stored texture feature
python run.py experiment=surf_pre_training_3dcompat_ltp_gray     # ltp
python run.py experiment=surf_pre_training_3dcompat_ltp_rgb      # ltp_rgb
python run.py experiment=surf_pre_training_3dcompat_ltp_hsvchan  # ltp_hsv

# Eval: six arms, each loading one of the three models above
python run.py experiment=randrot_3dcompat_ltp_rgb
```

The six eval arms (`randrot_3dcompat_ltp_{none,hsv,gray,rgb,rgb_hsv,hsvchan}`) and
the model each loads are tabulated in `LTP_EXPERIMENTAL_PROTOCOL.md` §7. Eval models
are read from `${constants.retextured_pretrained_dir}/<pretraining run_name>/pretrained/`,
so run the matching pretraining first.

Quick smoke test: append `experiment.config.n_train_epochs=1` (one rotation per
object).

### Config map

All under `src/tbp/monty/conf/`:

| File | Role |
|---|---|
| `experiment/surf_pre_training_3dcompat_ltp_{gray,rgb,hsvchan}.yaml` | Supervised pretraining, 14 rotations, surface agent, `goal0` policy |
| `experiment/randrot_3dcompat_ltp_*.yaml` | Evidence-LM eval, 10 random rotations per object |
| `environment/habitat_3dcompat_ltp_surf_agent_semantics0.yaml` | Copy of `retextured_surf_agent_semantics0` with `data_path: $MONTY_DATA/compat3d_ltp` |
| `env_interface/train_3dcompat_ltp_predefined.yaml` | The 11 object names + `rotations_all` (train) |
| `env_interface/eval_3dcompat_ltp_random.yaml` | Same 11 names + `RandomRotation` (eval) |
| `monty/sensor_module/camera_surf_rgba_ltp_{uniform,rgb_uniform,hsvchan_uniform}.yaml` | Which texture histogram is stored |
| `monty/learning_module/evidence_1lm_nn5_dod0025_*.yaml` | Which features are matched, with what weight/tolerance |

The surface-agent configs use **no positioning procedure**: `GetGoodView` issues
`look_down` / `look_up` actions that the surface agent's action space lacks. The
curvature-informed surface policy walks the agent onto the object from its start
pose instead, as in the retextured-YCB surface recipe.

To change which objects are used: edit `object_names` in **both** env-interface files.
Names must match the directories in `$MONTY_DATA/compat3d_ltp/objects/` (also listed
in `object_names.yaml` there).

## The older distant-agent experiments (`compat3d_habitat`)

Still in the tree but not part of the RGB-LTP study:

- `experiment/supervised_pre_training_3dcompat_obj_ltp.yaml` -- distant-agent
  pretraining with grayscale `ltp` (`camera_dist_ltp`, `displacement_delta_d0001_ltp`),
  `GetGoodView` positioning at 0.1 m (see Issue 2).
- `experiment/base_config_3dcompatobj_dist_agent.yaml` -- evidence-LM eval. Its
  `model_name_or_path` points at `supervised_pre_training_3dcompat_obj`, a
  no-texture baseline pretraining config that **no longer exists** on this branch.
  Override `experiment.config.model_name_or_path` to use it.
- `environment/habitat_3dcompat_dist_agent_semantics0.yaml`,
  `env_interface/{train,eval}_3dcompatobj_predefined.yaml`,
  `env_interface/positioning_procedures_{train,eval}/getgoodview_viewfinder_patch_dist01.yaml`.
- Test variants: `environment/habitat_3dcompat_test_dist_agent_semantics0.yaml` +
  `env_interface/test_3dcompatobj_predefined.yaml` (the `compat3d_habitat_test` set).
  `scripts/compat3d_test/render_{sensor_snapshots,episode_start_view}.py` render what
  the sensor sees with these.

## The dataset pipeline

1. 3DCoMPaT++ requires a licensing form before download
   (https://3dcompat-dataset.org/doc/dl-dataset.html); fetch the `3D_ZIP` modality.
2. Convert with the `convert_compat3d_to_habitat.py` converter. It is kept outside
   this repo on purpose (tooling for licensed data) and is not in this clone. It
   applies material compositions, rescales meshes to 0.12 m max extent, centers them,
   and writes the Habitat layout below.
3. Object naming. `compat3d_ltp` uses `<class>_<shape>_<distinguishing material>`,
   e.g. `ottoman_000_leather03` is ottoman shape `1a_000` with a `leather_03` seat;
   `*_regression` names the controls. `object_manifest.yaml` next to `objects/` records
   each object's shape id and per-part materials. The older sets use
   `<class>_<shape>_c<comp>` (`vase_000_c00`) or a composition hash
   (`boat_01d_8e342e07`).

Expected layout -- the `objects/` parent directory is load-bearing:

```
$MONTY_DATA/compat3d_ltp/
├── object_names.yaml
├── object_manifest.yaml
└── objects/
    ├── ottoman_000_leather00/
    │   ├── ottoman_000_leather00.glb
    │   └── ottoman_000_leather00.object_config.json
    └── ...
```

Keep the datasets out of git: they are licensed data and this repo is public.

## Known issues and fixes

### 1. `ValueError: No valid habitat data found in <data_path>`

Habitat's `load_configs` does not recurse, and Monty's `HabitatSim`
(`src/tbp/monty/simulators/habitat/simulator.py`) accepts only three layouts:
`configs/*.object_config.json` (YCB v1.2 style),
`objects/<name>/<name>.object_config.json`, or all config files directly in
`data_path`. Per-object subdirectories **without** the `objects/` parent match none of
them and silently load 0 templates.

Fix: `mkdir objects && mv <object dirs> objects/` (the converter already emits this
layout).

### 2. `ValueError: May be initializing experiment with no visible target object`

Distant-agent experiments only (the surface-agent arms do not use `GetGoodView`).

The most confusing failure: it appears at a *different episode each run*
(nondeterministic), so it looks like a flaky object or data bug. It isn't.

Cause: `GetGoodView` positioning approaches the object in 1 cm steps until the closest
visible point is within `good_view_distance` (default **0.03 m**). Furniture rescaled
to 0.12 m has sub-centimeter-thin parts (stool legs, basket weave); during the approach
the camera steps through a gap, ends up *inside* the object seeing nothing, and the
procedure raises. Small jitter in the depth-based semantic estimate decides which
episode trips first.

Fix: use the `getgoodview_viewfinder_patch_dist01` positioning configs
(`good_view_distance: 0.1`), already wired into the distant-agent experiments. YCB
never hits this because its objects are solid and chunky.

### 3. Object name lookup is substring-based

`HabitatSim.add_object` resolves names with `get_template_handles(name)[0]` -- the
*first substring match*. Keep names non-overlapping (fixed-width suffixes such as
`leather03` / `c03` are safe; a hypothetical `vase_1` + `vase_10` pair is not).

### 4. Sparse graphs / dim renders

- With the 0.1 m distant-agent standoff (Issue 2), one pretraining epoch yields
  ~35–67 graph nodes per object (vs ~200+ when the camera can get to 0.03 m). For
  denser graphs, regenerate the dataset larger (`--target-size 0.2`) so the camera can
  approach closer relative to feature thickness, rather than lowering
  `good_view_distance` back down.
- Habitat's default lighting renders these PBR materials dim. Usable for
  depth/curvature/LTP, but check renders before blaming the data (snippet below, or
  the `scripts/compat3d_test/` renderers). Dim patches also trip the grayscale-`ltp`
  reliability gate (mean intensity < 60 → LTP weight 0 for that observation); the
  `ltp_rgb` / `ltp_hsv` features are not gated.

### 5. Config snapshot tests

Every yaml in `conf/experiment/` is snapshot-tested (`tests/conf/`). A missing
snapshot is auto-created on the first test run; commit it. If you *edit* an
experiment (or anything it composes), tests fail until you regenerate:
`python src/tbp/monty/conf/update_snapshots.py`, then commit the diff.

Adding a constant to `constants/defaults.yaml` changes the resolved config of *every*
experiment and rewrites all snapshots; that is why some configs inline their model
path instead.

## Quick verification snippets

Dataset loads and renders (run from the repo root):

```python
from tbp.monty.simulators.habitat import HabitatSim, SingleSensorAgent
agent = SingleSensorAgent(agent_id="agent", sensor_id="cam", resolution=(64, 64))
with HabitatSim(agents=[agent], data_path="<MONTY_DATA>/compat3d_ltp") as sim:
    sim.add_object(name="ottoman_000_leather00", position=(0.0, 1.5, -0.2))
    depth = sim.observations["agent"]["cam"]["depth"]
    print("visible px:", ((depth > 0.01) & (depth < 1.0)).sum())
```

Pretrained model contains the expected graphs and texture feature:

```python
import torch
sd = torch.load("<output_dir>/pretrained/model.pt", weights_only=False)
graphs = sd["lm_dict"][0]["graph_memory"]
for obj, g in graphs.items():
    for ch, graph in g.items():
        fm = graph.feature_mapping
        print(obj, graph.num_nodes, "nodes;", [k for k in fm if k.startswith("ltp")])
```
