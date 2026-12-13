# Stage VLA manual refactor

This project keeps the verified Franka two-cube policy behavior while
separating language, planning, action inference, simulation, vision, recording,
training, and evaluation.

## Runtime flow

```text
instruction
  -> language/DeterministicLanguageProvider
  -> interfaces/TaskPlan
  -> orchestration/TaskPlanner
  -> eight ActionToken values
  -> action/ActionInterface
  -> Franka controller
  -> IsaacLab
```

The language provider is deterministic and local. It is the replacement point
for a future language model; no external language model is required now.

## Commands

Check the eight policies and weights:

```powershell
& "E:\work\IsaacLab\_isaac_sim\python.bat" "E:\stage_vla\project_check.py"
```

Run unit tests:

```powershell
& "E:\work\IsaacLab\_isaac_sim\python.bat" -m unittest discover `
  -s "E:\stage_vla\tests" -v
```

Run the configured stack task with GUI and video:

```powershell
& "E:\work\IsaacLab\_isaac_sim\python.bat" `
  "E:\stage_vla\run_two_cube_stack.py"
```

Use another supported instruction:

```powershell
& "E:\work\IsaacLab\_isaac_sim\python.bat" `
  "E:\stage_vla\run_two_cube_stack.py" `
  --command "STACK(object=cube_2,target=cube_1)"
```

Open only the scene:

```powershell
& "E:\work\IsaacLab\_isaac_sim\python.bat" `
  "E:\stage_vla\open_two_cube_scene.py"
```

## Training data

`train_action.py` accepts a PyTorch file containing:

```python
{
    "observations": float_tensor_with_shape_N_by_D,
    "actions": float_tensor_with_shape_N_by_5,
}
```

Actions are normalized to `[-1, 1]`. New weights are written to the explicit
`--output` path. Existing verified weights are not overwritten unless
`--overwrite` is supplied.

## Current validated scope

- Robot: Franka Panda.
- Task: `cube_2` (red) stacked on `cube_1` (blue).
- Policies: REACH, GRASP, LIFT, TRANSPORT, ALIGN, DESCEND,
  RELEASE_STABILIZE, RETREAT.
- Output: five normalized policy values converted to the IsaacLab seven-value
  Franka command by the controller.
- Vision: optional RGB-D color/depth detector.
- Language: Chinese, English, and stack DSL.

Other robots, arbitrary objects, multi-relation physical execution, and a
learned language model require new sensors, observations, policies, and
validated weights. Their interfaces are present, but they are not claimed as
working physical capabilities.

### Measured grip configuration

For the `cube_2`-on-`cube_1` stack the locked setting is
`STAGE_GRIP_INITIAL_FORCE=1.0`, `STAGE_GRIP_MIN_FORCE=0.5`,
`STAGE_GRIP_MAX_COMP=0.0015`, `STAGE_GRIP_COUPLE=1`, `STAGE_YAW_LIMIT=0.10` with
`--pd-radius 0`:
**98.32%** (2458/2500 episodes, 95% CI 97.82–98.83), zero dropped blocks across
the 2500-episode pool (50 random seeds × 20 episodes plus 3 seeds × 500
episodes). The previous 1.5 N / 1.8 mm setting measured 94.80% over 6 seeds ×
500 episodes. The configuration is pinned in
[`experiments/light_grip/config/baseline_9832.json`](experiments/light_grip/config/baseline_9832.json)
and reproduces as-is with `./run_baseline_9832.sh [SEED] [EPISODES]`. Full record,
sweep scripts and raw per-run JSONs live in
[`experiments/light_grip/`](experiments/light_grip/README.md). What was tried and
did **not** work — with the raw JSON and the failure mechanism for each — is in
[`experiments/failures/`](experiments/failures/README.md).

## Local YCB assets

The complete local YCB bundle is stored under:

```text
E:\stage_vla\assets\Isaac\Props\YCB
```

`simulation.ycb_assets` indexes 21 textured visual objects by their canonical
YCB names. Four objects include vendor-provided physics USD files:
`003_cracker_box`, `004_sugar_box`, `005_tomato_soup_can`, and
`006_mustard_bottle`. The irregular `011_banana` and `051_large_clamp` use
their visual meshes with locally generated convex-decomposition collision
wrappers. The other 15 entries
are marked `visual_only`; they must
receive audited collision and mass data before they are used as rigid bodies.

Verify all 46 copied files, including their SHA-256 hashes:

```powershell
& "E:\work\IsaacLab\_isaac_sim\python.bat" `
  "E:\stage_vla\validate_ycb_assets.py" --validate-usd
```

Look up a physics-ready USD without hard-coding a path:

```python
from simulation import get_ycb_asset

cracker_box_usd = get_ycb_asset("003_cracker_box").simulation_path()
```

The existing eight action networks remain validated only for the original
Franka cube observation format. Copying the YCB models makes the assets locally
available, but does not by itself train a manipulation policy for them.

## Centroid-based object stacking

`run_object_stack.py` does not use the vision module. It reads the object's
center of mass and orientation directly from IsaacLab, computes a reachable
grasp point from the center and the object's local upright axis, and emits the
same five-value action contract used by the Franka controller:

```text
[dx, dy, dz, dyaw, grip] -> Franka differential IK -> seven IsaacLab actions
```

This is a geometry reference policy, not a claim that the cube-trained neural
weights generalize to YCB objects. The original two-cube entry point continues
to use all eight neural policies and their existing weights.

Run any of the six validated physical objects with the graphical interface:

```powershell
& "E:\work\IsaacLab\_isaac_sim\python.bat" `
  "E:\stage_vla\run_object_stack.py" `
  --object tomato_soup_can
```

The accepted object names are `tomato_soup_can`, `sugar_box`, `cracker_box`,
`mustard_bottle`, `banana`, and `large_clamp`. For a faster run without a
window or video:

```powershell
& "E:\work\IsaacLab\_isaac_sim\python.bat" `
  "E:\stage_vla\run_object_stack.py" `
  --object mustard_bottle `
  --headless `
  --no-video
```

The current executable scope is intentionally limited to those six assets.
The other local YCB models are rendering assets only until collision geometry,
mass, grasp width, friction, and placement orientation have been validated.

`--task auto` runs the full eight-step stack chain for stackable objects. For
an irregular object that cannot remain on the 4 cm support cube, such as
`large_clamp`, it runs the validated pick chain `REACH -> GRASP -> LIFT`.
Use `--task move` for `REACH -> GRASP -> LIFT -> TRANSPORT`; the object remains
in the closed gripper and no placement is attempted. The mode can also be
selected explicitly with `--task pick` or `--task stack`.

The additional `carrot` object is generated locally as a tapered orange rigid
body with visual leaves. It is not part of YCB and is validated for `pick` and
`move`, not for stacking on the small support cube.

## Three carrots into a basket

`run_three_carrot_bin.py` creates three procedural carrots and the local Isaac
Lab blue sorting-bin asset. The Franka arm places the carrots into three slots
inside the basket, one at a time, using the full eight-action chain. Success is
reported only when all three carrot centers remain inside the basket bounds.

Run with the graphical interface and record a video:

```powershell
& "E:\work\IsaacLab\_isaac_sim\python.bat" `
  "E:\stage_vla\run_three_carrot_bin.py"
```

Run headless without recording for a faster physics check:

```powershell
& "E:\work\IsaacLab\_isaac_sim\python.bat" `
  "E:\stage_vla\run_three_carrot_bin.py" `
  --headless `
  --no-video
```

The default video and JSON result are written under
`E:\stage_vla\output\three_carrot_bin`.

## Lunar resource competition task (no vision)

`run_lunar_resource_challenge.py` reproduces the executable rules from the
competition guide: a 1.0 m by 0.6 m lunar field, five blue/yellow resource
blocks, and a fixed 0.20 m by 0.20 m red recovery zone.  The basic round
recovers three resources containing both colors; the challenge round uses a
seeded referee-style layout and recovers all five resources.

This first version deliberately does not load a camera or vision model.
Resource localization reads IsaacLab scene state and records
`simulator_ground_truth` in the result report.  Manipulation still uses the
full eight-action chain and raises every payload to a safe transport height
before lateral motion.

Run the challenge round without a window or video:

```powershell
& "E:\work\IsaacLab\_isaac_sim\python.bat" `
  "E:\stage_vla\run_lunar_resource_challenge.py" `
  --round challenge --headless --no-video
```

Run the basic round with the graphical interface and video:

```powershell
& "E:\work\IsaacLab\_isaac_sim\python.bat" `
  "E:\stage_vla\run_lunar_resource_challenge.py" `
  --round basic
```

Reports are written under `output/lunar_resource_challenge/<round>/`.  The
runtime score covers startup, localization, and recovery.  The guide's
separately judged technical-document score is explicitly excluded.

## YOLO cube vision

The frozen V5 segmentation checkpoint is deployed at
`vision/weight/yolo26n_cube_seg_pilot_v2_best.pt`. It recognizes the two
simulator classes `red_cube` and `blue_cube`, which are mapped to the current
task labels `cube_2` and `cube_1`. This legacy checkpoint depends on color and
is retained only for regression checks. It is not the production contour model.

The production `semantic-yolo` path uses RGB for shape, texture, and boundary
information, while RGB-D supplies metric coordinates. Color is not a class:
every color variant of one object type must share the same training label.
Use strong hue, saturation, lighting, and material randomization so the model
cannot treat one color as the definition of a class.

The stricter `contour-yolo` alternative converts depth into a three-channel
edge image, so RGB color never reaches the model. It requires a checkpoint
trained on the same depth-contour representation. The old RGB checkpoint
cannot be reused for either production path.

Production classes describe object identity, never color. For example, red,
blue, and green cubes are all annotated as `cube`; differently colored carrots
are all `carrot`; both baskets are `basket`. Instance segmentation returns
separate masks such as `cube_1` and `cube_2` while both detections retain the
same semantic class `cube`.

Install the optional runtime dependency with the Isaac Sim Python environment:

```powershell
& "E:\work\IsaacLab\_isaac_sim\python.bat" -m pip install `
  -r "E:\stage_vla\requirements-vision.txt"
```

Check one RGB-D frame without moving the robot:

```powershell
& "E:\work\IsaacLab\_isaac_sim\python.bat" `
  "E:\stage_vla\check_vision.py" `
  --backend legacy-yolo-color --headless
```

Run the two-cube task with YOLO observations:

```powershell
& "E:\work\IsaacLab\_isaac_sim\python.bat" `
  "E:\stage_vla\run_two_cube_stack.py" `
  --use-vision --vision-backend legacy-yolo-color
```

After an RGB semantic checkpoint is trained, use it explicitly:

```powershell
& "E:\work\IsaacLab\_isaac_sim\python.bat" `
  "E:\stage_vla\run_two_cube_stack.py" `
  --use-vision --vision-backend semantic-yolo `
  --yolo-checkpoint "E:\path\to\semantic_best.pt"
```

For a depth-contour checkpoint, select the contour backend:

```powershell
& "E:\work\IsaacLab\_isaac_sim\python.bat" `
  "E:\stage_vla\run_two_cube_stack.py" `
  --use-vision --vision-backend contour-yolo `
  --yolo-checkpoint "E:\path\to\contour_best.pt"
```

## Semantic YOLO training

The training entry point is `train_vision.py`. Its default mode only validates
the dataset and prints a summary; it cannot start training unless `--train` is
provided explicitly. The default model is `yolo26n-seg.pt` and the task is
instance segmentation.

Place generated images and YOLO polygon labels under:

```text
datasets/semantic_objects/
  images/train/
  images/val/
  images/test/
  labels/train/
  labels/val/
  labels/test/
```

Use the semantic classes in `config/vision/semantic_objects.yaml`. All color
and material variants of an object share one class. For example, every cube is
class `cube`; names such as `red_cube` and `blue_cube` are rejected by the
preflight check.

Validate the dataset without loading a model or starting training:

```powershell
& "E:\work\IsaacLab\_isaac_sim\python.bat" `
  "E:\stage_vla\train_vision.py"
```

Training can later be started deliberately with:

```powershell
& "E:\work\IsaacLab\_isaac_sim\python.bat" `
  "E:\stage_vla\train_vision.py" `
  --train --device 0 --epochs 100 --batch-size 16
```

Color, lighting, geometry, mosaic, mixup, and copy-paste augmentation are set
in `vision/training/semantic_yolo.py`. Simulator dataset generation should
also randomize color, material, lighting, pose, scale, and occlusion.

