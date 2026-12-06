# blender-scene-tools

Standalone, zero-dependency Python tools for Blender (4.x / 5.x) built for fast EEVEE & Cycles scene production and automated visual QA.

No add-on installation or external Python packages required—drop the `.py` files into your project and run them directly inside Blender or headlessly via CLI.

## What's Included

| Tool | File | What It Does | Render Engines |
| --- | --- | --- | --- |
| **Underwater Kit** | [`underwater_kit.py`](underwater_kit.py) | Procedural underwater FX: camera-aligned volumetric fog, animated 4D Voronoi caustics, rising bubbles, suspended particles, god rays, flickering sun, seabed sand, and camera drift—zero baking, zero fluid sims. | EEVEE & Cycles |
| **ClipGuard** | [`clip_guard.py`](clip_guard.py) | Read-only mesh interpenetration & clipping auditor. Scans any `.blend` without modifying it, catches object-to-object (`I1`), body-vs-cloth (`I2`), and hand self-clipping (`I3`) inside the camera frustum, and exports a JSON report + 256px contact sheet PNG. | Workbench (headless QA) |

---

## 1. Underwater Kit (`underwater_kit.py`)

Turns a dry or static underwater shot into a living submerged scene in one call—no fluid simulations, no particle bakes, and deterministic across render farms.

### Quick Start

```python
import bpy
from mathutils import Vector
import underwater_kit as uw

scene = bpy.context.scene
cam = scene.camera

uw.apply_underwater_kit(
    scene=scene,
    camera=cam,
    frame_start=1,
    frame_end=250,
    caustic_materials=[bpy.data.materials["Sand"], bpy.data.materials["Hull"]],
    center=Vector((0.0, 0.0, 0.0)),
    radius=4.5,
    seabed_z=0.0,
)
```

Or run the included headless demo:

```bash
blender -b --factory-startup --python examples/underwater_demo.py
```

### Modular Building Blocks

Every effect can be used independently:

- `add_camera_fog(scene, camera, frame_start, frame_end, ...)` — Camera-parented Principled Volume box spanning `[near, far]`. Avoids World Volume speckling on foreground characters in EEVEE and automatically hides outside `[frame_start, frame_end]`.
- `add_surface_caustics(materials, ...)` — Injects animated 4D Voronoi caustics (driven by `#frame`) into the Emission channel of upward-facing `Principled BSDF` surfaces. Works in EEVEE without textured lamps.
- `add_caustics_decal(root, center, ...)` — Non-destructive emissive caustics plane hovered just above the seabed.
- `add_caustic_shadow_surface(root, center, ...)` — Camera-invisible animated cutout plane overhead that breaks sunlight into volumetric god rays.
- `add_light_shafts(scene, center, ...)` — Fast, volume-free procedural gradient light shafts.
- `add_rising_bubbles(...)` & `add_suspended_particles(...)` — Seed-deterministic particle emitters pre-warmed before `frame_start` so bubbles and plankton are already visible on frame 1.
- `add_underwater_sun(...)` — Sun light with a Noise F-Curve modifier simulating wave flicker.
- `add_camera_drift(...)` — Subtle floating camera motion layered non-destructively onto existing keyframes.
- `add_seabed_sand(...)` & `add_contact_shadow(...)` — Procedural rippled sand floor with dunes, scattered pebbles, and soft contact shadows.
- `add_local_volume_fog(...)` — Localized noisy Z-gradient volume cube for hero assets in Cycles.

---

## 2. ClipGuard (`clip_guard.py`)

A read-only Blender QA auditor that catches geometry clipping before you waste hours rendering.

### CLI Usage

```bash
blender -b --factory-startup scene.blend --python clip_guard.py -- \
  --json out/clip_report.json \
  --sheet out/clip_sheet.png \
  --step 15
```

Exit code is `0` on `PASS` and `1` on `FAIL` (ready for CI/CD or batch render pipelines).

### Python Module Usage

```python
import bpy
from clip_guard import check_interpenetration, summarize

findings = check_interpenetration(bpy.context.scene, sheet_out="out/sheet.png", step=15)
print(summarize(findings))
```

### Check Codes

- **`I1` — Object-to-object interpenetration:** Tests pairs of visible meshes whose world AABBs overlap inside the active camera frustum. Uses 2-ray parity for closed watertight meshes and a bounded normal test (`<= 1.2 cm`) for open meshes.
- **`I2` — Character body vs. clothing:** Evaluates render-active `MASK` modifiers in rest pose to map covered skin vs. garments on the same armature, then flags covered skin poking out (`>= 2 mm`) or clothing sinking into the body (`>= 2.5 mm`).
- **`I3` — Hand self-clipping:** Detects exposed hand/finger vertices sinking into the character's own clothing or torso/legs/head (`>= 4 mm`).

### Optional Scene Custom Properties

| Target | Custom Property | Purpose |
| --- | --- | --- |
| `Scene` | `clipguard_ignore_pairs` | JSON list of `{"a": "glob_or_name", "b": "glob_or_name", "reason": "..."}` pairs to allow intentionally |
| `Scene` | `shot_plan` | JSON list of `[shot_id, frame_start, frame_end]` (or `{"id", "f0", "f1"}`) to sample start/mid/end of each shot |
| `Object` | `clipguard_ignore` | Set to `1` to exclude helper/FX/scatter meshes (automatically set by `underwater_kit.py`) |
| `Object` | `clipguard_body` | Set to `1` to explicitly tag a character body mesh for `I2`/`I3` checks |

If `shot_plan` is absent, ClipGuard falls back to Blender timeline markers, and finally to uniform `--step` frame sampling.

---

## Requirements

- **Blender 4.0+** (tested with Blender 4.x and 5.x layered actions)
- Bundled Blender Python (`bpy`, `bmesh`, `mathutils`, `numpy`) — no third-party `pip` installs needed.

## License

[MIT](LICENSE)
