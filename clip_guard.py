# -*- coding: utf-8 -*-
"""clip_guard.py — Read-only mesh interpenetration & clipping auditor for Blender (I1 / I2 / I3).

Inspects any `.blend` file without modifying or saving it, detecting visible mesh clipping
inside the active camera frustum and optionally rendering a 256px contact sheet of the worst hits.

Module usage:
    from clip_guard import check_interpenetration, summarize
    findings = check_interpenetration(bpy.context.scene, sheet_out=None)
    summary = summarize(findings)

CLI usage (read-only, never saves the .blend):
    blender -b --factory-startup scene.blend --python clip_guard.py -- [--json report.json] [--sheet sheet.png] [--step 15]

Check codes:
    I1 — Object-to-object interpenetration between two distinct visible meshes inside the
         active camera frustum (ray-parity for closed meshes; normal test <= 1.2 cm for open meshes).
    I2 — Character body (with render-active MASK modifiers) vs. clothing/footwear/headwear on
         the same rig: rest-covered skin poking through cloth, or cloth sinking into the body.
    I3 — Hand/finger meshes (exposed at rest) clipping into the character's own clothing or body.

Scene configuration (optional custom properties):
    scene["clipguard_ignore_pairs"] = JSON list of {"a": "name_or_glob", "b": "name_or_glob", "reason": "..."}
    scene["shot_plan"]              = JSON list of [shot_id, frame_start, frame_end] or {"id", "f0", "f1"}
    obj["clipguard_ignore"]         = 1  (skip scatter/FX/helper meshes)
    obj["clipguard_body"]           = 1  (explicitly mark a character body mesh)
"""

import argparse
import fnmatch
import json
import math
import os
import sys
import tempfile
import time

import bmesh
import bpy
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

# ---------------- Thresholds ----------------
I1_MIN_DEPTH_M = 0.004       # 4 mm: avoids false positives on normal contact (tire/ground, hand/prop)
I1_OPEN_MAX_M = 0.012        # 1.2 cm: max penetration window for open (non-watertight) meshes
I1_MIN_VERTS = 2             # minimum vertices to confirm a real interpenetration

I2_SKIN_OUT_MIN_M = 0.002    # 2 mm of rest-covered skin poking outside clothing
I2_CLOTH_IN_MIN_M = 0.0025   # 2.5 mm of clothing sinking into the body
I2_REST_REACH_M = 0.040      # 4 cm along rest normal defines skin covered by clothing
I2_MAX_DIST_M = 0.025        # 2.5 cm search window for cloth-into-body pairing
I2_MIN_VERTS = 2

I3_MIN_DEPTH_M = 0.004       # 4 mm of hand/fingers clipping into own clothing or body
I3_MAX_DIST_M = 0.035        # 3.5 cm search window for hand self-clipping
I3_MIN_VERTS = 3             # avoids 1-2 vertex noise at the wrist boundary

MAX_TEST_VERTS = 6000        # vertex cap per AABB overlap direction (keeps runtime fast)
MAX_CAM_DIST_M = 55.0        # beyond 55 m from camera, 1 cm projects to < 0.2 px
TILE_PX = 256
MAX_SHEET_TILES = 24         # up to 24 worst distinct findings on the PNG contact sheet

# Semantic filters (English naming conventions)
_ENV_PREFIXES = (
    "ground", "floor", "road", "street", "terrain", "landscape", "seabed",
    "tree", "wall", "grass", "bush", "foliage", "branch", "leaf", "leaves",
    "stump", "trunk", "rock", "stone", "fence", "pole", "house", "barn",
    "bg_", "env_", "backdrop",
)
_GROUND_PREFIXES = ("ground", "floor", "road", "street", "terrain", "landscape", "seabed")
_VEG_PREFIXES = ("tree", "wall", "grass", "bush", "foliage", "branch", "leaf", "leaves", "stump", "trunk", "rock", "stone", "env_")
_EFFECT_KEYS = ("smoke", "fog", "mist", "dust", "spark", "flash", "debris", "caustic", "bubble", "particle", "shaft")
_FACIAL_KEYS = ("eye", "eyes", "teeth", "tooth", "tongue", "mouth", "eyebrow", "brow", "eyelash", "lash", "scalp", "cornea", "sclera")
_CLOTH_KEYS = ("cloth", "shirt", "pants", "trouser", "shoe", "boot", "hat", "cap", "coat", "jacket", "dress", "skirt", "suit", "belt", "vest", "hoodie", "glove", "sock", "garment", "outfit")

# Embedded 5x7 bitmap font (zero external dependencies)
_FONT5X7 = {
    "A": ("01110", "10001", "10001", "11111", "10001", "10001", "10001"),
    "B": ("11110", "10001", "10001", "11110", "10001", "10001", "11110"),
    "C": ("01111", "10000", "10000", "10000", "10000", "10000", "01111"),
    "D": ("11110", "10001", "10001", "10001", "10001", "10001", "11110"),
    "E": ("11111", "10000", "10000", "11110", "10000", "10000", "11111"),
    "F": ("11111", "10000", "10000", "11110", "10000", "10000", "10000"),
    "G": ("01111", "10000", "10000", "10111", "10001", "10001", "01111"),
    "H": ("10001", "10001", "10001", "11111", "10001", "10001", "10001"),
    "I": ("11111", "00100", "00100", "00100", "00100", "00100", "11111"),
    "J": ("00111", "00010", "00010", "00010", "10010", "10010", "01100"),
    "K": ("10001", "10010", "10100", "11000", "10100", "10010", "10001"),
    "L": ("10000", "10000", "10000", "10000", "10000", "10000", "11111"),
    "M": ("10001", "11011", "10101", "10101", "10001", "10001", "10001"),
    "N": ("10001", "11001", "10101", "10011", "10001", "10001", "10001"),
    "O": ("01110", "10001", "10001", "10001", "10001", "10001", "01110"),
    "P": ("11110", "10001", "10001", "11110", "10000", "10000", "10000"),
    "Q": ("01110", "10001", "10001", "10001", "10101", "10010", "01101"),
    "R": ("11110", "10001", "10001", "11110", "10100", "10010", "10001"),
    "S": ("01111", "10000", "10000", "01110", "00001", "00001", "11110"),
    "T": ("11111", "00100", "00100", "00100", "00100", "00100", "00100"),
    "U": ("10001", "10001", "10001", "10001", "10001", "10001", "01110"),
    "V": ("10001", "10001", "10001", "10001", "10001", "01010", "00100"),
    "W": ("10001", "10001", "10001", "10101", "10101", "11011", "10001"),
    "X": ("10001", "10001", "01010", "00100", "01010", "10001", "10001"),
    "Y": ("10001", "10001", "01010", "00100", "00100", "00100", "00100"),
    "Z": ("11111", "00001", "00010", "00100", "01000", "10000", "11111"),
    "0": ("01110", "10011", "10101", "10101", "11001", "10001", "01110"),
    "1": ("00100", "01100", "00100", "00100", "00100", "00100", "01110"),
    "2": ("01110", "10001", "00001", "00110", "01000", "10000", "11111"),
    "3": ("11110", "00001", "00001", "01110", "00001", "00001", "11110"),
    "4": ("00010", "00110", "01010", "10010", "11111", "00010", "00010"),
    "5": ("11111", "10000", "11110", "00001", "00001", "10001", "01110"),
    "6": ("01110", "10000", "11110", "10001", "10001", "10001", "01110"),
    "7": ("11111", "00001", "00010", "00100", "01000", "01000", "01000"),
    "8": ("01110", "10001", "10001", "01110", "10001", "10001", "01110"),
    "9": ("01110", "10001", "10001", "01111", "00001", "00001", "01110"),
    " ": ("00000", "00000", "00000", "00000", "00000", "00000", "00000"),
    "-": ("00000", "00000", "00000", "11111", "00000", "00000", "00000"),
    "_": ("00000", "00000", "00000", "00000", "00000", "00000", "11111"),
    ".": ("00000", "00000", "00000", "00000", "00000", "01100", "01100"),
    ":": ("00000", "01100", "01100", "00000", "01100", "01100", "00000"),
    "/": ("00001", "00010", "00100", "00100", "01000", "10000", "00000"),
    "|": ("00100", "00100", "00100", "00100", "00100", "00100", "00100"),
    "+": ("00000", "00100", "00100", "11111", "00100", "00100", "00000"),
}


def _get_armature(obj):
    for m in obj.modifiers:
        if m.type == "ARMATURE" and m.object is not None:
            return m.object
    if obj.parent and obj.parent.type == "ARMATURE":
        return obj.parent
    return None


_DEFORM_MODS = {
    "ARMATURE", "SHRINKWRAP", "CLOTH", "SOFT_BODY", "LATTICE", "DISPLACE",
    "CURVE", "SIMPLE_DEFORM", "SURFACE_DEFORM", "MESH_DEFORM", "CAST", "WAVE",
    "HOOK", "NODES", "MASK", "BOOLEAN", "BUILD", "EXPLODE", "FLUID", "OCEAN",
    "WARP", "LAPLACIANDEFORM", "CORRECTIVE_SMOOTH", "SMOOTH", "LAPLACIANSMOOTH",
}


def _is_deforming(obj) -> bool:
    if obj.data and getattr(obj.data, "shape_keys", None):
        return True
    return any(m.type in _DEFORM_MODS for m in obj.modifiers)


def _is_effect_or_scatter(obj) -> bool:
    if obj.get("clipguard_ignore"):
        return True
    low = obj.name.lower()
    if any(k in low for k in _EFFECT_KEYS):
        return True
    if len(obj.data.polygons) == 0:
        return True
    mats = [s.material for s in obj.material_slots if s.material is not None]
    if mats and all(
        getattr(m, "node_tree", None) is not None
        and any(n.type == "VOLUME_PRINCIPLED" for n in m.node_tree.nodes)
        and not any(n.type == "BSDF_PRINCIPLED" for n in m.node_tree.nodes)
        for m in mats
    ):
        return True
    return False


def _asset_group_root(obj):
    """Return the root empty name for a static multi-part asset (skips internal sub-parts).
    Returns None for rigged meshes under an Armature (handled separately by I1/I2)."""
    if _get_armature(obj) is not None:
        return None
    cur = obj
    best = None
    while cur.parent is not None:
        p = cur.parent
        pname = p.name
        if p.type == "ARMATURE" or pname.startswith("ROOT_"):
            break
        best = pname
        cur = p
    return best


def _is_env(name: str) -> bool:
    low = name.lower()
    return any(low.startswith(p) for p in _ENV_PREFIXES)


def _is_ground(name: str) -> bool:
    low = name.lower()
    return any(low.startswith(p) for p in _GROUND_PREFIXES)


def _is_veg(name: str) -> bool:
    low = name.lower()
    return any(low.startswith(p) for p in _VEG_PREFIXES)


def _is_facial(name: str) -> bool:
    low = name.lower()
    return any(k in low for k in _FACIAL_KEYS)


def _is_cloth(name: str) -> bool:
    low = name.lower()
    return any(k in low for k in _CLOTH_KEYS)


def _is_body(obj) -> bool:
    if obj.get("clipguard_body"):
        return True
    low = obj.name.lower()
    return "body" in low or "skin" in low


def _parse_exceptions(scene) -> list:
    raw = scene.get("clipguard_ignore_pairs")
    if not raw:
        return []
    try:
        data = json.loads(raw) if isinstance(raw, str) else list(raw)
    except Exception:
        return []
    out = []
    for item in data:
        if isinstance(item, dict) and "a" in item and "b" in item:
            out.append((str(item["a"]), str(item["b"])))
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            out.append((str(item[0]), str(item[1])))
    return out


def _matches_exc(na: str, nb: str, exceptions: list) -> bool:
    for pa, pb in exceptions:
        if (fnmatch.fnmatchcase(na, pa) and fnmatch.fnmatchcase(nb, pb)) or (
            fnmatch.fnmatchcase(na, pb) and fnmatch.fnmatchcase(nb, pa)
        ):
            return True
    return False


_TRANSFORM_PATHS = {
    "location",
    "rotation_euler",
    "rotation_quaternion",
    "rotation_axis_angle",
    "scale",
}


def _iter_action_fcurves(act):
    if hasattr(act, "layers"):
        for lay in act.layers:
            for st in getattr(lay, "strips", ()):
                for cb in getattr(st, "channelbags", ()):
                    for fc in getattr(cb, "fcurves", ()):
                        yield fc
    elif hasattr(act, "fcurves"):
        for fc in act.fcurves:
            yield fc


def _has_independent_anim(obj) -> bool:
    """Return True only if the object has a transform F-Curve that actually changes over time."""
    ad = obj.animation_data
    if not ad or not ad.action:
        return False
    for fc in _iter_action_fcurves(ad.action):
        if fc.data_path not in _TRANSFORM_PATHS:
            continue
        kps = getattr(fc, "keyframe_points", ())
        if len(kps) < 2:
            continue
        ys = [kp.co[1] for kp in kps]
        if max(ys) - min(ys) > 1e-4:
            return True
    return False


def _plan_frames(scene, step: int = 15) -> list:
    """Return a list of (frame, shot_id) sampling start/middle/end of each shot span."""
    spans = []
    sp_raw = scene.get("shot_plan")
    if sp_raw:
        try:
            sp = json.loads(sp_raw) if isinstance(sp_raw, str) else list(sp_raw)
            for row in sp:
                if isinstance(row, (list, tuple)) and len(row) >= 3:
                    spans.append((str(row[0]), int(row[1]), int(row[2])))
                elif isinstance(row, dict) and "f0" in row and "f1" in row:
                    spans.append((str(row.get("id", "shot")), int(row["f0"]), int(row["f1"])))
        except Exception:
            spans = []

    if not spans and scene.timeline_markers:
        mks = sorted(scene.timeline_markers, key=lambda m: m.frame)
        for i, m in enumerate(mks):
            f0 = int(m.frame)
            f1 = int(mks[i + 1].frame) - 1 if i + 1 < len(mks) else int(scene.frame_end)
            if f1 >= f0:
                spans.append((m.name, f0, f1))

    out = []
    seen = set()
    if spans:
        for pid, f0, f1 in spans:
            mid = (f0 + f1) // 2
            for f in (f0, mid, f1):
                if f not in seen and scene.frame_start <= f <= scene.frame_end:
                    seen.add(f)
                    out.append((f, pid))
    else:
        for f in range(int(scene.frame_start), int(scene.frame_end) + 1, max(1, int(step))):
            out.append((f, f"f{f}"))
        if int(scene.frame_end) not in {x[0] for x in out}:
            out.append((int(scene.frame_end), f"f{scene.frame_end}"))
    return out


def _world_aabb_and_frustum(scene, cam, obj):
    """Compute world-space AABB from bound_box corners and test intersection with active camera frustum."""
    mw = obj.matrix_world
    corners = [mw @ Vector(c) for c in obj.bound_box]
    xs = [c.x for c in corners]
    ys = [c.y for c in corners]
    zs = [c.z for c in corners]
    mn = np.array([min(xs), min(ys), min(zs)], dtype=np.float64)
    mx = np.array([max(xs), max(ys), max(zs)], dtype=np.float64)
    if np.all((mx - mn) < 1e-6):
        return False, mn, mx
    if cam is None:
        return True, mn, mx

    cp = cam.matrix_world.translation
    if mn[0] <= cp.x <= mx[0] and mn[1] <= cp.y <= mx[1] and mn[2] <= cp.z <= mx[2]:
        return True, mn, mx

    ndcs = [world_to_camera_view(scene, cam, c) for c in corners]
    if all(p.z <= 0.0 for p in ndcs):
        return False, mn, mx
    front = [p for p in ndcs if p.z > 0.0]
    if len(front) == len(ndcs):
        if min(p.z for p in front) > MAX_CAM_DIST_M:
            return False, mn, mx
        ux0, ux1 = min(p.x for p in front), max(p.x for p in front)
        uy0, uy1 = min(p.y for p in front), max(p.y for p in front)
        if ux1 < -0.05 or ux0 > 1.05 or uy1 < -0.05 or uy0 > 1.05:
            return False, mn, mx
        if (ux1 - ux0) < 0.004 and (uy1 - uy0) < 0.004:
            return False, mn, mx
    return True, mn, mx


def _aabb_overlap(mn1, mx1, mn2, mx2, pad: float = 0.005) -> bool:
    return bool(
        (mn1[0] - pad <= mx2[0] and mx1[0] + pad >= mn2[0])
        and (mn1[1] - pad <= mx2[1] and mx1[1] + pad >= mn2[1])
        and (mn1[2] - pad <= mx2[2] and mx1[2] + pad >= mn2[2])
    )


def _uniform_scale(mw: Matrix):
    """If `mw` is a rigid transform + positive uniform scale (no shear), return `scale > 0`; else None."""
    m3 = mw.to_3x3()
    if m3.determinant() <= 1e-12:
        return None
    c0, c1, c2 = m3.col[0], m3.col[1], m3.col[2]
    s0, s1, s2 = c0.length, c1.length, c2.length
    if s0 < 1e-6:
        return None
    if abs(s1 - s0) / s0 > 1e-3 or abs(s2 - s0) / s0 > 1e-3:
        return None
    if (
        abs(c0.dot(c1)) / (s0 * s1) > 1e-3
        or abs(c0.dot(c2)) / (s0 * s2) > 1e-3
        or abs(c1.dot(c2)) / (s1 * s2) > 1e-3
    ):
        return None
    return (s0 + s1 + s2) / 3.0


def _mesh_topology_flags(me, need_interior: bool):
    """Calcula `is_closed` (e, se `need_interior`, `poly_interior` e `vert_interior`) via NumPy vetorizado."""
    n_v = len(me.vertices)
    n_e = len(me.edges)
    n_l = len(me.loops)
    n_p = len(me.polygons)
    if n_e == 0 or n_l == 0 or n_p == 0:
        return False, None, None
    loop_edges = np.empty(n_l, dtype=np.int32)
    me.loops.foreach_get("edge_index", loop_edges)
    edge_counts = np.bincount(loop_edges, minlength=n_e)
    boundary_edge_mask = edge_counts < 2
    is_closed = bool(not np.any(boundary_edge_mask))
    if not need_interior:
        return is_closed, None, None

    vert_interior = np.ones(n_v, dtype=bool)
    if not is_closed:
        edge_verts = np.empty(n_e * 2, dtype=np.int32)
        me.edges.foreach_get("vertices", edge_verts)
        b_verts = edge_verts.reshape((n_e, 2))[boundary_edge_mask].ravel()
        vert_interior[b_verts] = False

    loop_verts = np.empty(n_l, dtype=np.int32)
    me.loops.foreach_get("vertex_index", loop_verts)
    poly_starts = np.empty(n_p, dtype=np.int32)
    me.polygons.foreach_get("loop_start", poly_starts)
    if n_p == 1 or bool(np.all(poly_starts[1:] > poly_starts[:-1])):
        poly_interior = np.logical_and.reduceat(vert_interior[loop_verts], poly_starts)
    else:
        poly_totals = np.empty(n_p, dtype=np.int32)
        me.polygons.foreach_get("loop_total", poly_totals)
        poly_interior = np.array(
            [bool(np.all(vert_interior[loop_verts[s : s + t]])) for s, t in zip(poly_starts, poly_totals)],
            dtype=bool,
        )
    return is_closed, poly_interior, vert_interior


def _eval_object_geom(obj, depsgraph, mn_w, mx_w, need_interior: bool, static_cache: dict, is_deforming: bool):
    """Evaluate mesh geometry + C-level BVH (`BVHTree.FromObject` / `FromBMesh`).
    Reuses `verts_local`, topology flags, and local BVH across frames for static meshes."""
    oe = obj.evaluated_get(depsgraph)
    mw = oe.matrix_world.copy()
    mw_np = np.array(mw, dtype=np.float64)
    mw_inv = mw.inverted()
    mw_inv_np = np.array(mw_inv, dtype=np.float64)
    u_scale = _uniform_scale(mw)

    cached = None if is_deforming else static_cache.get(obj.name)
    if cached is not None and (not need_interior or cached["poly_interior"] is not None):
        verts_local = cached["verts_local"]
        normals_local = cached.get("normals_local")
        is_closed = cached["is_closed"]
        poly_interior = cached["poly_interior"]
        vert_interior = cached["vert_interior"]
        bvh_local = cached["bvh_local"]
        bvh_world = cached["bvh_world"] if cached.get("bvh_world_mw") == mw else None
    else:
        me = oe.to_mesh()
        n_v = len(me.vertices)
        if n_v == 0 or len(me.polygons) == 0:
            oe.to_mesh_clear()
            return None
        verts_local = np.empty(n_v * 3, dtype=np.float64)
        me.vertices.foreach_get("co", verts_local)
        verts_local = verts_local.reshape((n_v, 3))
        normals_local = None
        if need_interior:
            normals_local = np.empty(n_v * 3, dtype=np.float64)
            me.vertices.foreach_get("normal", normals_local)
            normals_local = normals_local.reshape((n_v, 3))
        is_closed, poly_interior, vert_interior = _mesh_topology_flags(me, need_interior)
        bvh_local = None
        bvh_world = None
        if u_scale is not None:
            bvh_local = BVHTree.FromObject(oe, depsgraph)
        else:
            bm = bmesh.new()
            bm.from_mesh(me)
            bm.transform(mw)
            if mw.determinant() < 0.0:
                bmesh.ops.reverse_faces(bm, faces=bm.faces)
            bvh_world = BVHTree.FromBMesh(bm)
            bm.free()
        oe.to_mesh_clear()
        if not is_deforming:
            static_cache[obj.name] = {
                "verts_local": verts_local,
                "normals_local": normals_local,
                "is_closed": is_closed,
                "poly_interior": poly_interior,
                "vert_interior": vert_interior,
                "bvh_local": bvh_local,
                "bvh_world": bvh_world,
                "bvh_world_mw": mw.copy() if bvh_world is not None else None,
            }

    if u_scale is not None:
        if bvh_local is None:
            bvh_local = BVHTree.FromObject(oe, depsgraph)
            if not is_deforming and obj.name in static_cache:
                static_cache[obj.name]["bvh_local"] = bvh_local
        bvh = bvh_local
        bvh_in_local = True
        rot_mat = mw.to_3x3() * (1.0 / u_scale)
    else:
        if bvh_world is None:
            me = oe.to_mesh()
            bm = bmesh.new()
            bm.from_mesh(me)
            bm.transform(mw)
            if mw.determinant() < 0.0:
                bmesh.ops.reverse_faces(bm, faces=bm.faces)
            bvh_world = BVHTree.FromBMesh(bm)
            bm.free()
            oe.to_mesh_clear()
            if not is_deforming and obj.name in static_cache:
                static_cache[obj.name]["bvh_world"] = bvh_world
                static_cache[obj.name]["bvh_world_mw"] = mw.copy()
        bvh = bvh_world
        bvh_in_local = False
        u_scale = 1.0
        rot_mat = Matrix.Identity(3)

    return {
        "verts_local": verts_local,
        "normals_local": normals_local,
        "mw": mw,
        "mw_np": mw_np,
        "mw_inv": mw_inv,
        "mw_inv_np": mw_inv_np,
        "rot_mat": rot_mat,
        "u_scale": u_scale,
        "bvh": bvh,
        "bvh_in_local": bvh_in_local,
        "is_closed": is_closed,
        "poly_interior": poly_interior,
        "vert_interior": vert_interior,
        "mn": mn_w,
        "mx": mx_w,
    }


def _slice_world_verts_in_box(g, box_mn, box_mx, only_interior: bool = False):
    """Slice vertices of `g` inside world-space box `[box_mn, box_mx]` without transforming the full mesh."""
    xs = (box_mn[0], box_mx[0])
    ys = (box_mn[1], box_mx[1])
    zs = (box_mn[2], box_mx[2])
    corners = np.array([[x, y, z] for x in xs for y in ys for z in zs], dtype=np.float64)
    inv_np = g["mw_inv_np"]
    c_loc = corners @ inv_np[:3, :3].T + inv_np[:3, 3]
    l_mn = c_loc.min(axis=0)
    l_mx = c_loc.max(axis=0)

    vl = g["verts_local"]
    mask = (
        (vl[:, 0] >= l_mn[0]) & (vl[:, 0] <= l_mx[0])
        & (vl[:, 1] >= l_mn[1]) & (vl[:, 1] <= l_mx[1])
        & (vl[:, 2] >= l_mn[2]) & (vl[:, 2] <= l_mx[2])
    )
    if only_interior and g["vert_interior"] is not None:
        mask = mask & g["vert_interior"]
    cand_loc = vl[mask]
    if len(cand_loc) == 0:
        return np.empty((0, 3), dtype=np.float64)
    if len(cand_loc) > MAX_TEST_VERTS * 2:
        step = max(1, len(cand_loc) // (MAX_TEST_VERTS * 2))
        cand_loc = cand_loc[::step]
    mw_np = g["mw_np"]
    cand_w = cand_loc @ mw_np[:3, :3].T + mw_np[:3, 3]
    wmask = (
        (cand_w[:, 0] >= box_mn[0]) & (cand_w[:, 0] <= box_mx[0])
        & (cand_w[:, 1] >= box_mn[1]) & (cand_w[:, 1] <= box_mx[1])
        & (cand_w[:, 2] >= box_mn[2]) & (cand_w[:, 2] <= box_mx[2])
    )
    cand_w = cand_w[wmask]
    if len(cand_w) > MAX_TEST_VERTS:
        step = max(1, len(cand_w) // MAX_TEST_VERTS)
        cand_w = cand_w[::step]
    return cand_w


_RAY_DIRS = (
    Vector((1.0, 0.13, 0.07)).normalized(),
    Vector((-0.09, 1.0, 0.11)).normalized(),
)


def _is_inside_target(dst, pt_w: Vector, min_depth: float, open_max: float) -> tuple:
    """Test whether world point `pt_w` is inside `dst`: 2-ray parity for closed meshes; normal <= open_max for open."""
    bvh = dst["bvh"]
    in_local = dst["bvh_in_local"]
    sc = dst["u_scale"]
    pt_q = (dst["mw_inv"] @ pt_w) if in_local else pt_w
    loc, nrm, _idx, dist = bvh.find_nearest(pt_q)
    if loc is None:
        return False, 0.0
    dist_w = dist * sc
    if dist_w <= min_depth:
        return False, 0.0
    if dst["is_closed"]:
        eps = 1e-4 / sc
        max_d = 60.0 / sc
        votes = 0
        for dvec in _RAY_DIRS:
            hits = 0
            cur = pt_q.copy()
            for _ in range(16):
                hloc, _hn, _hi, _hd = bvh.ray_cast(cur, dvec, max_d)
                if hloc is None:
                    break
                hits += 1
                cur = hloc + dvec * eps
            if hits % 2 == 1:
                votes += 1
        return (True, dist_w) if votes == 2 else (False, 0.0)
    if dist_w <= open_max and ((pt_q - loc).dot(nrm) * sc) < -min_depth:
        return True, dist_w
    return False, 0.0


def _check_i1_pair(ga, gb):
    """Check I1 interpenetration (A into B and B into A) within the overlapping AABB.
    Returns (n_verts, max_depth_m, worst_point_vec) or (0, 0.0, None)."""
    inter_mn = np.maximum(ga["mn"], gb["mn"]) - 0.015
    inter_mx = np.minimum(ga["mx"], gb["mx"]) + 0.015
    if np.any(inter_mn > inter_mx):
        return 0, 0.0, None

    best_n = 0
    best_depth = 0.0
    best_pt = None

    for src, dst in ((ga, gb), (gb, ga)):
        cand = _slice_world_verts_in_box(src, inter_mn, inter_mx, only_interior=False)
        if len(cand) == 0:
            continue
        n_in = 0
        d_max = 0.0
        p_max = None
        for row in cand:
            pt = Vector((float(row[0]), float(row[1]), float(row[2])))
            ins, dep = _is_inside_target(dst, pt, I1_MIN_DEPTH_M, I1_OPEN_MAX_M)
            if ins:
                n_in += 1
                if dep > d_max:
                    d_max = dep
                    p_max = pt
        if n_in >= I1_MIN_VERTS and (d_max > best_depth or (d_max == best_depth and n_in > best_n)):
            best_n = n_in
            best_depth = d_max
            best_pt = p_max

    return best_n, best_depth, best_pt


def _classify_bone_region(bname: str) -> str:
    """Classify the dominant bone into an anatomical region (hand / leg / arm / head / torso)."""
    low = bname.lower()
    if any(k in low for k in ("hand", "wrist", "finger", "thumb", "index", "middle", "ring", "pinky", "metacarp", "carpal", "palm")):
        return "hand"
    if any(k in low for k in ("thigh", "shin", "calf", "leg", "knee", "foot", "toe", "ankle", "upleg", "lowleg", "heel")):
        return "leg"
    if any(k in low for k in ("arm", "shoulder", "clavicle", "forearm", "elbow")):
        return "arm"
    if any(k in low for k in ("head", "neck", "jaw", "face", "skull", "eye", "ear", "tongue", "chin", "nose")):
        return "head"
    return "torso"


def _build_rest_body_info(obody, ocloth_list: list):
    """In REST pose (without saving the .blend) with render-active MASK modifiers:
    1) Map each evaluated body vertex/polygon to its dominant bone region;
    2) Mark body vertices covered by each garment (ray along +normal < 4 cm).
    Evaluated vertex order with MASK is invariant between rest and posed frames."""
    rigs = []
    for o in [obody] + list(ocloth_list):
        arm = _get_armature(o)
        if arm is not None and arm not in rigs:
            rigs.append(arm)
    saved_pp = {r: r.data.pose_position for r in rigs}
    for r in rigs:
        r.data.pose_position = "REST"
    try:
        bpy.context.view_layer.update()
        dg = bpy.context.evaluated_depsgraph_get()
        oeb = obody.evaluated_get(dg)
        meb = oeb.to_mesh()
        n_v = len(meb.vertices)
        if n_v == 0:
            oeb.to_mesh_clear()
            return None

        arm_b = _get_armature(obody)
        bone_set = set(arm_b.data.bones.keys()) if arm_b is not None else set()
        vg_to_reg = {vg.index: _classify_bone_region(vg.name) for vg in obody.vertex_groups if vg.name in bone_set}

        regions = ["tronco"] * n_v
        for v in meb.vertices:
            best_w = -1.0
            best_r = "tronco"
            for g in v.groups:
                if g.group in vg_to_reg and g.weight > best_w:
                    best_w = g.weight
                    best_r = vg_to_reg[g.group]
            regions[v.index] = best_r

        poly_regions = [regions[p.vertices[0]] if len(p.vertices) else "tronco" for p in meb.polygons]
        non_hand_polys = [
            tuple(p.vertices)
            for p in meb.polygons
            if all(regions[vi] not in ("hand", "arm") for vi in p.vertices)
        ]

        wb = oeb.matrix_world
        rb = wb.to_3x3()
        pts_r = [wb @ v.co for v in meb.vertices]
        nrms_r = [(rb @ v.normal).normalized() for v in meb.vertices]

        covered_by = {}
        covered_any = np.zeros(n_v, dtype=bool)
        for oc in ocloth_list:
            oec = oc.evaluated_get(dg)
            mec = oec.to_mesh()
            cov = np.zeros(n_v, dtype=bool)
            if len(mec.vertices) > 0 and len(mec.polygons) > 0:
                bm = bmesh.new()
                bm.from_mesh(mec)
                bm.transform(oec.matrix_world)
                bvh_c = BVHTree.FromBMesh(bm)
                bm.free()
                for i in range(n_v):
                    p0 = pts_r[i]
                    n0 = nrms_r[i]
                    if bvh_c.ray_cast(p0 + n0 * 0.001, n0, I2_REST_REACH_M)[0] is not None:
                        cov[i] = True
            oec.to_mesh_clear()
            covered_by[oc.name] = cov
            covered_any |= cov

        oeb.to_mesh_clear()
        return {
            "n_verts": n_v,
            "regions": regions,
            "poly_regions": poly_regions,
            "non_hand_polys": non_hand_polys,
            "hand_idx": [i for i, r in enumerate(regions) if r == "hand"],
            "covered_by": covered_by,
            "covered_any": covered_any,
        }
    finally:
        for r, pp in saved_pp.items():
            r.data.pose_position = pp
        bpy.context.view_layer.update()


def _check_i2_i3_pair(g_body, g_cloth, rest_info, cloth_name: str) -> list:
    """Check I2 (rest-covered skin poking through clothing; clothing sinking into body) and
    I3 (rest-exposed hand/fingers clipping into own clothing), grouped by dominant bone region.
    Returns a list of tuples: (code, n_verts, depth_m, pt_vec, region, reason)."""
    if rest_info is None:
        return []
    vb_loc = g_body["verts_local"]
    nb_loc = g_body["normals_local"]
    if len(vb_loc) != rest_info["n_verts"] or nb_loc is None:
        return []

    inter_mn = np.maximum(g_body["mn"], g_cloth["mn"]) - max(I2_REST_REACH_M, I3_MAX_DIST_M)
    inter_mx = np.minimum(g_body["mx"], g_cloth["mx"]) + max(I2_REST_REACH_M, I3_MAX_DIST_M)
    if np.any(inter_mn > inter_mx):
        return []

    mw_b = g_body["mw_np"]
    rot_b = np.array(g_body["mw"].to_3x3(), dtype=np.float64)
    vb_w = vb_loc @ mw_b[:3, :3].T + mw_b[:3, 3]
    nb_w = nb_loc @ rot_b.T
    nb_len = np.linalg.norm(nb_w, axis=1, keepdims=True)
    nb_len[nb_len < 1e-12] = 1.0
    nb_w = nb_w / nb_len

    covered_c = rest_info["covered_by"].get(cloth_name)
    if covered_c is None:
        covered_c = np.zeros(rest_info["n_verts"], dtype=bool)
    covered_any = rest_info["covered_any"]
    regions = rest_info["regions"]

    in_box = (
        (vb_w[:, 0] >= inter_mn[0]) & (vb_w[:, 0] <= inter_mx[0])
        & (vb_w[:, 1] >= inter_mn[1]) & (vb_w[:, 1] <= inter_mx[1])
        & (vb_w[:, 2] >= inter_mn[2]) & (vb_w[:, 2] <= inter_mx[2])
    )
    cand_idxs = np.nonzero(in_box)[0]

    bvh_c = g_cloth["bvh"]
    in_loc_c = g_cloth["bvh_in_local"]
    sc_c = g_cloth["u_scale"]
    inv_c = g_cloth["mw_inv"]
    inv_rot_c = g_cloth["rot_mat"].transposed()
    poly_int_c = g_cloth["poly_interior"]

    i2_skin_by_reg = {}  # reg -> [count, max_d, worst_pt]
    i3_hand_n = 0
    i3_hand_d = 0.0
    i3_hand_pt = None

    for idx_v in cand_idxs:
        iv = int(idx_v)
        reg = regions[iv]
        is_hand_exposed = (reg == "hand") and (not bool(covered_any[iv]))
        is_cov_body = (reg != "hand") and bool(covered_c[iv])
        if not is_hand_exposed and not is_cov_body:
            continue

        row = vb_w[iv]
        pt = Vector((float(row[0]), float(row[1]), float(row[2])))
        pt_q = (inv_c @ pt) if in_loc_c else pt
        loc, nrm, fidx, dist = bvh_c.find_nearest(pt_q)
        if loc is None:
            continue
        dist_w = dist * sc_c
        if poly_int_c is not None and fidx < len(poly_int_c) and not poly_int_c[fidx]:
            continue

        if is_hand_exposed:
            if dist_w <= I3_MAX_DIST_M and dist_w > I3_MIN_DEPTH_M:
                dot_w = (pt_q - loc).dot(nrm) * sc_c
                if dot_w < -I3_MIN_DEPTH_M and (abs(dot_w) / dist_w) > 0.70:
                    i3_hand_n += 1
                    if abs(dot_w) > i3_hand_d:
                        i3_hand_d = abs(dot_w)
                        i3_hand_pt = pt
        elif is_cov_body:
            if dist_w <= I2_REST_REACH_M and dist_w > I2_SKIN_OUT_MIN_M:
                dot_c = (pt_q - loc).dot(nrm) * sc_c
                if dot_c > I2_SKIN_OUT_MIN_M and (dot_c / dist_w) > 0.70:
                    nrow = nb_w[iv]
                    ns_w = Vector((float(nrow[0]), float(nrow[1]), float(nrow[2])))
                    ns_q = (inv_rot_c @ ns_w).normalized() if in_loc_c else ns_w
                    dot_s = (pt_q - loc).dot(ns_q) * sc_c
                    if dot_s > I2_SKIN_OUT_MIN_M:
                        if bvh_c.ray_cast(pt_q, -ns_q, I2_REST_REACH_M / sc_c)[0] is not None:
                            rec = i2_skin_by_reg.get(reg)
                            if rec is None:
                                i2_skin_by_reg[reg] = [1, dot_c, pt]
                            else:
                                rec[0] += 1
                                if dot_c > rec[1]:
                                    rec[1] = dot_c
                                    rec[2] = pt

    cand_c = _slice_world_verts_in_box(g_cloth, inter_mn, inter_mx, only_interior=True)
    bvh_b = g_body["bvh"]
    in_loc_b = g_body["bvh_in_local"]
    sc_b = g_body["u_scale"]
    inv_b = g_body["mw_inv"]
    poly_int_b = g_body["poly_interior"]
    poly_regs_b = rest_info["poly_regions"]

    i2_cloth_by_reg = {}  # reg -> [count, max_d, worst_pt]
    for row in cand_c:
        pt = Vector((float(row[0]), float(row[1]), float(row[2])))
        pt_q = (inv_b @ pt) if in_loc_b else pt
        loc, nrm, fidx, dist = bvh_b.find_nearest(pt_q)
        if loc is None:
            continue
        dist_w = dist * sc_b
        if dist_w > I2_MAX_DIST_M or dist_w <= I2_CLOTH_IN_MIN_M:
            continue
        if poly_int_b is not None and fidx < len(poly_int_b) and not poly_int_b[fidx]:
            continue
        dot_w = (pt_q - loc).dot(nrm) * sc_b
        if dot_w < -I2_CLOTH_IN_MIN_M and (abs(dot_w) / dist_w) > 0.75:
            reg = poly_regs_b[fidx] if fidx < len(poly_regs_b) else "tronco"
            if reg == "hand":
                i3_hand_n += 1
                if abs(dot_w) > i3_hand_d:
                    i3_hand_d = abs(dot_w)
                    i3_hand_pt = pt
            else:
                rec = i2_cloth_by_reg.get(reg)
                if rec is None:
                    i2_cloth_by_reg[reg] = [1, abs(dot_w), pt]
                else:
                    rec[0] += 1
                    if abs(dot_w) > rec[1]:
                        rec[1] = abs(dot_w)
                        rec[2] = pt

    out = []
    best_i2 = None
    for reg, (cnt, dep, pt) in i2_skin_by_reg.items():
        if cnt >= I2_MIN_VERTS and (best_i2 is None or dep > best_i2[1]):
            best_i2 = (cnt, dep, pt, reg, f"pele atravessando roupa ({reg})")
    for reg, (cnt, dep, pt) in i2_cloth_by_reg.items():
        if cnt >= I2_MIN_VERTS and (best_i2 is None or dep > best_i2[1]):
            best_i2 = (cnt, dep, pt, reg, f"roupa entrando no corpo ({reg})")
    if best_i2 is not None:
        out.append(("I2", best_i2[0], best_i2[1], best_i2[2], best_i2[3], best_i2[4]))

    if i3_hand_n >= I3_MIN_VERTS and i3_hand_pt is not None:
        out.append(("I3", i3_hand_n, i3_hand_d, i3_hand_pt, "mao", "hand clipping into own clothing"))

    return out


def _check_i3_hand_self_body(g_body, rest_info):
    """Check I3 (hand/fingers clipping into own body — torso/leg/head, excluding hand/arm)."""
    if rest_info is None or not rest_info["hand_idx"] or not rest_info["non_hand_polys"]:
        return 0, 0.0, None
    vb_loc = g_body["verts_local"]
    if len(vb_loc) != rest_info["n_verts"]:
        return 0, 0.0, None
    mw_b = g_body["mw_np"]
    vb_w = vb_loc @ mw_b[:3, :3].T + mw_b[:3, 3]
    bvh_other = BVHTree.FromPolygons([tuple(r) for r in vb_w.tolist()], rest_info["non_hand_polys"])

    n_in = 0
    d_max = 0.0
    p_max = None
    for iv in rest_info["hand_idx"]:
        row = vb_w[iv]
        pt = Vector((float(row[0]), float(row[1]), float(row[2])))
        loc, nrm, _fidx, dist = bvh_other.find_nearest(pt)
        if loc is None or dist > I3_MAX_DIST_M or dist <= I3_MIN_DEPTH_M:
            continue
        dot = (pt - loc).dot(nrm)
        if dot < -I3_MIN_DEPTH_M and (abs(dot) / dist) > 0.70:
            n_in += 1
            if abs(dot) > d_max:
                d_max = abs(dot)
                p_max = pt
    if n_in >= I3_MIN_VERTS and p_max is not None:
        return n_in, d_max, p_max
    return 0, 0.0, None


def _draw_text(tile: np.ndarray, text: str, x0: int, y0: int, color=(255, 255, 255)):
    H, W, _ = tile.shape
    cx = x0
    for ch in text.upper():
        glyph = _FONT5X7.get(ch, _FONT5X7[" "])
        for ry, row in enumerate(glyph):
            for rx, bit in enumerate(row):
                if bit == "1":
                    py = y0 + ry
                    px = cx + rx
                    if 0 <= py < H and 0 <= px < W:
                        tile[py, px, 0] = color[0]
                        tile[py, px, 1] = color[1]
                        tile[py, px, 2] = color[2]
                        tile[py, px, 3] = 255
        cx += 6


def _resize_bilinear(img: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    in_h, in_w, _ = img.shape
    if in_h == out_h and in_w == out_w:
        return img.copy()
    ys = np.linspace(0, max(0, in_h - 1), out_h)
    xs = np.linspace(0, max(0, in_w - 1), out_w)
    y0 = np.floor(ys).astype(np.int32)
    x0 = np.floor(xs).astype(np.int32)
    y1 = np.minimum(y0 + 1, in_h - 1)
    x1 = np.minimum(x0 + 1, in_w - 1)
    wy = (ys - y0)[:, None, None]
    wx = (xs - x0)[None, :, None]
    f = img.astype(np.float32)
    top = f[y0][:, x0] * (1.0 - wx) + f[y0][:, x1] * wx
    bot = f[y1][:, x0] * (1.0 - wx) + f[y1][:, x1] * wx
    return np.clip(top * (1.0 - wy) + bot * wy, 0, 255).astype(np.uint8)


def _render_sheet(scene, items: list, sheet_out: str):
    """Render required frames with lightweight Workbench and build a 256x256 PNG contact sheet of findings."""
    if not items or not sheet_out:
        return
    r = scene.render
    sh = scene.display.shading
    saved = {
        "engine": r.engine,
        "rx": r.resolution_x,
        "ry": r.resolution_y,
        "rp": r.resolution_percentage,
        "fp": r.filepath,
        "ff": r.image_settings.file_format,
        "cm": r.image_settings.color_mode,
        "comp": r.use_compositing,
        "frame": scene.frame_current,
        "wb_light": sh.light,
        "wb_color": sh.color_type,
    }

    long_edge = max(saved["rx"], saved["ry"], 1)
    scale = min(1.0, 960.0 / float(long_edge))
    rw = max(64, int(round(saved["rx"] * scale / 2.0)) * 2)
    rh = max(64, int(round(saved["ry"] * scale / 2.0)) * 2)

    frames_needed = sorted({it["frame"] for it in items})
    frame_imgs = {}
    try:
        r.engine = "BLENDER_WORKBENCH"
        r.resolution_x = rw
        r.resolution_y = rh
        r.resolution_percentage = 100
        r.use_compositing = False
        r.image_settings.file_format = "PNG"
        r.image_settings.color_mode = "RGBA"
        sh.light = "STUDIO"
        sh.color_type = "MATERIAL"

        with tempfile.TemporaryDirectory(prefix="clipguard_") as tmpd:
            for f in frames_needed:
                scene.frame_set(f)
                bpy.context.view_layer.update()
                out_f = os.path.join(tmpd, f"f_{f:05d}.png")
                r.filepath = out_f
                bpy.ops.render.render(write_still=True)
                im = bpy.data.images.load(out_f, check_existing=False)
                w_, h_ = im.size[0], im.size[1]
                buf = np.empty(w_ * h_ * 4, dtype=np.float32)
                im.pixels.foreach_get(buf)
                bpy.data.images.remove(im)
                frame_imgs[f] = np.clip(buf.reshape((h_, w_, 4)) * 255.0, 0, 255).astype(np.uint8)[::-1]
    finally:
        r.engine = saved["engine"]
        r.resolution_x = saved["rx"]
        r.resolution_y = saved["ry"]
        r.resolution_percentage = saved["rp"]
        r.filepath = saved["fp"]
        r.image_settings.file_format = saved["ff"]
        r.image_settings.color_mode = saved["cm"]
        r.use_compositing = saved["comp"]
        sh.light = saved["wb_light"]
        sh.color_type = saved["wb_color"]
        scene.frame_set(saved["frame"])
        bpy.context.view_layer.update()

    tiles = []
    for it in items:
        arr = frame_imgs.get(it["frame"])
        if arr is None:
            continue
        H, W, _ = arr.shape
        u, v = it["uv"]
        cx = int(round(max(0.0, min(1.0, u)) * (W - 1)))
        cy = int(round((1.0 - max(0.0, min(1.0, v))) * (H - 1)))
        side = min(256, min(W, H))
        half = side // 2
        x0 = max(0, min(W - side, cx - half))
        y0 = max(0, min(H - side, cy - half))
        crop = arr[y0 : y0 + side, x0 : x0 + side]
        tile = _resize_bilinear(crop, TILE_PX, TILE_PX)

        # Mira amarela/vermelha no ponto exato do achado
        tx = int(round((cx - x0) * (TILE_PX / float(side))))
        ty = int(round((cy - y0) * (TILE_PX / float(side))))
        for d in range(-10, 11):
            if abs(d) < 3:
                continue
            for px, py in ((tx + d, ty), (tx, ty + d)):
                if 22 <= py < TILE_PX and 0 <= px < TILE_PX:
                    tile[py, px, :3] = (255, 230, 40)

        if it["code"] == "I1":
            bar_col = (150, 26, 26)
        elif it["code"] == "I3":
            bar_col = (110, 32, 130)
        else:
            bar_col = (150, 78, 18)
        tile[0:22, :, 0] = bar_col[0]
        tile[0:22, :, 1] = bar_col[1]
        tile[0:22, :, 2] = bar_col[2]
        tile[0:22, :, 3] = 255

        p0, p1 = it["pair"]
        reg_tag = f" {it['region'].upper()}" if it.get("region") else ""
        lbl1 = f"F{it['frame']} {it['code']}{reg_tag} {it['n_verts']}V {it['depth_cm']:.1f}CM"[:40]
        lbl2 = f"{p0[:18]} + {p1[:18]}"[:40]
        _draw_text(tile, lbl1, 4, 3, (255, 255, 255))
        _draw_text(tile, lbl2, 4, 12, (235, 235, 235))
        tiles.append(tile)

    if not tiles:
        return

    cols = min(4, len(tiles))
    rows = int(math.ceil(len(tiles) / float(cols)))
    grid = np.zeros((rows * TILE_PX, cols * TILE_PX, 4), dtype=np.uint8)
    grid[:, :, 3] = 255
    for idx, t_arr in enumerate(tiles):
        rr = idx // cols
        cc = idx % cols
        grid[rr * TILE_PX : (rr + 1) * TILE_PX, cc * TILE_PX : (cc + 1) * TILE_PX] = t_arr

    out_dir = os.path.dirname(os.path.abspath(sheet_out))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    im_out = bpy.data.images.new("ClipGuard_Sheet", cols * TILE_PX, rows * TILE_PX, alpha=True)
    im_out.pixels.foreach_set((grid[::-1].astype(np.float32) / 255.0).ravel())
    im_out.filepath_raw = os.path.abspath(sheet_out)
    im_out.file_format = "PNG"
    im_out.save()
    bpy.data.images.remove(im_out)


def _point_visible_to_cam(scene, dg, cam, pt: Vector, oa, ob) -> bool:
    """Return True if the camera line-of-sight to `pt` is not occluded by another distant opaque mesh."""
    if cam is None:
        return True
    cam_pos = cam.matrix_world.translation
    vec = pt - cam_pos
    dist = vec.length
    if dist < 1e-4:
        return True
    hit, hloc, _hn, _hi, hobj, _hm = scene.ray_cast(dg, cam_pos, vec / dist, distance=max(0.01, dist - 0.03))
    if not hit:
        return True
    if hobj in (oa, ob):
        return True
    return (hloc - pt).length < 0.18


def check_interpenetration(scene, sheet_out: str = None, step: int = 15) -> list:
    """Scan sampled frames of `scene` for I1 (object-object), I2 (body-cloth), and I3 (hand self-clip) hits."""
    prev_frame = scene.frame_current
    exceptions = _parse_exceptions(scene)
    samples = _plan_frames(scene, step=step)
    findings = []
    sheet_best = {}  # (code, sorted_pair, shot_id) -> best tile candidate

    mesh_objs = [o for o in scene.objects if o.type == "MESH" and not _is_effect_or_scatter(o)]
    meta = {}
    for o in mesh_objs:
        rig = _get_armature(o)
        meta[o.name] = {
            "rig": rig.name if rig else None,
            "group": _asset_group_root(o),
            "env": _is_env(o.name),
            "ground": _is_ground(o.name),
            "veg": _is_veg(o.name),
            "facial": _is_facial(o.name),
            "cloth": _is_cloth(o.name),
            "body": _is_body(o),
            "anim": _has_independent_anim(o),
            "deform": _is_deforming(o),
        }
    static_cache = {}
    rest_cache = {}
    saved_mask_vp = []
    for o in mesh_objs:
        if meta[o.name]["body"]:
            for m in o.modifiers:
                if m.type == "MASK" and m.show_viewport != m.show_render:
                    saved_mask_vp.append((m, m.show_viewport))
                    m.show_viewport = m.show_render

    # Group garments per body (same rig) to build rest-pose coverage maps on demand
    cloths_by_body = {}
    for o in mesh_objs:
        rig_n = meta[o.name]["rig"]
        if rig_n and meta[o.name]["body"]:
            cloths_by_body[o.name] = [
                c for c in mesh_objs
                if meta[c.name]["rig"] == rig_n and meta[c.name]["cloth"] and not c.hide_render
            ]

    try:
        for f, plan_id in samples:
            scene.frame_set(f)
            bpy.context.view_layer.update()
            cam = scene.camera
            dg = bpy.context.evaluated_depsgraph_get()

            vis = []
            aabb_map = {}
            for o in mesh_objs:
                if o.hide_render:
                    continue
                if max(abs(s) for s in o.scale) < 1e-4:
                    continue
                # Check parent scale (e.g. zero-scaled rig or group)
                p = o.parent
                hidden = False
                while p is not None:
                    if max(abs(s) for s in p.scale) < 1e-4:
                        hidden = True
                        break
                    p = p.parent
                if hidden:
                    continue
                in_f, mn, mx = _world_aabb_and_frustum(scene, cam, o)
                if in_f:
                    vis.append((o, mn, mx))
                    aabb_map[o.name] = (mn, mx)

            # 2) Separa pares candidatos I1 e I2 por overlap de AABB
            i1_cands = []
            i2_cands = []
            n_vis = len(vis)
            for i in range(n_vis):
                oa, mna, mxa = vis[i]
                ma = meta[oa.name]
                for j in range(i + 1, n_vis):
                    ob, mnb, mxb = vis[j]
                    mb = meta[ob.name]
                    if not _aabb_overlap(mna, mxa, mnb, mxb):
                        continue
                    if _matches_exc(oa.name, ob.name, exceptions):
                        continue

                    # Same character (same armature)
                    if ma["rig"] is not None and ma["rig"] == mb["rig"]:
                        if ma["facial"] or mb["facial"]:
                            continue
                        if ma["body"] and mb["cloth"]:
                            i2_cands.append((oa, ob))
                        elif mb["body"] and ma["cloth"]:
                            i2_cands.append((ob, oa))
                        continue

                    same_asset = (
                        (ma["group"] is not None and ma["group"] == mb["group"])
                        or ma["group"] == ob.name
                        or mb["group"] == oa.name
                    )
                    if same_asset and not (ma["anim"] or mb["anim"]):
                        continue

                    if ma["env"] and mb["env"]:
                        continue

                    if ma["facial"] or mb["facial"]:
                        continue

                    i1_cands.append((oa, ob))

            if not i1_cands and not i2_cands:
                continue

            i2_objs = {o.name for pair in i2_cands for o in pair}
            gcache = {}

            def get_geom(o):
                if o.name not in gcache:
                    mn_w, mx_w = aabb_map[o.name]
                    gcache[o.name] = _eval_object_geom(
                        o,
                        dg,
                        mn_w,
                        mx_w,
                        need_interior=(o.name in i2_objs),
                        static_cache=static_cache,
                        is_deforming=meta[o.name]["deform"],
                    )
                return gcache[o.name]

            # 4) Executa I1
            for oa, ob in i1_cands:
                ga = get_geom(oa)
                gb = get_geom(ob)
                if ga is None or gb is None:
                    continue
                nv, depth_m, pt = _check_i1_pair(ga, gb)
                if nv >= I1_MIN_VERTS and pt is not None:
                    uv = world_to_camera_view(scene, cam, pt) if cam else Vector((0.5, 0.5, 1.0))
                    if cam and (uv.z <= 0.0 or uv.z > MAX_CAM_DIST_M or uv.x < -0.02 or uv.x > 1.02 or uv.y < -0.02 or uv.y > 1.02):
                        continue
                    depth_cm = round(depth_m * 100.0, 2)
                    vis_cam = _point_visible_to_cam(scene, dg, cam, pt, oa, ob)
                    item = {
                        "code": "I1",
                        "pair": [oa.name, ob.name],
                        "shot": plan_id,
                        "frame": f,
                        "n_verts": nv,
                        "depth_cm": depth_cm,
                        "point": [round(pt.x, 3), round(pt.y, 3), round(pt.z, 3)],
                        "level": "FAIL",
                        "detail": f"f{f} ({plan_id}): {oa.name} x {ob.name} ({nv} verts, max depth {depth_cm:.2f} cm)",
                    }
                    findings.append(item)
                    key = ("I1", tuple(sorted((oa.name, ob.name))), plan_id)
                    cand_s = {**item, "uv": (float(uv.x), float(uv.y)), "vis_cam": vis_cam, "cam_z": float(uv.z)}
                    prev_s = sheet_best.get(key)
                    if prev_s is None or (cand_s["vis_cam"], cand_s["depth_cm"]) > (prev_s["vis_cam"], prev_s["depth_cm"]):
                        sheet_best[key] = cand_s

            checked_self_body = set()
            for obody, ocloth in i2_cands:
                gb = get_geom(obody)
                gc = get_geom(ocloth)
                if gb is None or gc is None:
                    continue
                if obody.name not in rest_cache:
                    rest_cache[obody.name] = _build_rest_body_info(obody, cloths_by_body.get(obody.name, [ocloth]))
                    scene.frame_set(f)
                    bpy.context.view_layer.update()
                    dg = bpy.context.evaluated_depsgraph_get()
                    gcache.clear()
                    gb = get_geom(obody)
                    gc = get_geom(ocloth)
                    if gb is None or gc is None:
                        continue
                rinfo = rest_cache[obody.name]
                for code, nv, depth_m, pt, region, reason in _check_i2_i3_pair(gb, gc, rinfo, ocloth.name):
                    uv = world_to_camera_view(scene, cam, pt) if cam else Vector((0.5, 0.5, 1.0))
                    if cam and (uv.z <= 0.0 or uv.z > MAX_CAM_DIST_M or uv.x < -0.02 or uv.x > 1.02 or uv.y < -0.02 or uv.y > 1.02):
                        continue
                    depth_cm = round(depth_m * 100.0, 2)
                    vis_cam = _point_visible_to_cam(scene, dg, cam, pt, obody, ocloth)
                    item = {
                        "code": code,
                        "pair": [obody.name, ocloth.name],
                        "region": region,
                        "shot": plan_id,
                        "frame": f,
                        "n_verts": nv,
                        "depth_cm": depth_cm,
                        "point": [round(pt.x, 3), round(pt.y, 3), round(pt.z, 3)],
                        "level": "FAIL",
                        "detail": f"f{f} ({plan_id}): {reason} on {obody.name} x {ocloth.name} ({nv} verts, max {depth_cm:.2f} cm)",
                    }
                    findings.append(item)
                    key = (code, (obody.name, ocloth.name), plan_id)
                    cand_s = {**item, "uv": (float(uv.x), float(uv.y)), "vis_cam": vis_cam, "cam_z": float(uv.z)}
                    prev_s = sheet_best.get(key)
                    if prev_s is None or (cand_s["vis_cam"], cand_s["depth_cm"]) > (prev_s["vis_cam"], prev_s["depth_cm"]):
                        sheet_best[key] = cand_s

                if obody.name not in checked_self_body:
                    checked_self_body.add(obody.name)
                    nv_sb, d_sb, pt_sb = _check_i3_hand_self_body(gb, rinfo)
                    if nv_sb >= I3_MIN_VERTS and pt_sb is not None:
                        uv = world_to_camera_view(scene, cam, pt_sb) if cam else Vector((0.5, 0.5, 1.0))
                        if not cam or (0.0 < uv.z <= MAX_CAM_DIST_M and -0.02 <= uv.x <= 1.02 and -0.02 <= uv.y <= 1.02):
                            depth_cm = round(d_sb * 100.0, 2)
                            vis_cam = _point_visible_to_cam(scene, dg, cam, pt_sb, obody, obody)
                            item = {
                                "code": "I3",
                                "pair": [obody.name, obody.name],
                                "region": "hand",
                                "shot": plan_id,
                                "frame": f,
                                "n_verts": nv_sb,
                                "depth_cm": depth_cm,
                                "point": [round(pt_sb.x, 3), round(pt_sb.y, 3), round(pt_sb.z, 3)],
                                "level": "FAIL",
                                "detail": f"f{f} ({plan_id}): hand clipping into own body on {obody.name} ({nv_sb} verts, max {depth_cm:.2f} cm)",
                            }
                            findings.append(item)
                            key = ("I3", (obody.name, obody.name), plan_id)
                            cand_s = {**item, "uv": (float(uv.x), float(uv.y)), "vis_cam": vis_cam, "cam_z": float(uv.z)}
                            prev_s = sheet_best.get(key)
                            if prev_s is None or (cand_s["vis_cam"], cand_s["depth_cm"]) > (prev_s["vis_cam"], prev_s["depth_cm"]):
                                sheet_best[key] = cand_s
    finally:
        for m, prev_vp in saved_mask_vp:
            m.show_viewport = prev_vp
        scene.frame_set(prev_frame)
        bpy.context.view_layer.update()

    if sheet_out and sheet_best:
        by_pair = {}
        for it in sheet_best.values():
            pk = (it["code"], tuple(sorted(it["pair"])))
            prev = by_pair.get(pk)
            score = (1 if it["vis_cam"] else 0, -it["cam_z"], it["depth_cm"])
            if prev is None or score > (1 if prev["vis_cam"] else 0, -prev["cam_z"], prev["depth_cm"]):
                by_pair[pk] = it
        primary = sorted(by_pair.values(), key=lambda x: (0 if x["vis_cam"] else 1, x["frame"], -x["depth_cm"]))
        chosen = primary[:MAX_SHEET_TILES]
        if len(chosen) < MAX_SHEET_TILES:
            used = {(x["code"], tuple(sorted(x["pair"])), x["shot"]) for x in chosen}
            extras = [
                x for x in sheet_best.values()
                if (x["code"], tuple(sorted(x["pair"])), x["shot"]) not in used
            ]
            extras.sort(key=lambda x: (0 if x["vis_cam"] else 1, x["frame"], -x["depth_cm"]))
            chosen.extend(extras[: MAX_SHEET_TILES - len(chosen)])
        chosen.sort(key=lambda x: (x["frame"], x["code"], -x["depth_cm"]))
        _render_sheet(scene, chosen, sheet_out)

    return findings


def summarize(findings: list) -> dict:
    cont = {"I1": 0, "I2": 0, "I3": 0, "FAIL": 0, "WARN": 0}
    for a in findings:
        if a["level"] == "FAIL":
            cont[a["code"]] = cont.get(a["code"], 0) + 1
            cont["FAIL"] += 1
        elif a["level"] == "WARN":
            cont["WARN"] += 1
    return cont


def _cli():
    t0 = time.perf_counter()
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser(description="ClipGuard — Read-only Blender mesh interpenetration auditor (I1/I2/I3)")
    ap.add_argument("--json", dest="json_out", default=None, help="Optional JSON report output path")
    ap.add_argument("--sheet", dest="sheet_out", default=None, help="Optional 256px PNG contact sheet output path")
    ap.add_argument("--step", type=int, default=15, help="Frame sampling step when no shot_plan/timeline markers exist")
    args = ap.parse_args(argv)

    scene = bpy.context.scene
    blend_path = bpy.data.filepath or "<unsaved>"
    findings = check_interpenetration(scene, sheet_out=args.sheet_out, step=args.step)
    cont = summarize(findings)
    elapsed = round(time.perf_counter() - t0, 3)
    status = "FAIL" if cont["FAIL"] > 0 else "PASS"

    print(
        f"CLIPGUARD | {os.path.basename(blend_path)} | {status} "
        f"| I1={cont['I1']} I2={cont['I2']} I3={cont['I3']} WARN={cont['WARN']} | {elapsed:.2f}s"
    )
    for a in findings[:30]:
        print(f"   [{a['code']}] {a['detail']} pt={a['point']}")
    if len(findings) > 30:
        print(f"   ... (+{len(findings) - 30} more findings)")

    rel = {
        "file": blend_path,
        "status": status,
        "counts": cont,
        "sheet": os.path.abspath(args.sheet_out) if args.sheet_out else None,
        "elapsed_s": elapsed,
        "findings": findings,
    }
    if args.json_out:
        out_dir = os.path.dirname(os.path.abspath(args.json_out))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(rel, fh, ensure_ascii=False, indent=2)

    sys.exit(1 if cont["FAIL"] > 0 else 0)


if __name__ == "__main__":
    _cli()
