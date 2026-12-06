# -*- coding: utf-8 -*-
"""underwater_kit.py — Zero-bake procedural underwater FX kit for Blender (EEVEE & Cycles).

Adds underwater atmosphere, motion, and lighting cues to any submerged scene without
fluid simulations or baking. Works in both EEVEE (4.x / 5.x) and Cycles.

Quick start inside Blender:
    import underwater_kit as uw
    from mathutils import Vector

    uw.apply_underwater_kit(
        scene=bpy.context.scene,
        camera=bpy.context.scene.camera,
        frame_start=1,
        frame_end=250,
        root=None,
        caustic_materials=[bpy.data.materials["Sand"], bpy.data.materials["Hull"]],
        center=Vector((0.0, 0.0, 0.0)),
        radius=4.0,
    )

Individual building blocks (each can be used standalone):
- add_camera_fog(...)           Camera-parented volumetric fog box (avoids world-volume noise in EEVEE)
- add_rising_bubbles(...)       Deterministic rising bubble particles with Brownian sway (no bake)
- add_suspended_particles(...)  Drifting plankton/sediment particles already present on frame 1
- add_surface_caustics(...)     Animated 4D Voronoi caustics injected into upward-facing Principled BSDFs
- add_caustics_decal(...)       Emissive caustics film hovered just above the seabed (non-destructive)
- add_caustic_shadow_surface()  Camera-invisible cutout plane above the scene casting god-ray shadows
- add_light_shafts(...)         Procedural crossed gradient light beams (no external assets required)
- add_underwater_sun(...)       Surface sun light with Noise-modulated flickering energy
- add_camera_drift(...)         Gentle floating camera motion added on top of existing keyframes
- set_underwater_world(...)     Matches world background to fog color so the horizon blends seamlessly
- add_seabed_sand(...)          Procedural rippled sand seabed with dunes and scattered pebbles
- add_contact_shadow(...)       Soft spherical contact shadow to ground props on the seabed
- add_local_volume_fog(...)     Localized noisy Z-gradient volume cube (great for hero props in Cycles)
"""

import math
import random

import bmesh
import bpy
from mathutils import Matrix, Vector

DEFAULT_FOG_COLOR = "#3A9DB0"


def _hex_to_linear_rgba(hex_color: str) -> tuple:
    """Convert an sRGB hex string (e.g. '#3A9DB0') to linear RGBA for Blender shaders."""
    h = hex_color.lstrip("#")
    rgb = [int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4)]
    lin = tuple((c / 12.92) if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb)
    return lin + (1.0,)


def _iter_fcurves(id_block):
    """Yield F-Curves across both Blender 4.x legacy actions and Blender 5.x layered actions."""
    ad = getattr(id_block, "animation_data", None)
    if not (ad and ad.action):
        return []
    try:
        return list(ad.action.fcurves)
    except AttributeError:
        return [
            fc
            for layer in ad.action.layers
            for strip in layer.strips
            for bag in strip.channelbags
            for fc in bag.fcurves
        ]


def _link_object(obj, root=None):
    """Link an object to the root's collection (or scene root) and optionally parent it."""
    col = root.users_collection[0] if root and root.users_collection else bpy.context.scene.collection
    if obj.name not in col.objects:
        col.objects.link(obj)
    if root is not None:
        obj.parent = root
        obj.matrix_parent_inverse = root.matrix_world.inverted()


def _set_render_window(obj, frame_start: int, frame_end: int, scene=None):
    """Show `obj` in renders only within [frame_start, frame_end] using CONSTANT keyframes."""
    scene = scene or bpy.context.scene
    f0, f1 = int(frame_start), int(frame_end)
    for frame, hidden in ((scene.frame_start, True), (f0, False), (f1 + 1, True)):
        if frame == scene.frame_start and frame >= f0:
            continue
        obj.hide_render = hidden
        obj.keyframe_insert("hide_render", frame=frame)
    for fc in _iter_fcurves(obj):
        if fc.data_path == "hide_render":
            for kp in fc.keyframe_points:
                kp.interpolation = "CONSTANT"


def _add_noise_modifier(id_block, data_path: str, index: int, strength: float, scale: float, phase: float = 0.0):
    """Attach a Noise F-Curve modifier to the matching channel."""
    fcs = [fc for fc in _iter_fcurves(id_block) if fc.data_path == data_path and fc.array_index == index]
    if not fcs:
        return None
    mod = fcs[0].modifiers.new("NOISE")
    mod.strength = strength
    mod.scale = scale
    mod.phase = phase
    mod.blend_in = 0.0
    return mod


def add_camera_fog(
    scene,
    camera,
    frame_start: int,
    frame_end: int,
    near: float = 0.3,
    far: float = 60.0,
    density: float = 0.035,
    color: str = DEFAULT_FOG_COLOR,
    anisotropy: float = 0.75,
    width: float = 30.0,
    height: float = 50.0,
    tile_size: str = "8",
):
    """Create a camera-parented Principled Volume box spanning [near, far] meters ahead.

    Using a camera-aligned box instead of a World Volume avoids EEVEE volumetric speckling
    on foreground characters and keeps volumetric slices tightly packed to the active shot.
    High anisotropy (0.6-0.8) makes underwater light shafts pop.
    """
    prev_frame = scene.frame_current
    scene.frame_set(int(frame_start))
    mw = camera.matrix_world.copy()
    forward = (mw.to_quaternion() @ Vector((0.0, 0.0, -1.0))).normalized()

    bpy.ops.mesh.primitive_cube_add(location=mw.translation + forward * ((near + far) / 2.0))
    box = bpy.context.object
    box.name = f"UW_Fog_{camera.name}"
    box.rotation_euler = mw.to_euler()
    box.scale = (width / 2.0, height / 2.0, (far - near) / 2.0)

    mat = bpy.data.materials.new(f"UW_Fog_{camera.name}")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    pv = nt.nodes.new("ShaderNodeVolumePrincipled")
    pv.inputs["Color"].default_value = _hex_to_linear_rgba(color)
    pv.inputs["Density"].default_value = density
    pv.inputs["Anisotropy"].default_value = anisotropy
    nt.links.new(pv.outputs[0], out.inputs["Volume"])

    box.data.materials.append(mat)
    box.parent = camera
    box.matrix_parent_inverse = mw.inverted()
    box["clipguard_ignore"] = 1
    if hasattr(box, "visible_shadow"):
        box.visible_shadow = False

    _set_render_window(box, frame_start, frame_end, scene)
    scene.frame_set(prev_frame)

    eevee = getattr(scene, "eevee", None)
    if eevee is not None:
        eevee_settings = (
            ("volumetric_tile_size", tile_size),
            ("volumetric_samples", 64),
            ("volumetric_start", max(0.1, near * 0.5)),
            ("volumetric_end", far * 1.1),
            ("use_volumetric_shadows", True),
            ("volumetric_shadow_samples", 16),
        )
        for attr, value in eevee_settings:
            if hasattr(eevee, attr):
                try:
                    setattr(eevee, attr, value)
                except Exception:
                    pass
    return box


def _get_or_create_bubble_material():
    mat = bpy.data.materials.get("UW_Bubble")
    if mat:
        return mat
    mat = bpy.data.materials.new("UW_Bubble")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (0.85, 0.95, 1.0, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.02
    bsdf.inputs["IOR"].default_value = 1.0
    bsdf.inputs["Alpha"].default_value = 0.35
    bsdf.inputs["Coat Weight"].default_value = 1.0
    bsdf.inputs["Emission Color"].default_value = (0.7, 0.92, 1.0, 1.0)
    bsdf.inputs["Emission Strength"].default_value = 1.6
    if hasattr(mat, "surface_render_method"):
        mat.surface_render_method = "BLENDED"
    return mat


def _get_or_create_particle_material():
    mat = bpy.data.materials.get("UW_Particle")
    if mat:
        return mat
    mat = bpy.data.materials.new("UW_Particle")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (0.42, 0.5, 0.46, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.7
    bsdf.inputs["Emission Color"].default_value = (0.5, 0.7, 0.7, 1.0)
    bsdf.inputs["Emission Strength"].default_value = 0.04
    return mat


def _create_instance_sphere(name: str, radius: float, material, subdivisions: int = 2):
    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=subdivisions, radius=radius)
    bm.to_mesh(mesh)
    bm.free()
    for poly in mesh.polygons:
        poly.use_smooth = True
    obj = bpy.data.objects.new(name, mesh)
    obj.data.materials.append(material)
    bpy.context.scene.collection.objects.link(obj)
    obj.hide_render = True
    obj.hide_viewport = True
    obj["clipguard_ignore"] = 1
    return obj


def _create_emitter_box(name: str, root, center, size):
    mesh = bpy.data.meshes.new(name)
    sx, sy, sz = size
    verts = [(x * sx / 2.0, y * sy / 2.0, z * sz / 2.0) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
    faces = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    mesh.from_pydata(verts, [], faces)
    obj = bpy.data.objects.new(name, mesh)
    _link_object(obj, root)
    obj.matrix_world.translation = Vector(center)
    obj.show_instancer_for_render = False
    obj.show_instancer_for_viewport = False
    obj["clipguard_ignore"] = 1
    return obj


def add_rising_bubbles(
    name: str,
    root,
    origin,
    frame_start: int,
    frame_end: int,
    count: int = 120,
    area: tuple = (1.5, 1.5),
    speed: float = 0.9,
    radius: float = 0.035,
    lifetime: int = None,
    sway: float = 0.25,
    seed: int = 42,
):
    """Spawn rising underwater bubbles with gentle Brownian sway (no bake required).

    Emission starts 120 frames before `frame_start` so bubbles are already mid-frame on frame 1.
    """
    scene = bpy.context.scene
    emitter = _create_emitter_box(name, root, origin, (area[0], area[1], 0.05))
    ps = emitter.modifiers.new(name + "_ps", "PARTICLE_SYSTEM").particle_system
    st = ps.settings
    st.name = name + "_cfg"
    st.count = count
    st.frame_start = int(frame_start) - 120
    st.frame_end = int(frame_end)
    st.lifetime = lifetime or 150
    st.lifetime_random = 0.4
    st.emit_from = "VOLUME"
    st.physics_type = "NEWTON"
    st.normal_factor = 0.0
    st.object_align_factor = (0.0, 0.0, speed)
    st.factor_random = 0.15
    st.brownian_factor = sway
    st.effector_weights.gravity = 0.0
    st.render_type = "OBJECT"
    st.instance_object = _create_instance_sphere(name + "_inst", radius, _get_or_create_bubble_material())
    st.particle_size = 1.0
    st.size_random = 0.7
    ps.seed = seed
    _set_render_window(emitter, frame_start, frame_end, scene)
    return emitter


def add_suspended_particles(
    name: str,
    root,
    center,
    frame_start: int,
    frame_end: int,
    count: int = 500,
    volume_size: tuple = (8.0, 8.0, 5.0),
    radius: float = 0.004,
    drift: float = 0.05,
    seed: int = 73,
):
    """Create slowly drifting underwater sediment/plankton particles distributed in a 3D volume."""
    scene = bpy.context.scene
    emitter = _create_emitter_box(name, root, center, volume_size)
    ps = emitter.modifiers.new(name + "_ps", "PARTICLE_SYSTEM").particle_system
    st = ps.settings
    st.name = name + "_cfg"
    st.count = count
    st.frame_start = int(frame_start) - 400
    st.frame_end = int(frame_start) - 399
    st.lifetime = int(frame_end) - int(frame_start) + 800
    st.emit_from = "VOLUME"
    st.physics_type = "NEWTON"
    st.normal_factor = 0.0
    st.factor_random = drift * 0.2
    st.object_align_factor = (0.0, 0.0, drift * 0.3)
    st.brownian_factor = drift
    st.effector_weights.gravity = 0.0
    st.render_type = "OBJECT"
    st.instance_object = _create_instance_sphere(name + "_inst", radius, _get_or_create_particle_material(), subdivisions=1)
    st.particle_size = 1.0
    st.size_random = 0.95
    ps.seed = seed
    _set_render_window(emitter, frame_start, frame_end, scene)
    return emitter


def add_surface_caustics(
    materials,
    strength: float = 4.0,
    scale: float = 1.6,
    speed: float = 0.6,
    color: str = "#9FE8F0",
) -> int:
    """Inject animated 4D Voronoi caustics into the Emission channel of upward-facing surfaces.

    Works in EEVEE (where textured lamps are unavailable) and Cycles. Animated via a `#frame`
    driver—zero keyframes and zero baking. Returns the number of materials modified.
    """
    updated = 0
    for mat in materials:
        if not (mat and mat.use_nodes):
            continue
        nt = mat.node_tree
        bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf is None or bsdf.inputs["Emission Strength"].is_linked:
            continue

        geom = nt.nodes.new("ShaderNodeNewGeometry")
        voronoi = nt.nodes.new("ShaderNodeTexVoronoi")
        voronoi.voronoi_dimensions = "4D"
        voronoi.feature = "SMOOTH_F1"
        voronoi.inputs["Scale"].default_value = scale
        voronoi.inputs["Smoothness"].default_value = 0.6
        drv = voronoi.inputs["W"].driver_add("default_value").driver
        drv.expression = f"frame * {speed / 30.0:.4f}"
        nt.links.new(geom.outputs["Position"], voronoi.inputs["Vector"])

        mr = nt.nodes.new("ShaderNodeMapRange")
        mr.inputs["From Min"].default_value = 0.0
        mr.inputs["From Max"].default_value = 0.35
        mr.inputs["To Min"].default_value = 1.0
        mr.inputs["To Max"].default_value = 0.0
        nt.links.new(voronoi.outputs["Distance"], mr.inputs["Value"])

        power = nt.nodes.new("ShaderNodeMath")
        power.operation = "POWER"
        power.inputs[1].default_value = 4.0
        nt.links.new(mr.outputs["Result"], power.inputs[0])

        sep_n = nt.nodes.new("ShaderNodeSeparateXYZ")
        nt.links.new(geom.outputs["Normal"], sep_n.inputs["Vector"])
        clamp_z = nt.nodes.new("ShaderNodeClamp")
        nt.links.new(sep_n.outputs["Z"], clamp_z.inputs["Value"])

        mul_mask = nt.nodes.new("ShaderNodeMath")
        mul_mask.operation = "MULTIPLY"
        nt.links.new(power.outputs[0], mul_mask.inputs[0])
        nt.links.new(clamp_z.outputs[0], mul_mask.inputs[1])

        mul_str = nt.nodes.new("ShaderNodeMath")
        mul_str.operation = "MULTIPLY"
        mul_str.inputs[1].default_value = strength
        nt.links.new(mul_mask.outputs[0], mul_str.inputs[0])

        if not bsdf.inputs["Emission Color"].is_linked:
            bsdf.inputs["Emission Color"].default_value = _hex_to_linear_rgba(color)
        nt.links.new(mul_str.outputs[0], bsdf.inputs["Emission Strength"])
        updated += 1
    return updated


def add_underwater_sun(
    scene,
    root,
    frame_start: int,
    frame_end: int,
    direction: tuple = (0.25, 0.35, -1.0),
    energy: float = 7.0,
    color: str = "#B3F0FF",
    flicker: float = 0.35,
):
    """Create a surface sun light whose energy ripples over time like sunlight through waves."""
    light_data = bpy.data.lights.new("UW_Sun", "SUN")
    light_data.energy = energy
    light_data.color = _hex_to_linear_rgba(color)[:3]
    light_data.angle = math.radians(2.0)
    if hasattr(light_data, "volume_factor"):
        light_data.volume_factor = 3.0

    obj = bpy.data.objects.new("UW_Sun", light_data)
    _link_object(obj, root)
    obj.rotation_euler = Vector(direction).normalized().to_track_quat("-Z", "Y").to_euler()
    light_data.keyframe_insert("energy", frame=int(frame_start))
    _add_noise_modifier(light_data, "energy", 0, energy * flicker, 8.0)
    _set_render_window(obj, frame_start, frame_end, scene)
    return obj


def add_camera_drift(
    camera,
    frame_start: int,
    frame_end: int,
    amplitude: float = 0.03,
    rot_degrees: float = 0.6,
    period: float = 60.0,
    seed: int = 7,
) -> int:
    """Layer a subtle floating drift onto a camera's location and rotation F-Curves.

    Low amplitude and long period preserve the primary camera trajectory without back-and-forth jitter.
    """
    for path in ("location", "rotation_euler"):
        for idx in range(3):
            if not any(fc.data_path == path and fc.array_index == idx for fc in _iter_fcurves(camera)):
                camera.keyframe_insert(path, index=idx, frame=int(frame_start))
    count = 0
    for idx in range(3):
        if _add_noise_modifier(camera, "location", idx, amplitude, period, phase=seed * 3.1 + idx * 11.7):
            count += 1
        if _add_noise_modifier(
            camera,
            "rotation_euler",
            idx,
            math.radians(rot_degrees),
            period * 0.8,
            phase=seed * 5.3 + idx * 7.9,
        ):
            count += 1
    return count


def add_caustic_shadow_surface(
    root,
    center,
    height: float = 12.0,
    size: float = 80.0,
    scale: float = 0.35,
    speed: float = 0.004,
):
    """Place a camera-invisible Voronoi cutout plane above the scene to cast animated god rays in fog."""
    bpy.ops.mesh.primitive_plane_add(size=size, location=Vector(center) + Vector((0.0, 0.0, height)))
    obj = bpy.context.object
    obj.name = "UW_ShadowSurface"
    for col in list(obj.users_collection):
        col.objects.unlink(obj)
    _link_object(obj, root)

    mat = bpy.data.materials.new("UW_ShadowSurface")
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (0.0, 0.0, 0.0, 1.0)

    geom = nt.nodes.new("ShaderNodeNewGeometry")
    voronoi = nt.nodes.new("ShaderNodeTexVoronoi")
    voronoi.voronoi_dimensions = "4D"
    voronoi.feature = "DISTANCE_TO_EDGE"
    voronoi.inputs["Scale"].default_value = scale
    drv = voronoi.inputs["W"].driver_add("default_value").driver
    drv.expression = f"frame * {speed:.5f}"
    nt.links.new(geom.outputs["Position"], voronoi.inputs["Vector"])

    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.inputs["From Min"].default_value = 0.04
    mr.inputs["From Max"].default_value = 0.07
    mr.inputs["To Min"].default_value = 0.0
    mr.inputs["To Max"].default_value = 1.0
    nt.links.new(voronoi.outputs["Distance"], mr.inputs["Value"])
    nt.links.new(mr.outputs["Result"], bsdf.inputs["Alpha"])

    if hasattr(mat, "surface_render_method"):
        mat.surface_render_method = "DITHERED"
    if hasattr(mat, "use_transparent_shadow"):
        mat.use_transparent_shadow = True

    obj.data.materials.append(mat)
    if hasattr(obj, "visible_camera"):
        obj.visible_camera = False
        obj.visible_glossy = False
        obj.visible_diffuse = False
    obj["clipguard_ignore"] = 1
    return obj


def add_caustics_decal(
    root,
    center,
    size: tuple = (30.0, 30.0),
    z_offset: float = 0.03,
    strength: float = 2.5,
    scale: float = 1.2,
    color: str = "#A8F0F5",
    speed: float = 0.6,
):
    """Add an emissive caustics film slightly above the seabed without modifying existing asset materials."""
    bpy.ops.mesh.primitive_plane_add(size=1.0, location=Vector(center) + Vector((0.0, 0.0, z_offset)))
    obj = bpy.context.object
    obj.name = "UW_CausticsDecal"
    obj.scale = (size[0], size[1], 1.0)
    for col in list(obj.users_collection):
        col.objects.unlink(obj)
    _link_object(obj, root)

    mat = bpy.data.materials.new("UW_CausticsDecal")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = _hex_to_linear_rgba(color)
    em.inputs["Strength"].default_value = strength
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    mix = nt.nodes.new("ShaderNodeMixShader")

    geom = nt.nodes.new("ShaderNodeNewGeometry")
    voronoi = nt.nodes.new("ShaderNodeTexVoronoi")
    voronoi.voronoi_dimensions = "4D"
    voronoi.feature = "SMOOTH_F1"
    voronoi.inputs["Scale"].default_value = scale
    voronoi.inputs["Smoothness"].default_value = 0.6
    drv = voronoi.inputs["W"].driver_add("default_value").driver
    drv.expression = f"frame * {speed / 30.0:.4f}"
    nt.links.new(geom.outputs["Position"], voronoi.inputs["Vector"])

    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.inputs["From Min"].default_value = 0.0
    mr.inputs["From Max"].default_value = 0.3
    mr.inputs["To Min"].default_value = 1.0
    mr.inputs["To Max"].default_value = 0.0
    nt.links.new(voronoi.outputs["Distance"], mr.inputs["Value"])

    power = nt.nodes.new("ShaderNodeMath")
    power.operation = "POWER"
    power.inputs[1].default_value = 3.0
    nt.links.new(mr.outputs["Result"], power.inputs[0])

    nt.links.new(power.outputs[0], mix.inputs["Fac"])
    nt.links.new(tr.outputs[0], mix.inputs[1])
    nt.links.new(em.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs["Surface"])

    if hasattr(mat, "surface_render_method"):
        mat.surface_render_method = "BLENDED"
    obj.data.materials.append(mat)
    if hasattr(obj, "visible_shadow"):
        obj.visible_shadow = False
    obj["clipguard_ignore"] = 1
    return obj


def set_underwater_world(scene, color: str = DEFAULT_FOG_COLOR, strength: float = 0.6):
    """Tint the world background to match the fog color so distant geometry fades smoothly."""
    world = scene.world or bpy.data.worlds.new("UW_World")
    scene.world = world
    world.use_nodes = True
    bg = next((n for n in world.node_tree.nodes if n.type == "BACKGROUND"), None)
    if bg:
        c = _hex_to_linear_rgba(color)
        bg.inputs["Color"].default_value = (c[0] * strength, c[1] * strength, c[2] * strength, 1.0)
        bg.inputs["Strength"].default_value = 1.0
    return world


def add_seabed_sand(
    root,
    center,
    size: float = 70.0,
    z: float = 0.0,
    color_light: str = "#8C7552",
    color_dark: str = "#5E5038",
    pebble_count: int = 220,
    seed: int = 11,
):
    """Build a procedural rippled sand seabed with soft dunes and scattered pebbles.

    Returns `(seabed_obj, pebbles_obj)`.
    """
    rng = random.Random(seed)
    bpy.ops.mesh.primitive_grid_add(
        x_subdivisions=220,
        y_subdivisions=220,
        size=size,
        location=Vector(center) + Vector((0.0, 0.0, z)),
    )
    seabed = bpy.context.object
    seabed.name = "UW_Seabed"
    for col in list(seabed.users_collection):
        col.objects.unlink(seabed)
    _link_object(seabed, root)

    tex_ripples = bpy.data.textures.new("UW_Ripples", "WOOD")
    tex_ripples.wood_type = "BANDNOISE"
    tex_ripples.noise_basis_2 = "SIN"
    tex_ripples.turbulence = 6.0
    tex_ripples.noise_scale = 0.9
    disp1 = seabed.modifiers.new("Ripples", "DISPLACE")
    disp1.texture = tex_ripples
    disp1.strength = 0.05
    disp1.texture_coords = "GLOBAL"

    tex_dunes = bpy.data.textures.new("UW_Dunes", "CLOUDS")
    tex_dunes.noise_scale = 6.0
    disp2 = seabed.modifiers.new("Dunes", "DISPLACE")
    disp2.texture = tex_dunes
    disp2.strength = 0.45
    disp2.texture_coords = "GLOBAL"

    for poly in seabed.data.polygons:
        poly.use_smooth = True

    mat = bpy.data.materials.new("UW_Sand")
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    bsdf.inputs["Roughness"].default_value = 0.95

    geom = nt.nodes.new("ShaderNodeNewGeometry")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 0.35
    noise.inputs["Detail"].default_value = 6.0
    nt.links.new(geom.outputs["Position"], noise.inputs["Vector"])

    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = _hex_to_linear_rgba(color_dark)
    ramp.color_ramp.elements[1].color = _hex_to_linear_rgba(color_light)
    nt.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])

    wave = nt.nodes.new("ShaderNodeTexWave")
    wave.inputs["Scale"].default_value = 1.6
    wave.inputs["Distortion"].default_value = 4.0
    nt.links.new(geom.outputs["Position"], wave.inputs["Vector"])

    grain = nt.nodes.new("ShaderNodeTexNoise")
    grain.inputs["Scale"].default_value = 60.0
    nt.links.new(geom.outputs["Position"], grain.inputs["Vector"])

    bump1 = nt.nodes.new("ShaderNodeBump")
    bump1.inputs["Strength"].default_value = 0.35
    nt.links.new(wave.outputs["Fac"], bump1.inputs["Height"])

    bump2 = nt.nodes.new("ShaderNodeBump")
    bump2.inputs["Strength"].default_value = 0.25
    nt.links.new(grain.outputs["Fac"], bump2.inputs["Height"])
    nt.links.new(bump1.outputs["Normal"], bump2.inputs["Normal"])
    nt.links.new(bump2.outputs["Normal"], bsdf.inputs["Normal"])
    seabed.data.materials.append(mat)

    peb_mesh = bpy.data.meshes.new("UW_Pebbles")
    bm = bmesh.new()
    for _ in range(pebble_count):
        r = rng.uniform(0.02, 0.18) * (3.0 if rng.random() < 0.06 else 1.0)
        pos = Vector(center) + Vector((rng.uniform(-size * 0.35, size * 0.35), rng.uniform(-size * 0.35, size * 0.35), z))
        ret = bmesh.ops.create_icosphere(bm, subdivisions=1, radius=r, matrix=Matrix.Translation(pos))
        for v in ret["verts"]:
            v.co = pos + (v.co - pos) * Vector((rng.uniform(0.7, 1.4), rng.uniform(0.7, 1.4), rng.uniform(0.35, 0.8)))
    bm.to_mesh(peb_mesh)
    bm.free()

    pebbles = bpy.data.objects.new("UW_Pebbles", peb_mesh)
    _link_object(pebbles, root)
    mat_peb = bpy.data.materials.new("UW_PebbleMat")
    mat_peb.use_nodes = True
    bsdf_p = mat_peb.node_tree.nodes["Principled BSDF"]
    bsdf_p.inputs["Base Color"].default_value = _hex_to_linear_rgba("#4A4438")
    bsdf_p.inputs["Roughness"].default_value = 0.85
    pebbles.data.materials.append(mat_peb)
    pebbles["clipguard_ignore"] = 1
    return seabed, pebbles


def add_contact_shadow(root, center, size: tuple = (8.0, 16.0), z_offset: float = 0.02, strength: float = 0.75):
    """Place a soft radial contact-shadow decal underneath a large prop resting on the seabed."""
    bpy.ops.mesh.primitive_plane_add(size=1.0, location=Vector(center) + Vector((0.0, 0.0, z_offset)))
    obj = bpy.context.object
    obj.name = "UW_ContactShadow"
    obj.scale = (size[0], size[1], 1.0)
    for col in list(obj.users_collection):
        col.objects.unlink(obj)
    _link_object(obj, root)

    mat = bpy.data.materials.new("UW_ContactShadow")
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (0.0, 0.0, 0.0, 1.0)

    tc = nt.nodes.new("ShaderNodeTexCoord")
    grad = nt.nodes.new("ShaderNodeTexGradient")
    grad.gradient_type = "SPHERICAL"
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Location"].default_value = (-0.5, -0.5, 0.0)
    mp.inputs["Scale"].default_value = (2.0, 2.0, 1.0)
    nt.links.new(tc.outputs["Generated"], mp.inputs["Vector"])
    nt.links.new(mp.outputs["Vector"], grad.inputs["Vector"])

    mul = nt.nodes.new("ShaderNodeMath")
    mul.operation = "MULTIPLY"
    mul.inputs[1].default_value = strength
    nt.links.new(grad.outputs["Fac"], mul.inputs[0])
    nt.links.new(mul.outputs[0], bsdf.inputs["Alpha"])

    if hasattr(mat, "surface_render_method"):
        mat.surface_render_method = "BLENDED"
    obj.data.materials.append(mat)
    if hasattr(obj, "visible_shadow"):
        obj.visible_shadow = False
    obj["clipguard_ignore"] = 1
    return obj


def _get_or_create_light_shaft_material(color: str = "#8EE8FF", strength: float = 0.35):
    """Build a procedural soft-edged gradient emission material for volumetric-free light shafts."""
    mat = bpy.data.materials.get("UW_LightShaft")
    if mat:
        return mat
    mat = bpy.data.materials.new("UW_LightShaft")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = _hex_to_linear_rgba(color)
    em.inputs["Strength"].default_value = strength
    mix = nt.nodes.new("ShaderNodeMixShader")

    uv = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(uv.outputs["UV"], sep.inputs["Vector"])

    # Horizontal soft fade: 1 at U=0.5, 0 at U=0 and U=1
    sub = nt.nodes.new("ShaderNodeMath")
    sub.operation = "SUBTRACT"
    sub.inputs[1].default_value = 0.5
    nt.links.new(sep.outputs["X"], sub.inputs[0])
    ab = nt.nodes.new("ShaderNodeMath")
    ab.operation = "ABSOLUTE"
    nt.links.new(sub.outputs[0], ab.inputs[0])
    mr_x = nt.nodes.new("ShaderNodeMapRange")
    mr_x.inputs["From Min"].default_value = 0.0
    mr_x.inputs["From Max"].default_value = 0.5
    mr_x.inputs["To Min"].default_value = 1.0
    mr_x.inputs["To Max"].default_value = 0.0
    mr_x.interpolation_type = "SMOOTHSTEP"
    nt.links.new(ab.outputs[0], mr_x.inputs["Value"])

    # Vertical fade: brighter near top (V=1), fading gently toward bottom (V=0)
    mr_y = nt.nodes.new("ShaderNodeMapRange")
    mr_y.inputs["From Min"].default_value = 0.0
    mr_y.inputs["From Max"].default_value = 1.0
    mr_y.inputs["To Min"].default_value = 0.0
    mr_y.inputs["To Max"].default_value = 1.0
    mr_y.interpolation_type = "SMOOTHSTEP"
    nt.links.new(sep.outputs["Y"], mr_y.inputs["Value"])

    mul = nt.nodes.new("ShaderNodeMath")
    mul.operation = "MULTIPLY"
    nt.links.new(mr_x.outputs["Result"], mul.inputs[0])
    nt.links.new(mr_y.outputs["Result"], mul.inputs[1])

    nt.links.new(mul.outputs[0], mix.inputs["Fac"])
    nt.links.new(tr.outputs[0], mix.inputs[1])
    nt.links.new(em.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs["Surface"])

    if hasattr(mat, "surface_render_method"):
        mat.surface_render_method = "BLENDED"
    return mat


def add_light_shafts(
    scene,
    center,
    count: int = 6,
    radius: float = 7.0,
    z_base: float = -1.0,
    height: float = 22.0,
    width_range: tuple = (0.9, 1.8),
    tilt_degrees: float = 8.0,
    color: str = "#8EE8FF",
    strength: float = 0.35,
    seed: int = 19,
    root=None,
) -> list:
    """Create crossed-plane procedural light shafts around `center` (fast, zero-volume god rays)."""
    rng = random.Random(seed)
    mat = _get_or_create_light_shaft_material(color=color, strength=strength)
    c = Vector(center)
    out = []
    for i in range(count):
        w = rng.uniform(*width_range)
        mesh = bpy.data.meshes.new(f"UW_LightShaft_{i}")
        mesh.from_pydata([(-w / 2.0, 0.0, 0.0), (w / 2.0, 0.0, 0.0), (w / 2.0, 0.0, height), (-w / 2.0, 0.0, height)], [], [(0, 1, 2, 3)])
        uv_layer = mesh.uv_layers.new()
        for loop_idx, co in zip(range(4), ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))):
            uv_layer.data[loop_idx].uv = co
        mesh.materials.append(mat)

        angle = rng.uniform(0.0, 2.0 * math.pi)
        dist = radius * math.sqrt(rng.random())
        pos = c + Vector((math.cos(angle) * dist, math.sin(angle) * dist, 0.0))
        pos.z = z_base
        for tag, rot_z in (("a", 0.0), ("b", 90.0)):
            obj = bpy.data.objects.new(f"UW_LightShaft_{i}{tag}", mesh)
            _link_object(obj, root)
            obj.location = pos
            obj.rotation_euler = (
                math.radians(tilt_degrees),
                math.radians(tilt_degrees * 0.5),
                math.radians(rot_z + rng.uniform(-10.0, 10.0)),
            )
            if hasattr(obj, "visible_shadow"):
                obj.visible_shadow = False
            obj["clipguard_ignore"] = 1
            out.append(obj)
    return out


def add_local_volume_fog(
    scene,
    center,
    size: tuple = (18.0, 10.0, 6.0),
    density: float = 0.02,
    color: tuple = (0.35, 0.7, 0.75),
    anisotropy: float = 0.55,
    seabed_sink: float = 0.6,
    root=None,
):
    """Create a localized noisy volume cube that fades upward in Z (ideal for Cycles hero props).

    Sinking the base `seabed_sink` meters below `center.z` prevents a hard intersection seam on sand.
    """
    mesh = bpy.data.meshes.new("UW_LocalFog")
    verts = [(x, y, z) for x in (-0.5, 0.5) for y in (-0.5, 0.5) for z in (0.0, 1.0)]
    faces = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    mesh.from_pydata(verts, [], faces)

    obj = bpy.data.objects.new("UW_LocalFog", mesh)
    _link_object(obj, root)
    obj.location = Vector(center) - Vector((0.0, 0.0, seabed_sink))
    obj.scale = (size[0], size[1], size[2] + seabed_sink)

    mat = bpy.data.materials.new("UW_LocalFog")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out_node = nt.nodes.new("ShaderNodeOutputMaterial")
    vol = nt.nodes.new("ShaderNodeVolumePrincipled")
    vol.inputs["Color"].default_value = (*color, 1.0)
    vol.inputs["Anisotropy"].default_value = anisotropy

    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 2.5
    noise.inputs["Detail"].default_value = 3.0

    ramp_z = nt.nodes.new("ShaderNodeMapRange")
    ramp_z.inputs["From Min"].default_value = 0.0
    ramp_z.inputs["From Max"].default_value = 1.0
    ramp_z.inputs["To Min"].default_value = 1.0
    ramp_z.inputs["To Max"].default_value = 0.0

    mul1 = nt.nodes.new("ShaderNodeMath")
    mul1.operation = "MULTIPLY"
    mul2 = nt.nodes.new("ShaderNodeMath")
    mul2.operation = "MULTIPLY"
    mul2.inputs[1].default_value = density * 2.0

    nt.links.new(tc.outputs["Generated"], sep.inputs[0])
    nt.links.new(tc.outputs["Object"], noise.inputs["Vector"])
    nt.links.new(sep.outputs["Z"], ramp_z.inputs["Value"])
    nt.links.new(ramp_z.outputs["Result"], mul1.inputs[0])
    nt.links.new(noise.outputs["Fac"], mul1.inputs[1])
    nt.links.new(mul1.outputs[0], mul2.inputs[0])
    nt.links.new(mul2.outputs[0], vol.inputs["Density"])
    nt.links.new(vol.outputs[0], out_node.inputs["Volume"])

    mesh.materials.append(mat)
    if hasattr(obj, "visible_shadow"):
        obj.visible_shadow = False
    obj["clipguard_ignore"] = 1
    return obj


def apply_underwater_kit(
    scene,
    camera,
    frame_start: int,
    frame_end: int,
    root=None,
    caustic_materials=(),
    center=None,
    radius: float = 4.0,
    bubbles: bool = True,
    sun: bool = True,
    density: float = 0.035,
    bubble_origin=None,
    seabed_z: float = None,
) -> dict:
    """Apply the complete underwater FX kit to a submerged shot in a single call.

    `center` is the focal point of the shot (defaults to `radius` meters in front of `camera`).
    Returns a dict of created objects/counts.
    """
    center_vec = (
        Vector(center)
        if center is not None
        else camera.matrix_world.translation + (camera.matrix_world.to_3x3() @ Vector((0.0, 0.0, -radius)))
    )
    created = {}
    created["fog"] = add_camera_fog(scene, camera, frame_start, frame_end, density=density)
    created["particles"] = add_suspended_particles(
        "UW_Particles",
        root,
        center_vec,
        frame_start,
        frame_end,
        volume_size=(radius * 2.2, radius * 2.2, radius * 1.4),
    )
    if bubbles:
        b_orig = (
            Vector(bubble_origin)
            if bubble_origin is not None
            else camera.matrix_world.translation + (camera.matrix_world.to_3x3() @ Vector((0.0, -1.2, -3.0)))
        )
        created["bubbles"] = add_rising_bubbles(
            "UW_Bubbles",
            root,
            b_orig,
            frame_start,
            frame_end,
            area=(2.0, 1.5),
        )
    created["caustics_materials"] = add_surface_caustics(list(caustic_materials))
    if seabed_z is not None:
        created["caustics_decal"] = add_caustics_decal(root, Vector((center_vec.x, center_vec.y, seabed_z)))
    created["shadow_surface"] = add_caustic_shadow_surface(root, center_vec)
    set_underwater_world(scene)
    if sun:
        created["sun"] = add_underwater_sun(scene, root, frame_start, frame_end)
    created["camera_drift_channels"] = add_camera_drift(camera, frame_start, frame_end)
    if hasattr(scene.render, "use_motion_blur"):
        scene.render.use_motion_blur = True
    return created
