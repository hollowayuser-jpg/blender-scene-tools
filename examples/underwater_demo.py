# -*- coding: utf-8 -*-
"""Minimal standalone demo for underwater_kit.py.

Run headless from the repository root:
    blender -b --factory-startup --python examples/underwater_demo.py
    """

import os
import sys

import bpy
from mathutils import Vector

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_DIR not in sys.path:
      sys.path.insert(0, REPO_DIR)

import underwater_kit as uw  # noqa: E402


def build_demo():
      bpy.ops.wm.read_factory_settings(use_empty=True)
      scene = bpy.context.scene
      scene.frame_start = 1
      scene.frame_end = 120

    # Camera looking slightly down across the seabed
      cam_data = bpy.data.cameras.new("MainCam")
      cam = bpy.data.objects.new("MainCam", cam_data)
      scene.collection.objects.link(cam)
      cam.location = Vector((0.0, -7.0, 2.2))
      cam.rotation_euler = (Vector((0.0, 0.0, 0.8)) - cam.location).to_track_quat("-Z", "Y").to_euler()
      scene.camera = cam

    # Procedural seabed + simple hero prop
      seabed, _pebbles = uw.add_seabed_sand(root=None, center=Vector((0.0, 0.0, 0.0)), size=40.0)
      bpy.ops.mesh.primitive_monkey_add(size=1.4, location=(0.0, 0.0, 0.9))
      hero = bpy.context.object
      hero.name = "HeroProp"

    uw.add_contact_shadow(root=None, center=Vector((0.0, 0.0, 0.0)), size=(3.0, 3.0))
    uw.apply_underwater_kit(
              scene=scene,
              camera=cam,
              frame_start=1,
              frame_end=120,
              caustic_materials=[seabed.data.materials[0]],
              center=Vector((0.0, 0.0, 0.8)),
              radius=4.5,
              seabed_z=0.0,
    )
    print("Underwater demo scene built successfully.")


if __name__ == "__main__":
      build_demo()
  
