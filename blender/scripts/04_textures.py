"""STEP 4. Colour. Paints the dragon from the same formulas that made its shape, then wakes up the materials.

    python 04_textures.py film     writes build/dragon_film.blend, and a packed copy in assets/characters/
    python 04_textures.py light    also exports assets/characters/dragon_light.glb

  1. The skin picture is 4096 x 8192. Each pixel asks the scale formula "which scale am I on, and where on it?",
     so the red edges and dark lines sit exactly on the real, raised scales (dragon/paint.py).
  2. The eye is a 1024 x 1024 picture: fibres, a slit pupil, a thin purple ring.
  3. Head, legs, horns and hair carry their colour on the points themselves, from step 1.
  4. dragon/materials.py adds the skin: light that goes a little way in, pores, a clear wet eye, fins that let light through.
The wet look (water film, beads, little streams) comes later, in film/water_look.py, because only the film dragon is wet.
"""

import paths
import sys
import bpy
import paint
import body
import materials

if __name__ == "__main__":
    q = paths.args("film")[0]
    film = q != "light"
    print("painting, about two minutes")
    paint.eyetex()
    if film:
        paint.bodytex(4096, 8192, None, "film")
    else:
        paint.bodytex(2048, 8192, (130, body.BR / 5), "light")
    bpy.ops.wm.open_mainfile(filepath=f"{paths.BUILD}dragon_{q}_white.blend")
    for kind, name in materials.NAMES.items():
        if name in bpy.data.materials:
            materials.make(kind, film)
    bpy.ops.wm.save_as_mainfile(filepath=f"{paths.BUILD}dragon_{q}.blend", compress=False)
    if film:
        out = paths.ASSETS + "characters/dragon.blend"
        paths.pack(out)
        bpy.ops.wm.save_as_mainfile(filepath=out, compress=True, copy=True)
        sys.exit()
    # a .glb has no Blender rings or handles: only bones, skin, colours and the four test moves
    ao = bpy.data.objects["Dragon_Rig"]
    ao.animation_data.action = None
    for b in ao.pose.bones:
        b.matrix_basis.identity()
    bpy.ops.object.select_all(action="DESELECT")
    for o in bpy.data.collections["Dragon"].objects:
        o.select_set(True)
    bpy.ops.export_scene.gltf(
        filepath=paths.ASSETS + "characters/dragon_light.glb",
        use_selection=True,
        export_def_bones=True,
        export_animations=True,
        export_animation_mode="ACTIONS",
        export_force_sampling=True,
        export_frame_step=2,
        export_optimize_animation_size=True,
        export_yup=True,
        export_skins=True,
        export_influence_nb=4,
        export_attributes=False,
        export_vertex_color="ACTIVE",
        export_image_format="AUTO",
        export_materials="EXPORT",
        export_apply=False,
    )
