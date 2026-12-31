"""STEP 3. From numbers to a rig you can pose.

    python 03_rig.py film      writes build/dragon_film_white.blend

  1. Makes the 199 bones, plus 12 orange rings ("Bend controls") that each turn four bones at once.
  2. Makes 16 meshes, grouped by what you would paint separately, all in plain white.
  3. Copies the skin weights from step 1 into vertex groups and rounds them so they still add up to one.
  4. Adds four test moves: Reference_pose, Fly, Roar and Face_test.
Open the .blend, click the rig, press Ctrl+Tab for Pose Mode and turn a ring. To move a leg by its wrist,
set the rig's custom property "Leg handles" to 1.
"""

import paths
import time

T0 = time.time()
import bpy
import numpy as np
from mathutils import Matrix, Vector, Quaternion
from studio import *
from load_shape import *
import poses
import materials

from scipy.spatial.transform import Rotation as Ro

q = paths.args("film")[0]
FILM = q != "light"
D = load(q)
reset()
sc = bpy.context.scene
sc.render.fps = 24
col = bpy.data.collections.new("Dragon")
sc.collection.children.link(col)
arm = bpy.data.armatures.new("Dragon_Rig")
ao = bpy.data.objects.new("Dragon_Rig", arm)
col.objects.link(ao)
bpy.context.view_layer.objects.active = ao
ao.show_in_front = True
arm.display_type = "STICK"
# ---- 1. bones. A bone needs a head, a tail and an "up" direction, so that every joint bends the same way.
bpy.ops.object.mode_set(mode="EDIT")
for n in D["names"]:
    h, t, p, up = D["bones"][n]
    b = arm.edit_bones.new(n)
    b.head = h
    b.tail = t
    b.align_roll(Vector(up))
    b.use_deform = True
    if p:
        b.parent = arm.edit_bones[p]
# one ring for every four bones: it adds its own turn to each of them (Copy Rotation, mixed AFTER)
nn, ns = D["nneck"], D["nsp"]
ctrl = []
for pre, cnt in (("neck", nn), ("spine", ns)):
    for g in range(cnt // 4):
        a = arm.edit_bones[f"{pre}_{g*4+1:02d}"]
        e = arm.edit_bones[f"{pre}_{g*4+4:02d}"]
        c = arm.edit_bones.new(f"bend_{pre}_{g+1}")
        off = (a.head + e.tail) / 2 + Vector((0, 0, 1.15))
        d = a.tail - a.head
        c.head = off
        c.tail = off + d
        c.roll = a.roll
        c.parent = a.parent
        c.use_deform = False
        ctrl.append((c.name, [f"{pre}_{g*4+i+1:02d}" for i in range(4)]))
# four handles for the paws: the leg reaches for them (inverse kinematics) when "Leg handles" is 1
grips = []
for kd in ("front", "hind"):
    for S in "LR":
        w = arm.edit_bones[f"{kd}_hand_{S}"]
        g = arm.edit_bones.new(f"grip_{kd}_{S}")
        g.head = w.head
        g.tail = w.head + Vector((0, -0.4, 0))
        g.roll = 0
        g.parent = arm.edit_bones[f"{kd}_shoulder_{S}"].parent
        g.use_deform = False
        grips.append((g.name, f"{kd}_lower_{S}"))
bpy.ops.object.mode_set(mode="OBJECT")
cu = bpy.data.meshes.new("bend_ring")
an = np.linspace(0, 2 * np.pi, 33)[:-1]
cu.from_pydata(
    [(0.5 * np.cos(x), 0.0, 0.5 * np.sin(x)) for x in an], [(i, (i + 1) % 32) for i in range(32)], []
)
ring = bpy.data.objects.new("bend_ring", cu)
hid = bpy.data.collections.new("Rig_shapes")
sc.collection.children.link(hid)
hid.objects.link(ring)
hid.hide_render = True
hid.hide_viewport = True
cc = arm.collections.new("Bend controls")
dc = arm.collections.new("Bones")
fc = arm.collections.new("Face and mane")
for b in arm.bones:
    if b.name.startswith("bend_"):
        cc.assign(b)
    elif b.name.startswith("grip_"):
        pass
    elif b.name.split("_")[0] in (
        "mane",
        "frill",
        "brow",
        "eye",
        "horn",
        "tongue",
        "chinfin",
        "crest",
        "jaw",
        "head",
        "whisker",
        "barbel",
        "ear",
        "lid",
        "nostril",
        "lip",
    ):
        fc.assign(b)
    else:
        dc.assign(b)
for c, bs in ctrl:
    pb = ao.pose.bones[c]
    pb.custom_shape = ring
    pb.custom_shape_scale_xyz = (2.4, 2.4, 2.4)
    pb.use_custom_shape_bone_size = False
    pb.custom_shape_translation = (0, 0, 0)
    pb.color.palette = "THEME01"
    pb.lock_location = (True,) * 3
    for bn in bs:
        k = ao.pose.bones[bn].constraints.new("COPY_ROTATION")
        k.name = "bend"
        k.target = ao
        k.subtarget = c
        k.owner_space = k.target_space = "LOCAL"
        k.mix_mode = "AFTER"
ao["Leg handles"] = 0.0
ao.id_properties_ui("Leg handles").update(
    min=0.0, max=1.0, description="1 = the legs reach for the four grip handles"
)
gc = arm.collections.new("Leg handles")
for g, lo in grips:
    gc.assign(arm.bones[g])
    pb = ao.pose.bones[g]
    pb.custom_shape = ring
    pb.custom_shape_scale_xyz = (0.5, 0.5, 0.5)
    pb.use_custom_shape_bone_size = False
    pb.color.palette = "THEME04"
    k = ao.pose.bones[lo].constraints.new("IK")
    k.name = "grip"
    k.target = ao
    k.subtarget = g
    k.chain_count = 2
    k.influence = 0.0
    dv = k.driver_add("influence").driver
    dv.type = "SUM"
    x = dv.variables.new()
    x.name = "x"
    x.targets[0].id = ao
    x.targets[0].data_path = '["Leg handles"]'
for pb in ao.pose.bones:
    pb.rotation_mode = "QUATERNION"
print("bones", len(arm.bones), time.time() - T0)
# ---- 2. meshes, grouped by what you would paint separately
GR = {
    "Dragon_Body": ["Body"],
    "Dragon_Head": ["Head"],
    "Dragon_Legs": ["Leg_"],
    "Dragon_Plates": ["Plate_"],
    "Dragon_Horns": ["Horn_"],
    "Dragon_Claws": ["Claw_"],
    "Dragon_Teeth": ["Tooth_"],
    "Dragon_Tongue": ["Tongue_"],
    "Dragon_Eyes": ["Eye_"],
    "Dragon_Eye_surface": ["Cornea_"],
    "Dragon_Fins": ["Fin_"],
    "Dragon_Mane": ["Mane"],
    "Dragon_Face_hair": ["Tuft"],
    "Dragon_Whiskers": ["Whisker_"],
    "Dragon_Pearl": ["Pearl_"],
    "Dragon_Back_fur": ["Fur_back"],
}
for on, pre in GR.items():
    ps = [p for p in D["parts"] if any(p["name"].startswith(x) for x in pre)]
    if not ps:
        continue
    o = np.cumsum([0] + [len(p["v"]) for p in ps])
    v = np.vstack([p["v"] for p in ps])
    f = np.vstack(
        [(p["f"] if p["f"].shape[1] == 4 else np.c_[p["f"], p["f"][:, 2]]) + k for p, k in zip(ps, o)]
    )
    wi = np.vstack([p["wi"] for p in ps])
    ww = np.vstack([p["ww"] for p in ps])
    me, lv = mesh(on, v, f)
    mk = list(dict.fromkeys("Scales" if p["mat"] == "Body" else p["mat"] for p in ps))
    [me.materials.append(materials.make(x, FILM, white=True)) for x in mk]
    me.polygons.foreach_set(
        "material_index",
        np.concatenate(
            [np.full(len(p["f"]), mk.index("Scales" if p["mat"] == "Body" else p["mat"])) for p in ps]
        ).astype(np.int32),
    )
    if all("c" in p for p in ps):
        ca = me.color_attributes.new(
            name="Color", type="BYTE_COLOR" if not FILM else "FLOAT_COLOR", domain="POINT"
        )
        ca.data.foreach_set(
            "color", np.c_[np.vstack([p["c"] for p in ps]), np.ones(len(v))].astype(np.float32).ravel()
        )
        me.color_attributes.active_color = ca
        me.color_attributes.render_color_index = 0
    if FILM and on in ("Dragon_Head", "Dragon_Legs", "Dragon_Plates", "Dragon_Horns", "Dragon_Body"):
        me.attributes.new("rest", "FLOAT_VECTOR", "POINT").data.foreach_set(
            "vector", v.astype(np.float32).ravel()
        )
    if on == "Dragon_Head":
        me.attributes.new("wet", "FLOAT", "POINT").data.foreach_set("value", ps[0]["wet"].astype(np.float32))
    if all("uv" in p for p in ps):
        uv = np.vstack([p["uv"] for p in ps]).astype(np.float32)
        ul = me.uv_layers.new(name="UVMap")
        lu = uv[lv]
    if all("uv" in p for p in ps):
        if on == "Dragon_Body":  # the seam runs along the belly: let it wrap
            ls_ = np.zeros(len(me.polygons), np.int32)
            me.polygons.foreach_get("loop_start", ls_)
            pi_ = np.repeat(np.arange(len(ls_)), np.diff(np.r_[ls_, len(lu)]))
            mxu = np.maximum.reduceat(lu[:, 0], ls_)[pi_]
            lu[:, 0] += mxu - lu[:, 0] > 0.5
        ul.data.foreach_set("uv", lu.ravel())
    ob = bpy.data.objects.new(on, me)
    col.objects.link(ob)
    ob.parent = ao
    # ---- 3. weights into vertex groups, in 255 steps
    lev = np.round(ww * 255).astype(int)
    # keep the four weights summing to one after rounding
    lev[:, 0] += 255 - lev.sum(1)
    vi = np.repeat(np.arange(len(v))[:, None], 4, 1)
    m = lev > 0
    key = wi[m] * 256 + lev[m]
    vv = vi[m]
    od = np.argsort(key, kind="stable")
    key = key[od]
    vv = vv[od]
    cut = np.flatnonzero(np.diff(key)) + 1
    vg = {}
    for a, b in zip(np.r_[0, cut], np.r_[cut, len(key)]):
        k = int(key[a])
        bi = k // 256
        l = k % 256
        if l == 0:
            bi -= 1
            l = 256
        nm = D["names"][bi]
        g = vg.get(nm) or vg.setdefault(nm, ob.vertex_groups.new(name=nm))
        g.add(vv[a:b].tolist(), l / 255, "ADD")
    ob.modifiers.new("Rig", "ARMATURE").object = ao
    if on == "Dragon_Body":
        p = ps[0]
        for an_, k in (("belly", "belly"), ("scale_tip", "tip")):
            at = me.attributes.new(an_, "FLOAT", "POINT")
            at.data.foreach_set("value", p[k].astype(np.float32))
print("meshes", time.time() - T0)
# ---- 4. test moves: dragon/poses.py works out the turn of every bone, here it only becomes keyframes
po = poses.Poser(D)
rest = {n: np.array(arm.bones[n].matrix_local.to_3x3()) for n in D["names"]}
ao.animation_data_create()
for clip, N in poses.CLIPS.items():
    act = bpy.data.actions.new(clip)
    act.use_fake_user = True
    ao.animation_data.action = act
    loop = clip != "Roar"
    fr = np.arange(0, N + 1, 2)
    Q = np.zeros((len(fr), len(D["names"]), 4))
    TT = np.zeros((len(fr), 3))
    for i, x in enumerate(fr):
        L_, t = poses.frame(po, clip, (x / N) % 1.0 if loop else x / N)
        for j, n in enumerate(D["names"]):
            M = rest[n].T @ L_[j] @ rest[n]
            k = Ro.from_matrix(M).as_quat()
            k = np.array([k[3], k[0], k[1], k[2]])
            Q[i, j] = k if i == 0 or k @ Q[i - 1, j] >= 0 else -k
        TT[i] = rest["root"].T @ t
    ao.pose.bones["root"].keyframe_insert("location", frame=1)
    ao.pose.bones["root"].keyframe_insert("rotation_quaternion", frame=1)
    sl = act.slots[0]
    bag = act.layers[0].strips[0].channelbag(sl)
    bag.fcurves.clear()

    def fc_(path, idx, vals, grp):
        c = bag.fcurves.new(path, index=idx, group_name=grp)
        c.keyframe_points.add(len(fr))
        c.keyframe_points.foreach_set("co", np.stack([fr + 1.0, vals], 1).ravel().astype(np.float32))
        c.keyframe_points.foreach_set("interpolation", [1] * len(fr))
        c.update()

    for j, n in enumerate(D["names"]):
        if np.abs(Q[:, j] - np.array([1, 0, 0, 0])).max() < 1e-5:
            continue
        for c in range(4):
            fc_(f'pose.bones["{n}"].rotation_quaternion', c, Q[:, j, c], n)
    for c in range(3):
        fc_('pose.bones["root"].location', c, TT[:, c], "root")
    act.use_frame_range = True
    act.frame_start = 1
    act.frame_end = N + 1
    act.use_cyclic = loop
ao.animation_data.action = bpy.data.actions["Reference_pose"]
sc.frame_start = 1
sc.frame_end = 121
sc.frame_set(1)
print("clips", time.time() - T0)
bpy.ops.wm.save_as_mainfile(filepath=f"{paths.BUILD}dragon_{q}_white.blend", compress=False)
print("saved", time.time() - T0)
