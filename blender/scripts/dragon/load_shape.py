import bpy
import paths
import pickle
import numpy as np


def mesh(name, v, f):
    """makes a Blender mesh from plain arrays, quickly"""
    me = bpy.data.meshes.new(name)
    f = np.array(f)
    if f.shape[1] == 4:  # a triangle stored as a quad: move the doubled corner to the end
        for k in (0, 1, 3):
            b = (f[:, k] == f[:, (k + 1) % 4]) & (f[:, 2] != f[:, 3])
            f[b] = np.roll(f[b], 2 - k, 1)
    tri = f[:, 2] == f[:, 3] if f.shape[1] == 4 else np.ones(len(f), bool)
    ls = np.where(tri, 3, 4) if f.shape[1] == 4 else np.full(len(f), 3)
    mask = np.ones(f.shape, bool)
    if f.shape[1] == 4:
        mask[:, 3] = ~tri
    loops = f[mask]
    me.vertices.add(len(v))
    me.vertices.foreach_set("co", v.ravel().astype(np.float32))
    me.loops.add(len(loops))
    me.loops.foreach_set("vertex_index", loops.astype(np.int32))
    me.polygons.add(len(f))
    me.polygons.foreach_set("loop_start", np.concatenate([[0], np.cumsum(ls)[:-1]]).astype(np.int32))
    me.update(calc_edges=True)
    me.shade_smooth()
    return me, loops


def load(q):
    """reads the numbers that step 1 saved"""
    return pickle.load(open(paths.shape(q), "rb"))


def simple(D, mat, skip=()):
    """shows the shape without bones, for a first look"""
    for p in D["parts"]:
        if any(p["name"].startswith(s) for s in skip):
            continue
        me, _ = mesh(p["name"], p["v"], p["f"])
        me.materials.append(mat)
        bpy.context.scene.collection.objects.link(bpy.data.objects.new(p["name"], me))
