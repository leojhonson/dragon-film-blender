"""Small repairs of the dragon for close shots: the root of every cheek and jaw plate goes cleanly under the skin instead of skimming through it."""

from blender_tools import *
from scipy.spatial import cKDTree


def ss(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def plates(D):
    P = [p for p in D["parts"] if p["name"].startswith("Plate")]
    me = bpy.data.objects["Dragon_Plates"].data
    n = len(me.vertices)
    co = np.zeros((n, 3), np.float32)
    me.vertices.foreach_get("co", co.ravel())
    big = np.concatenate([p["v"] for p in P])
    assert len(big) == n and np.abs(big - co).max() < 2e-3, (len(big), n)
    H = [p for p in D["parts"] if p["name"] == "Head"][0]
    v, f = H["v"], H["f"]
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    N = np.zeros_like(v)
    for i in range(3):
        np.add.at(N, f[:, i], fn)
    N /= np.linalg.norm(N, axis=1)[:, None] + 1e-12
    T = cKDTree(v)
    q = np.argmax(v[:, 0])
    N *= np.sign(N[q, 0])
    a = me.attributes["Color"]
    col = np.zeros((n, 4), np.float32)
    a.data.foreach_get("color", col.ravel())
    o = 0
    for p in P:
        m = len(p["v"])
        s_ = slice(o, o + m)
        o += m
        if m < 3000:
            continue
        x = co[s_].astype(float)
        g_ = p["f"]
        e1 = x[g_[:, 2]] - x[g_[:, 0]]
        e2 = x[g_[:, 3]] - x[g_[:, 1]]
        fq = np.cross(e1, e2)
        nv = np.zeros_like(x)
        [np.add.at(nv, g_[:, j], fq) for j in range(4)]
        nv /= np.linalg.norm(nv, axis=1)[:, None] + 1e-12
        nv *= np.sign((x[g_].mean(1) * fq).sum()) or 1.0
        r0 = x[:32].mean(0)
        ax = x[-32:].mean(0) - r0
        u = (x - r0) @ ax / (ax @ ax)
        co[s_] = (
            x + nv * (0.0042 * ss(0.45, 0.80, u))[:, None]
        )  # thin tips get a little body, so the two sides no longer cross
        if not ("_jaw_" in p["name"] or "_frill_" in p["name"]):
            continue
        x = co[s_].astype(float)
        k = T.query(x, k=24)[1]
        q = v[k].mean(1)
        nr = N[k].mean(1)
        nr /= np.linalg.norm(nr, axis=1)[:, None]
        r0 = x[:32].mean(0)
        ax = x[-32:].mean(0) - r0
        L = np.linalg.norm(ax)
        u = ((x - r0) @ (ax / L)) / L
        jaw = "_jaw_" in p["name"]
        s = ((x - q) * nr).sum(1)
        g = (
            (0.030 * ss(0.42, 0.72, u) - 0.022 * (1 - ss(0.10, 0.42, u)))
            if jaw
            else -0.016 * (1 - ss(0.0, 0.03, s)) * (1 - ss(0.3, 0.7, u))
        )
        co[s_] = x + nr * np.asarray(g)[:, None]
        s2 = s + g
        w = (1 - ss(0.004, 0.034, s2))[:, None] * (1 - ss(0.55, 0.9, u))[:, None]
        hc = H["c"][k].mean(1)
        col[s_, :3] = col[s_, :3] * (1 - w) + hc * w
    me.vertices.foreach_set("co", co.ravel())
    a.data.foreach_set("color", col.ravel())
    me.update()
