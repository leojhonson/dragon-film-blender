"""STEP 8. Sound. Puts every sound at its second, lays the music on top and keeps the loudest moment under the limit.

    python 08_sound.py             reads the sound/ folder, writes build/mix.wav (48 kHz, 26 seconds)

The sounds are NOT in this repo (they were made with ElevenLabs for our film). Put your own .wav files in sound/, stereo, 48 kHz:
  sea      calm waves, 28 s                      breath   slow breathing of a man, 14 s
  steps    boots in long grass, 7 s              wh1 wh2  two whistles, 3 s each
  rise     a deep rumble coming closer, 4 s      burst    water exploding upwards, 7 s
  roar     the dragon, 4.5 s                     pour     water running off, 12 s
  shake    a big wet animal shaking, 3 s         purr     a low, friendly growl, 7 s
  music    quiet and tense, then full after second 13, 28 s
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths
import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfiltfilt, fftconvolve, resample_poly
from fractions import Fraction

SR = 48000  # samples per second
D = 26.0  # seconds
N = int(D * SR)
t = np.arange(N) / SR
db = lambda x: 10 ** (x / 20)


def L(n):
    f = paths.ROOT + "sound/" + n + ".wav"
    if not os.path.exists(f):
        sys.exit("missing " + f + " (the list of sounds is at the top of this script)")
    sr, a = wavfile.read(f)
    return a.astype(np.float64)


# hp and lp cut away the deep or the high part of a sound
def hp(a, f, o=2):
    return sosfiltfilt(butter(o, f, "high", fs=SR, output="sos"), a, axis=0)


def lp(a, f, o=2):
    return sosfiltfilt(butter(o, f, "low", fs=SR, output="sos"), a, axis=0)


# spd plays a sound slower and deeper, or faster and higher
def spd(a, r):
    f = Fraction(1 / r).limit_denominator(60)
    return resample_poly(a, f.numerator, f.denominator, axis=0)


# norm brings a sound to a wanted loudness, in decibels
def norm(a, l, q=0.95):
    w = SR // 10
    e = np.sqrt(np.convolve((a**2).mean(1), np.ones(w) / w, "same"))
    return a * db(l) / np.quantile(e, q)


# env is a volume line: (second, decibels), (second, decibels), ...
def env(*p):
    p = np.array(p)
    return 10 ** (np.interp(t, p[:, 0], p[:, 1]) / 20)[:, None]


out = {}
rng = np.random.default_rng(1)
ir = (
    np.random.default_rng(2).standard_normal((int(2.6 * SR), 2))
    * np.exp(-np.arange(int(2.6 * SR)) / SR * 2.6)[:, None]
)
ir = lp(hp(ir, 180), 5200)
ir /= np.sqrt((ir**2).sum(0))


# rev adds the echo of open air
def rev(a, w):
    r = np.stack(
        [fftconvolve(np.r_[a[:, k], np.zeros(len(ir))], ir[:, k])[: len(a) + len(ir)] for k in (0, 1)], 1
    )
    r[: len(a)] = r[: len(a)] * w + a
    r[len(a) :] *= w
    return r


# put lays a sound into the film at second "at"
def put(nm, a, at, g=0.0, e=None, fi=0.02, fo=0.05, pan=0.0):
    a = a.copy()
    i, o = int(fi * SR), int(fo * SR)
    a[:i] *= np.linspace(0, 1, i)[:, None]
    a[-o:] *= np.linspace(1, 0, o)[:, None]
    b = np.zeros((N, 2))
    s = int(at * SR)
    u = max(0, -s)
    n = min(len(a) - u, N - max(s, 0))
    b[max(s, 0) : max(s, 0) + n] = a[u : u + n] * db(g)
    b[:, 0] *= min(1, 1 - pan)
    b[:, 1] *= min(1, 1 + pan)
    if e is not None:
        b *= e
    out[nm] = out.get(nm, 0) + b


sea = norm(hp(L("sea"), 60), -27)
put("sea", sea, 0, 0, env((0, 0), (13, 0), (14, -4), (22, -3), (26, -1)))
br = norm(hp(L("breath"), 170, 4), -26, 0.9)
put(
    "breath",
    br[: int(14 * SR)],
    -0.95,
    0,
    env((0, 3), (3, 1), (8, -1), (8.4, -14), (9.7, -14), (10.2, 0), (13.3, 1), (13.5, -60)),
    fi=0.05,
)
put(
    "breath",
    spd(br[int(0.2 * SR) : int(5 * SR)], 1.12),
    21.9,
    -3,
    env((21, -60), (22.3, -9), (23.6, 0), (26, 1)),
)
st = norm(hp(L("steps"), 110), -25, 0.97)
put("steps", st[: int(6.0 * SR)], 1.05, 0, env((0, 0), (5.9, 0), (7.2, -14)))
kn = st[int(1.2 * SR) : int(1.9 * SR)]
put("steps", spd(kn, 0.7), 7.1, -1)
w1 = norm(hp(L("wh1"), 500), -20)[int(0.45 * SR) : int(0.98 * SR)]
put(
    "whistle",
    rev(np.r_[spd(w1, 0.93) * np.linspace(1, 0.5, len(spd(w1, 0.93)))[:, None], np.zeros((SR, 2))], 0.16),
    8.25,
    0,
    pan=0.08,
)
put("whistle", rev(norm(hp(L("wh2"), 500), -19), 0.16), 8.62, 0, pan=0.08)
put("rise", norm(L("rise"), -15), 12.35, 0)
bu = norm(L("burst"), -9, 0.97)
put("burst", bu, 13.33, 0)
sub = np.sin(2 * np.pi * np.cumsum(34 + 26 * np.exp(-t[: SR * 2] * 5)) / SR) * np.exp(-t[: SR * 2] * 2.4)
put("burst", np.repeat(sub[:, None], 2, 1) * db(-10), 13.82)
put("roar", rev(norm(L("roar"), -13), 0.22), 14.0, 0)
put("roar", rev(spd(norm(L("roar"), -13), 0.8), 0.25), 14.05, -5)
po = norm(hp(L("pour"), 160), -19)
put("pour", po, 14.2, 0, env((14, -12), (14.7, 1), (17, -1), (19, -5), (22, -11), (26, -22)), fi=0.2, fo=0.3)
sh = norm(L("shake"), -14)
put("shake", sh, 18.62, 0)
put("shake", spd(sh, 0.86), 18.95, -5, pan=-0.2)
put("purr", norm(L("purr"), -15), 21.35, 0, fo=0.2)
m = L("music")
of = 1.22
put(
    "music",
    m,
    -of,
    0,
    env((0, 5), (8, 5), (12.5, 7), (13.6, 2), (14.2, -3.5), (16, -4.5), (22.7, -4.5), (26, 0)),
)
tail = m[int(4.2 * SR) : int(8.4 * SR)]
put("music", tail, 22.6, 9, env((22, -40), (23.4, 0), (25.4, 0), (26, -6)), fi=0.6)
gain = dict(sea=0, breath=0, steps=0, whistle=0, rise=1, burst=-3, roar=1, pour=0, shake=0, purr=1, music=5.5)
mix = sum(out[k] * db(gain[k]) for k in out)
mix[-int(0.12 * SR) :] *= np.linspace(1, 0, int(0.12 * SR))[:, None]


# limit turns the volume down just before a peak, so nothing crackles
def limit(x, c=0.80, la=240, rel=0.12):
    from scipy.ndimage import minimum_filter1d, uniform_filter1d

    p = np.abs(x).max(1)
    g = np.minimum(1, c / np.maximum(p, 1e-9))
    g = minimum_filter1d(g, 2 * la + 1)
    o = g.copy()
    k = np.exp(-1 / SR / rel)
    for i in range(1, len(o)):
        o[i] = min(g[i], 1 - (1 - o[i - 1]) * k)
    return x * uniform_filter1d(o, la)[:, None]


if __name__ == "__main__":
    for k in out:
        e = [
            20 * np.log10(np.sqrt(((out[k] * db(gain[k]))[i * SR : (i + 1) * SR] ** 2).mean()) + 1e-5)
            for i in range(26)
        ]
        print("%8s" % k, " ".join("%4d" % x if x > -70 else "   ." for x in e))
    pk = abs(mix).max()
    th = 0.6
    mix *= db(-2.2)
    y = limit(mix)
    wavfile.write(paths.BUILD + "mix.wav", SR, y.astype(np.float32))
    print("peak before", pk)
