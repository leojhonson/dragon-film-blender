// Evening sky for the film. Lobe-modelled cumulus (signed distance grid) + billow displacement, sun/sky optical-depth
// volumes, multi-octave scattering, torn high veils, sea haze with cloud shafts.   g++ -O3 -march=native -ffast-math
// -pthread sky.cpp -o sky make_sky.py compiles and runs this for you:  sky bake 8192 4096  writes sky.bin in the
// current folder
#include <cstdio>
#include <cmath>
#include <vector>
#include <thread>
#include <atomic>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>
#include <immintrin.h>
using namespace std;
typedef float F;
struct V {
  F x, y, z;
  V(F a = 0) : x(a), y(a), z(a) {}
  V(F a, F b, F c) : x(a), y(b), z(c) {}
};
static inline V operator+(V a, V b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
static inline V operator-(V a, V b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
static inline V operator*(V a, V b) { return {a.x * b.x, a.y * b.y, a.z * b.z}; }
static inline V operator*(V a, F s) { return {a.x * s, a.y * s, a.z * s}; }
static inline F dot(V a, V b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline V norm(V a) { return a * (1 / sqrtf(dot(a, a))); }
static inline V vexp(V a) { return {expf(a.x), expf(a.y), expf(a.z)}; }
static inline F clampf(F x, F a, F b) { return x < a ? a : x > b ? b : x; }
static inline F lerp(F a, F b, F t) { return a + (b - a) * t; }
static inline V mixv(V a, V b, F t) { return a + (b - a) * t; }
static inline F ss(F a, F b, F x) {
  x = clampf((x - a) / (b - a), 0, 1);
  return x * x * (3 - 2 * x);
}
const F PI = 3.14159265f, D2R = PI / 180;
static inline uint32_t H(int x, int y, int z) {
  uint32_t h = (uint32_t)x * 374761393u + (uint32_t)y * 668265263u + (uint32_t)z * 1274126177u;
  h = (h ^ (h >> 13)) * 1274126177u;
  h ^= h >> 16;
  h *= 2246822519u;
  return h ^ (h >> 13);
}
static inline F R(int x, int y, int z) { return (H(x, y, z) & 0xffffff) / 16777216.f; }
template <class G>
void par(int n, G g) {
  atomic<int> i{0};
  vector<thread> t;
  int T = min(4u, thread::hardware_concurrency());
  for (int k = 0; k < T; k++)
    t.emplace_back([&] {
      int a;
      while ((a = i++) < n) g(a);
    });
  for (auto& x : t) x.join();
}
// ---------- noise volumes ----------
F gn(F x, F y, F z, int per) {
  int i = floorf(x), j = floorf(y), k = floorf(z);
  F f = x - i, g = y - j, h = z - k;
  auto w = [&](int a) { return ((a % per) + per) % per; };
  auto gr = [&](int a, int b, int c, F dx, F dy, F dz) {
    uint32_t q = H(w(a), w(b) + 91, w(c) + 17) & 15;
    F u = q < 8 ? dx : dy, v = q < 4 ? dy : (q == 12 || q == 14 ? dx : dz);
    return ((q & 1) ? -u : u) + ((q & 2) ? -v : v);
  };
  F u = f * f * f * (f * (f * 6 - 15) + 10), v = g * g * g * (g * (g * 6 - 15) + 10),
    t = h * h * h * (h * (h * 6 - 15) + 10);
  return lerp(lerp(lerp(gr(i, j, k, f, g, h), gr(i + 1, j, k, f - 1, g, h), u),
                   lerp(gr(i, j + 1, k, f, g - 1, h), gr(i + 1, j + 1, k, f - 1, g - 1, h), u), v),
              lerp(lerp(gr(i, j, k + 1, f, g, h - 1), gr(i + 1, j, k + 1, f - 1, g, h - 1), u),
                   lerp(gr(i, j + 1, k + 1, f, g - 1, h - 1), gr(i + 1, j + 1, k + 1, f - 1, g - 1, h - 1), u), v),
              t);
}
F worley(F x, F y, F z, int per) {
  int i = floorf(x), j = floorf(y), k = floorf(z);
  F d = 9;
  for (int a = -1; a < 2; a++)
    for (int b = -1; b < 2; b++)
      for (int c = -1; c < 2; c++) {
        int p = ((i + a) % per + per) % per, q = ((j + b) % per + per) % per, r = ((k + c) % per + per) % per;
        F dx = i + a + R(p, q, r) - x, dy = j + b + R(p + 57, q, r) - y, dz = k + c + R(p, q + 113, r) - z;
        d = min(d, dx * dx + dy * dy + dz * dz);
      }
  return d;
}
struct Vol {
  int n;
  vector<F> v;
  F s(F x, F y, F z) const {
    x *= n;
    y *= n;
    z *= n;
    int i = (int)floorf(x), j = (int)floorf(y), k = (int)floorf(z);
    F f = x - i, g = y - j, h = z - k;
    int m = n - 1, i1 = (i + 1) & m, j1 = (j + 1) & m, k1 = (k + 1) & m;
    i &= m;
    j &= m;
    k &= m;
    const F *a = &v[(size_t)(k * n + j) * n], *b = &v[(size_t)(k * n + j1) * n], *c = &v[(size_t)(k1 * n + j) * n],
            *d = &v[(size_t)(k1 * n + j1) * n];
    return lerp(lerp(lerp(a[i], a[i1], f), lerp(b[i], b[i1], f), g),
                lerp(lerp(c[i], c[i1], f), lerp(d[i], d[i1], f), g), h);
  }
};
Vol BIL{128}, FBM{128}, WX{64}, WY{64}, WZ{64};  // billows (rounded, inverted worley), perlin fbm, warp vectors
void mkNoise() {
  for (Vol* q : {&BIL, &FBM, &WX, &WY, &WZ}) q->v.resize((size_t)q->n * q->n * q->n);
  par(128, [&](int k) {
    for (int j = 0; j < 128; j++)
      for (int i = 0; i < 128; i++) {
        F x = (i + .5f) / 128, y = (j + .5f) / 128, z = (k + .5f) / 128;
        auto b = [&](int f) {
          F d = worley(x * f + f * .37f, y * f, z * f, f);
          return 1 - min(1.f, d * 1.15f);
        };  // 1-d^2 : round puffs with sharp creases
        size_t q = ((size_t)k * 128 + j) * 128 + i;
        BIL.v[q] = b(4) * .56f + b(8) * .29f + b(16) * .15f;
        F p = 0, a = .5f;
        for (int o = 0, f = 4; o < 4; o++, f *= 2, a *= .52f) p += a * gn(x * f, y * f, z * f, f);
        FBM.v[q] = p;
      }
  });
  par(64, [&](int k) {
    for (int j = 0; j < 64; j++)
      for (int i = 0; i < 64; i++) {
        F x = (i + .5f) / 64, y = (j + .5f) / 64, z = (k + .5f) / 64;
        size_t q = ((size_t)k * 64 + j) * 64 + i;
        auto P = [&](F a, F b, F c) { return gn(a * 4, b * 4, c * 4, 4) + .5f * gn(a * 8 + .5f, b * 8, c * 8, 8); };
        const F e = .01f;  // curl of (P1,P2,P3)
        auto P2 = [&](F a, F b, F c) { return P(a + .31f, b + .77f, c + .13f); };
        auto P3 = [&](F a, F b, F c) { return P(a + .67f, b + .21f, c + .51f); };
        F s = .12f / (2 * e);
        WX.v[q] = ((P3(x, y + e, z) - P3(x, y - e, z)) - (P2(x, y, z + e) - P2(x, y, z - e))) * s;
        WY.v[q] = ((P(x, y, z + e) - P(x, y, z - e)) - (P3(x + e, y, z) - P3(x - e, y, z))) * s;
        WZ.v[q] = ((P2(x + e, y, z) - P2(x - e, y, z)) - (P(x, y + e, z) - P(x, y - e, z))) * s;
      }
  });
}
// ---------- sun, atmosphere ----------
V SUN, SUNLOW;
const F RE = 6360e3, RA = 6420e3;
const V BRl(5.8e-6, 13.5e-6, 33.1e-6), BO(0.65e-6, 1.881e-6, 0.085e-6);
const F BM = 7e-6, HR = 8000, HM = 1500;
F isect(V o, V d, F r) {
  F b = dot(o, d), c = dot(o, o) - r * r, q = b * b - c;
  return q < 0 ? -1 : -b + sqrtf(q);
}
V transR(F h, F mu) {
  V o(0, RE + h, 0), d(sqrtf(max(0.f, 1 - mu * mu)), mu, 0);
  F L = isect(o, d, RA);
  if (L < 0) return V(1);
  int n = 40;
  F s = L / n, r = 0, m = 0, z = 0;
  for (int i = 0; i < n; i++) {
    V p = o + d * (s * (i + .5f));
    F y = sqrtf(dot(p, p)) - RE;
    if (y < -200) return V(0);
    r += expf(-y / HR) * s;
    m += expf(-y / HM) * s;
    z += max(0.f, 1 - fabsf(y - 25000) / 15000) * s;
  }
  return vexp((BRl * r + V(BM * 1.1f * m) + BO * z) * -1);
}
V TL[65];
void mkT() {
  for (int i = 0; i <= 64; i++) TL[i] = transR(60000.f * (i / 64.f) * (i / 64.f), SUNLOW.y);
}
V tsun(F h) {
  F x = sqrtf(clampf(h / 60000, 0, 1)) * 64;
  int i = min(63, (int)x);
  return mixv(TL[i], TL[i + 1], x - i);
}
V atmos(V d, F maxd, V& T) {
  V o(0, RE + 20, 0);
  F L = min(isect(o, d, RA), maxd);
  const int n = 28;
  V S(0);
  T = V(1);
  F mu = dot(d, SUN);
  F pr = 3 / (16 * PI) * (1 + mu * mu), gm = .74f,
    pm = 3 / (8 * PI) * ((1 - gm * gm) * (1 + mu * mu)) / ((2 + gm * gm) * powf(1 + gm * gm - 2 * gm * mu, 1.5f));
  F prev = 0;
  for (int i = 0; i < n; i++) {
    F q = (i + 1.f) / n, t1 = L * q * q, t = (prev + t1) / 2, s = t1 - prev;
    prev = t1;
    V p = o + d * t;
    F h = max(0.f, sqrtf(dot(p, p)) - RE);
    F r = expf(-h / HR), m = expf(-h / HM), z = max(0.f, 1 - fabsf(h - 25000) / 15000);
    V e = BRl * r + V(BM * 1.1f * m) + BO * z;
    V Ts = tsun(h);
    V sc = (BRl * (r * pr) + V(BM * m * pm)) * Ts;
    V ms = (BRl * r + V(BM * m)) * V(.80, .86, .95) * (.040f * (.35f + .65f * Ts.y));
    V st = vexp(e * -s), in = sc + ms;
    S = S + T * V(in.x * (1 - st.x) / max(e.x, 1e-12f), in.y * (1 - st.y) / max(e.y, 1e-12f),
                  in.z * (1 - st.z) / max(e.z, 1e-12f));
    T = T * st;
  }
  return S * 20.f * mixv(V(.74, .66, .50), V(3.1, 3.1, 2.6), ss(.52f, .95f, d.y));
}  // the unseen upper dome is lifted: it is the cool fill light // evening white balance: slate, not cobalt
// ---------- sea haze ----------
const F HZH = 750;
F hazeOD(F sinel, F dist) {
  const F k = 1 / 11500.f;
  F s = max(sinel, .0008f);
  return k * HZH / s * (1 - expf(-dist * s / HZH));
}
V hazeCol(V d, F sh) {
  F mu = dot(norm(V(d.x, 0, d.z)), norm(V(SUN.x, 0, SUN.z)));
  F a = acosf(clampf(dot(d, SUN), -1, 1)), az = acosf(clampf(mu, -1, 1));
  F w = .55f * expf(-az * az / (2 * .36f * .36f)) + .45f * expf(-az / .60f);
  V far(.34, .32, .35), warm(4.8, 2.95, 1.18);
  V c = mixv(far, warm, w) + V(3.6, 2.0, .82) * expf(-a / .16f);
  V dim = mixv(V(.34, .32, .35), V(1.25, .90, .60), w);
  return mixv(dim, c, sh);
}
// ---------- clouds: signed "inside depth" grid (metres, + inside) ----------
const F GX = 26000, DX = 70, DY = 45, Y0 = 600, Y1 = 3600, FAR_ = -420;
int NX, NY;
vector<F> G, ODS, ODU, ODD, BS;
static inline size_t gi(int i, int j, int k) { return ((size_t)j * NX + k) * NX + i; }
static inline F gs(const vector<F>& v, V p, F out) {
  F x = (p.x + GX) / DX, y = (p.y - Y0) / DY, z = (p.z + GX) / DX;
  if (!(x >= 0 && z >= 0 && x < NX - 1 && z < NX - 1)) return out;
  if (y < 0) y = 0;
  if (y >= NY - 1) return out;
  int i = x, j = y, k = z;
  F f = x - i, g = y - j, h = z - k;
  const F *a = &v[gi(i, j, k)], *b = a + NX, *c = a + (size_t)NX * NX, *d = c + NX;
  return lerp(lerp(lerp(a[0], a[1], f), lerp(b[0], b[1], f), h), lerp(lerp(c[0], c[1], f), lerp(d[0], d[1], f), h),
              g);
}
struct Lobe {
  F x, y, z, r, ry, base;
};
vector<Lobe> LB;
struct Rng {
  uint32_t s;
  F operator()() {
    s += 0x6D2B79F5;
    uint32_t t = (s ^ (s >> 15)) * (1 | s);
    t = (t + (t ^ (t >> 7)) * (61 | t)) ^ t;
    return ((t ^ (t >> 14)) >> 8) / 16777216.f;
  }
  F n() { return (operator()() + operator()() + operator()() - 1.5f) * 1.1547f; }
};
// a cloud: az (deg), distance, base altitude, half width across, half depth along the line of sight, height; flat>0 =
// stratocumulus
void cloud(F az, F dist, F base, F rw, F rd, F ht, uint32_t seed, F flat = 0) {
  Rng r{seed * 7919u + 13};
  F a = az * D2R, cx = sinf(a) * dist, cz = -cosf(a) * dist, ca = cosf(a), sa = sinf(a);
  // towers decide the skyline
  int nt = 2 + (int)(rw / 600) + (int)(r() * 2);
  struct Tw {
    F u, v, s, h;
  };
  vector<Tw> tw;
  for (int i = 0; i < nt; i++) {
    F q = nt > 1 ? (i + .5f) / nt * 2 - 1 : 0;
    tw.push_back({q * .72f + .25f * r.n(), (r() - .5f) * .9f, .20f + .22f * r(), .45f + .55f * r()});
  }
  tw[(int)(r() * nt)].h = 1;
  auto env = [&](F u, F v) {
    F e = .20f;
    for (auto& t : tw) {
      F d2 = ((u - t.u) * (u - t.u) + (v - t.v) * (v - t.v)) / (t.s * t.s);
      e = max(e, .2f + (t.h - .2f) * expf(-d2 * .8f));
    }
    return e;
  };
  auto put = [&](F u, F v, F y, F rr, int lv, auto&& self) -> void {
    F sq = flat > 0 ? .62f : .92f;
    LB.push_back({u, y, v, rr, rr * sq, base});
    if (lv == 0 || rr < 75) return;
    int n = lv == 2 ? 5 : 4;
    for (int i = 0; i < n; i++) {
      F ph = r() * 2 * PI, cy = -.15f + 1.15f * r();
      F sn = sqrtf(max(0.f, 1 - cy * cy));
      F rc = rr * (.34f + .26f * r());
      self(u + cosf(ph) * sn * rr * .86f, v + sinf(ph) * sn * rr * .86f, y + cy * rr * sq * .86f, rc, lv - 1, self);
    }
  };
  int n = (int)(16 + rw * rd / (70000.f) * (flat > 0 ? 1.2f : .8f));
  n = min(n, 90);
  for (int i = 0; i < n; i++) {
    F u, v;
    do {
      u = r() * 2 - 1;
      v = r() * 2 - 1;
    } while (u * u + v * v > 1 || r() < (u * u + v * v) * .35f);
    F e = env(u, v), edge = 1 - (u * u + v * v) * .45f;
    F h = ht * e;
    F rr = (flat > 0 ? .30f : .36f) * min(ht * .75f, .55f * rw) * (.55f + .75f * r()) * edge * (.6f + .4f * e) + 60;
    F y = r();
    y = base + rr * .45f + max(0.f, h - rr * 1.35f) * powf(y, .8f);
    rr *= 1 - .25f * (y - base) / ht;
    put(u * rw, v * rd, y, rr, 2, put);
    if (h > rr * 2.2f) put(u * rw + r.n() * rr * .3f, v * rd, base + h - rr * .85f, rr * .8f, 2, put);
  }
  // to world
  static size_t done = 0;
  for (; done < LB.size(); done++) {
    auto& l = LB[done];
    F u = l.x, v = l.z; /*wind shear*/
    u += (l.y - base) * .18f;
    l.x = cx + u * ca + v * sa;
    l.z = cz + u * sa - v * ca;
  }
}
void compose() {
#include "sky_clouds.inc"
}
static inline F baseAt(F X, F Z) {
  F x = clampf((X + GX) / DX, 0, NX - 1.001f), z = clampf((Z + GX) / DX, 0, NX - 1.001f);
  int i = x, k = z;
  F f = x - i, h = z - k;
  const F *a = &BS[(size_t)k * NX + i], *b = a + NX;
  return lerp(lerp(a[0], a[1], f), lerp(b[0], b[1], f), h);
}
static inline F dens(V p, int q) {  // q 0: coarse (light volume)  1: medium  2: full
  F m = gs(G, p, FAR_);
  if (m < -230) return 0;
  F hb = p.y - baseAt(p.x, p.z);
  F wh = ss(300, 0, hb);  // near the base: torn, warped
  V w(p.x * (1 / 2600.f), p.y * (1 / 2600.f), p.z * (1 / 2600.f));
  F cx = WX.s(w.x, w.y, w.z), cy = WY.s(w.x, w.y, w.z), cz = WZ.s(w.x, w.y, w.z);
  F wa = 130 + 110 * wh;
  V c = p + V(cx, cy * .7f, cz) * wa;
  F b = BIL.s(c.x * (1 / 2300.f) + .13f, c.y * (1 / 1900.f), c.z * (1 / 2300.f));
  m += (b - .60f) * 560;
  {
    F q2 = hb * .9f + (b - .55f) * 125 + cy * 45 + 15;
    if (q2 < m) m = q2;
  }
  if (m < -90) return 0;
  F k = 1;
  if (q > 0) {
    V c2 = p + V(cy, cz, cx) * (34 + 40 * wh);
    F u = c2.x * .8f + c2.z * .6f, v = c2.z * .8f - c2.x * .6f;
    F b2 = BIL.s(u * (1 / 610.f), c2.y * (1 / 560.f) + .4f, v * (1 / 610.f));
    F e = lerp(b2, 1.05f - b2, wh * .8f);
    m += (e - .60f) * 185;
    if (q > 1 && m < 150) {
      V c3 = p + V(cz, cx, cy) * 12;
      F b3 = BIL.s(c3.x * (1 / 171.f), c3.y * (1 / 171.f) + .7f, c3.z * (1 / 171.f));
      m += (lerp(b3, 1 - b3, wh) - .58f) * 44;
    }
  } else
    m -= 8;
  if (m <= 0) return 0;
  F d = m * (1 / 250.f);
  d = d < 1 ? d * (.35f + .65f * d) : 1;
  return d * lerp(1, .75f, wh);
}
const F SIG = .026f;
void mkClouds() {
  NX = (int)(2 * GX / DX) + 1;
  NY = (int)((Y1 - Y0) / DY) + 1;
  G.assign((size_t)NX * NX * NY, FAR_);
  compose();
  par(NY, [&](int j) {
    F y = Y0 + j * DY;
    for (auto& l : LB) {
      F my = (FAR_ * -1) / (l.ry) * 1.f;
      (void)my;
      F reach = l.r + 260;
      F dy = (y - l.y) * (l.r / l.ry);
      if (fabsf(dy) > reach) continue;
      int i0 = max(0, (int)((l.x - reach + GX) / DX)), i1 = min(NX - 1, (int)((l.x + reach + GX) / DX) + 1),
          k0 = max(0, (int)((l.z - reach + GX) / DX)), k1 = min(NX - 1, (int)((l.z + reach + GX) / DX) + 1);
      for (int k = k0; k <= k1; k++) {
        F dz = k * DX - GX - l.z;
        F* g = &G[gi(0, j, k)];
        for (int i = i0; i <= i1; i++) {
          F dx = i * DX - GX - l.x;
          F m = l.r - sqrtf(dx * dx + dy * dy + dz * dz);
          if (m > -260) {
            F b = (y - l.base) * 1.0f + 170;
            if (b < m) m = b;
            if (m > g[i]) {
              g[i] = m;
            } else if (m > g[i] - 60) {
              F h = 1 - (g[i] - m) / 60;
              g[i] += h * h * 15 * .5f;
            }
          }
        }
      }
    }
  });
  {
    vector<F> w((size_t)NX * NX, 0);
    BS.assign((size_t)NX * NX, 0);
    for (auto& l : LB) {
      int k0 = max(0, (int)((l.z - l.r - 300 + GX) / DX)), k1 = min(NX - 1, (int)((l.z + l.r + 300 + GX) / DX)),
          i0 = max(0, (int)((l.x - l.r - 300 + GX) / DX)), i1 = min(NX - 1, (int)((l.x + l.r + 300 + GX) / DX));
      for (int k = k0; k <= k1; k++)
        for (int i = i0; i <= i1; i++) {
          F dx = i * DX - GX - l.x, dz = k * DX - GX - l.z, q = 1 - (dx * dx + dz * dz) / ((l.r + 300) * (l.r + 300));
          if (q > 0) {
            q *= q;
            w[(size_t)k * NX + i] += q;
            BS[(size_t)k * NX + i] += q * l.base;
          }
        }
    }
    for (size_t i = 0; i < w.size(); i++) BS[i] = w[i] > 0 ? BS[i] / w[i] : 1000;
  }
  fprintf(stderr, "lobes %zu grid %dx%dx%d\n", LB.size(), NX, NY, NX);
  vector<F> D(G.size());
  par(NY, [&](int j) {
    for (int k = 0; k < NX; k++)
      for (int i = 0; i < NX; i++) {
        size_t q = gi(i, j, k);
        D[q] = G[q] > -200 ? dens(V(i * DX - GX, Y0 + j * DY, k * DX - GX), 1) * SIG : 0;
      }
  });
  ODS.assign(G.size(), 0);
  ODU.assign(G.size(), 0);
  ODD.assign(G.size(), 0);
  F st = DY / SUN.y;
  auto bil = [&](const vector<F>& v, int j, F x, F z) {
    x = clampf(x, 0, NX - 1.001f);
    z = clampf(z, 0, NX - 1.001f);
    int i = x, k = z;
    F f = x - i, h = z - k;
    const F *a = &v[gi(i, j, k)], *b = a + NX;
    return lerp(lerp(a[0], a[1], f), lerp(b[0], b[1], f), h);
  };
  for (int j = NY - 2; j >= 0; j--)
    par(NX, [&](int k) {
      for (int i = 0; i < NX; i++) {
        F o = 0;
        F sx = SUN.x * st / DX, sz = SUN.z * st / DX;
        o = bil(ODS, j + 1, i + sx, k + sz);
        const int M = 3;
        for (int m = 0; m < M; m++) {
          F f = (m + .5f) / M;
          F a = bil(D, j, i + sx * f, k + sz * f), b = bil(D, j + 1, i + sx * f, k + sz * f);
          o += lerp(a, b, f) * st / M;
        }
        ODS[gi(i, j, k)] = o;
        F u = 0;
        for (int e = 0; e < 4; e++) {
          static const int X[4] = {2, -2, 0, 0}, Z[4] = {0, 0, 2, -2};
          int a = clampf(i + X[e], 0, NX - 1), b = clampf(k + Z[e], 0, NX - 1);
          u += ODU[gi(a, j + 1, b)] * .25f;
        }
        ODU[gi(i, j, k)] = u + D[gi(i, j, k)] * DY;
      }
    });
  for (int j = 1; j < NY; j++)
    par(NX, [&](int k) {
      for (int i = 0; i < NX; i++) {
        F u = 0;
        for (int e = 0; e < 4; e++) {
          static const int X[4] = {2, -2, 0, 0}, Z[4] = {0, 0, 2, -2};
          int a = clampf(i + X[e], 0, NX - 1), b = clampf(k + Z[e], 0, NX - 1);
          u += ODD[gi(a, j - 1, b)] * .25f;
        }
        ODD[gi(i, j, k)] = u + D[gi(i, j, k)] * DY;
      }
    });
}
static inline F hg(F mu, F g) {
  F q = 1 + g * g - 2 * g * mu;
  return (1 - g * g) / (4 * PI * q * sqrtf(q));
}
V SCOL(17.5, 9.7, 3.45);
struct CR {
  V S;
  F T, dist, sunT;
};
CR march(V d, F jit) {
  CR r{V(0), 1, 1e9, 1};
  if (d.y < .012f) return r;
  F t = max(0.f, (Y0 + 150 - 20) / d.y), t1 = min((Y1 - 20) / d.y, GX * 1.02f / max(.2f, sqrtf(1 - d.y * d.y)));
  F mu = dot(d, SUN);
  F ph[6];
  {
    F c = 1;
    for (int m = 0; m < 6; m++) {
      ph[m] = lerp(hg(mu, .80f * c), hg(mu, -.22f * c), .30f);
      c *= .52f;
    }
  }
  F wd = 0, wt = 0;
  F fine = 1;
  bool in = false;
  // grey-violet fill from the sky dome above, warm mauve light coming off the haze and the sea below
  F az = dot(norm(V(d.x, 0, d.z)), norm(V(SUN.x, 0, SUN.z)));
  (void)az;
  const V up(.40, .39, .47), dn(.72, .46, .34);
  t += jit * 30;
  while (t < t1 && r.T > .008f) {
    V p = d * t;
    p.y += 20;
    F m = gs(G, p, FAR_);
    if (m < -235) {
      F s = max(-m - 180, 40.f) * .9f;
      t += s;
      in = false;
      continue;
    }
    F s = clampf(t * .0030f, 12, 60) * fine;
    if (!in) {
      in = true;
    }
    F q = dens(p, 2);
    if (q <= 0) {
      t += max(s * 1.0f, (-m - 150) * .3f);
      continue;
    }
    F sg = q * SIG, a = 1 - expf(-sg * s);
    F od = 0, l = 0, ls = 22;
    for (int k = 0; k < 4; k++) {
      od += dens(p + SUN * (l + ls * .5f), k < 2 ? 2 : 1) * SIG * ls;
      l += ls;
      ls *= 1.9f;
    }
    od += gs(ODS, p + SUN * l, 0);
    F L = 0, A = 1, C = 1;
    for (int k = 0; k < 5; k++) {
      L += C * expf(-od * A) * ph[k];
      A *= .44f;
      C *= .53f;
    }
    F u = gs(ODU, p, 0), dd = gs(ODD, p, 0);
    F au = expf(-u * .16f) * .62f + expf(-u * .035f) * .38f, ad = expf(-dd * .20f) * .6f + expf(-dd * .04f) * .4f;
    F loc = .42f + .58f * (1 - q * q);  // creases are darker than edges
    V E = SCOL * (L * 1.75f) + (up * (au * .62f) + dn * (ad * .38f)) * loc;
    r.S = r.S + E * (r.T * a);
    wd += t * r.T * a;
    wt += r.T * a;
    r.T *= 1 - a;
    t += s * (r.T < .3f ? 1.5f : 1);
  }
  if (wt > 0) r.dist = wd / wt;
  if (r.T < .012f) r.T = 0;
  return r;
}
// ---------- thin high layers ----------
F fb(F x, F y, F z) { return FBM.s(x, y, z); }
F veil(F X, F Z, int k) {  // km
  F wx = fb(X * .021f, .3f + k * .31f, Z * .021f) * 2.6f, wz = fb(X * .021f + .5f, .7f, Z * .021f) * 2.6f;
  F a = .62f, c = cosf(a), s = sinf(a);
  F u = (X + wx) * c + (Z + wz) * s, v = (Z + wz) * c - (X + wx) * s;
  if (k == 0) {
    F big = fb(u * .007f + .62f, .11f, v * .011f) + .5f * fb(u * .017f, .47f, v * .034f);
    F tex = fb(u * .07f, .81f, v * .10f), pu = BIL.s(u * .062f, .2f, v * .085f),
      p2 = BIL.s(u * .19f + tex * .15f, .6f, v * .24f);
    F m = ss(.16f, .58f, big + tex * .35f);
    return m * clampf(.15f + tex * .9f + (pu - .52f) * 1.9f + (p2 - .55f) * 1.0f, 0, 1);
  }
  F big = fb(u * .0042f, .63f, v * .015f);
  F st = fb(u * .010f, .21f, v * .11f) * .9f + fb(u * .03f, .35f, v * .32f) * .45f;
  return ss(-.05f, .45f, big + st * .5f) * clampf(.35f + st * 1.6f, 0, 1);
}
vector<F> SHF;
int SA = 720, SE = 180;  // shaft table: fraction of the haze column that sees the sun
void mkShaft() {
  SHF.assign(SA * SE, 1);
  par(SE, [&](int e) {
    F el = (e + .5f) / SE * 45 * D2R;
    for (int i = 0; i < SA; i++) {
      F az = (i + .5f) / SA * 2 * PI - PI;
      V d(sinf(az) * cosf(el), sinf(el), -cosf(az) * cosf(el));
      F s = 0, w = 0;
      for (int k = 0; k < 40; k++) {
        F q = (k + .5f) / 40;
        F t = 24000 * q * q;
        V p = d * t;
        F W = expf(-p.y / HZH) * q;
        F od;
        if (p.y < Y0 + 10) {
          V o = p + SUN * ((Y0 + 10 - p.y) / SUN.y);
          od = gs(ODS, o, 0);
        } else
          od = gs(ODS, p, 0);
        s += W * (.12f + .88f * expf(-od * .55f));
        w += W;
      }
      SHF[e * SA + i] = s / w;
    }
  });
  for (int it = 0; it < 3; it++) {
    vector<F> b = SHF;
    par(SE, [&](int e) {
      for (int i = 0; i < SA; i++) {
        F s = 0;
        for (int a = -1; a < 2; a++)
          for (int c = -1; c < 2; c++) s += b[clampf(e + a, 0, SE - 1) * SA + (i + c + SA) % SA];
        SHF[e * SA + i] = s / 9;
      }
    });
  }
}
F shaft(V d) {
  F el = asinf(clampf(d.y, 0, 1)) / D2R / 45 * SE - .5f, az = (atan2f(d.x, -d.z) / (2 * PI) + .5f) * SA - .5f;
  el = clampf(el, 0, SE - 1.001f);
  if (az < 0) az += SA;
  int e = el, i = az;
  F f = el - e, g = az - i;
  int i1 = (i + 1) % SA;
  i %= SA;
  return lerp(lerp(SHF[e * SA + i], SHF[e * SA + i1], g), lerp(SHF[(e + 1) * SA + i], SHF[(e + 1) * SA + i1], g), f);
}
V radiance(V d, F j, bool disc, F* Tout = nullptr) {
  if (d.y < .0015f) {
    d.y = .0015f;
    d = norm(d);
  }
  V Ta;
  V sky = atmos(d, 1e9, Ta);
  F a = acosf(clampf(dot(d, SUN), -1, 1));
  // aureole
  sky = sky + V(17, 10.5, 5.2) * (1.6f * expf(-a / .012f) + .42f * expf(-a / .05f) + .13f * expf(-a / .16f));
  F mu = cosf(a);
  F up = ss(.03f, .12f, d.y);
  if (up > 0) {
    for (int k = 1; k >= 0; k--) {
      F h = k ? 8.6f : 4.9f, t = h / (d.y + .02f);
      F X = d.x * t, Z = d.z * t;
      F v = veil(X, Z, k) * up * (k ? .08f : .20f);
      if (v <= .001f) continue;
      F o = veil(X + SUN.x * .9f, Z + SUN.z * .9f, k);
      F al = 1 - expf(-v * 1.25f);
      F ph = .7f * lerp(hg(mu, .72f), hg(mu, -.1f), .45f) * (k ? 3.0f : 3.6f) * expf(-o * .85f) + .045f;
      V c = SCOL * V(1, 1.02, 1.12) * ph + V(.40, .42, .52) * .75f;
      sky = mixv(sky, c, al);
    }
  }
  CR c = march(d, j);
  F sh = shaft(d);
  F oi = hazeOD(d.y, 1e9), Ti = expf(-oi);
  V hz = hazeCol(d, sh);
  V out = (sky * Ti + hz * (1 - Ti)) * c.T;
  if (disc && a < .0085f) out = out + V(620, 400, 205) * (ss(.0078f, .0040f, a) * Ti * c.T);
  if (c.T < 1) {
    V Td;
    V in = atmos(d, c.dist, Td);
    F Th = expf(-hazeOD(d.y, c.dist) * .82f);
    out = out + (c.S * Td * Th + (in * Th + hz * (1 - Th)) * (1 - c.T));
  }
  if (Tout) *Tout = c.T;
  return V(max(out.x, 0.f), max(out.y, 0.f), max(out.z, 0.f));
}
uint16_t hf(F f) { return _cvtss_sh(clampf(f, 0, 60000), 0); }
V dirOf(F az, F el) { return V(sinf(az) * cosf(el), sinf(el), -cosf(az) * cosf(el)); }
int main(int c, char** v) {
  F l = sqrtf(.75f * .75f + .66f * .66f), SEL = 15 * D2R;
  SUN = V(-.75f / l * cosf(SEL), sinf(SEL), .66f / l * cosf(SEL));
  SUNLOW = dirOf(0, 8.0f * D2R);
  mkNoise();
  mkT();
  mkClouds();
  mkShaft();
  fprintf(stderr, "volumes ready\n");
  if (!strcmp(v[1], "view")) {
    F b = atof(v[2]) * D2R, p = atof(v[3]) * D2R, fv = atof(v[4]) * D2R;
    int W = atoi(v[5]), Hh = atoi(v[6]);
    V f = dirOf(b, p), r(cosf(b), 0, sinf(b)), u(r.y * f.z - r.z * f.y, r.z * f.x - r.x * f.z, r.x * f.y - r.y * f.x);
    F th = tanf(fv / 2);
    vector<uint16_t> o((size_t)W * Hh * 3);
    par(Hh, [&](int y) {
      for (int x = 0; x < W; x++) {
        V s(0);
        const int N = 2;
        for (int q = 0; q < N; q++) {
          F sx = (x + (q + .5f) / N) / W * 2 - 1, sy = 1 - (y + (q ? .25f : .75f)) / Hh * 2;
          V d = norm(f + r * (sx * th * W / Hh) + u * (sy * th));
          V z;
          if (d.y < 0) {
            d.y = -d.y;
            z = radiance(d, R(x, y, q), false) * V(.25, .33, .36);
          } else
            z = radiance(d, R(x, y, q), true);
          s = s + z * (1.f / N);
        }
        size_t i = ((size_t)y * W + x) * 3;
        o[i] = hf(s.x);
        o[i + 1] = hf(s.y);
        o[i + 2] = hf(s.z);
      }
    });
    FILE* g = fopen(v[7], "wb");
    fwrite(o.data(), 2, o.size(), g);
    fclose(g);
    return 0;
  }
  int W = atoi(v[2]), Hh = atoi(v[3]);
  string sfx = c > 4 ? v[4] : "";
  vector<V> img((size_t)W * Hh);
  // hero windows at full resolution (2 samples), the rest at half and smoothly enlarged
  auto hero = [&](F az, F el) {
    az = az < 0 ? az + 360 : az;
    F q = 0;
    auto box = [&](F a0, F a1, F e1) {
      F x = az;
      if (a0 < 0 && x > 180) x -= 360;
      q = max(q, min(ss(a0 - 3, a0, x) * ss(a1 + 3, a1, x), ss(e1 + 3, e1, el)));
    };
    box(234, 338, 27);
    box(-44, 46, 37);
    return q;
  };
  int w2 = W / 2, h2 = Hh / 2;
  vector<V> lo2((size_t)w2 * h2);
  atomic<int> dn{0};
  par(h2 / 2, [&](int q) {
    int y = h2 / 2 + q;
    F el = ((y + .5f) / h2 - .5f) * PI;
    for (int x = 0; x < w2; x++) {
      F az = ((x + .5f) / w2 - .5f) * 2 * PI;
      lo2[(size_t)y * w2 + x] = radiance(dirOf(az, el), R(x, y, 5), false);
    }
    if (++dn % 256 == 0) fprintf(stderr, "%d ", (int)dn);
  });
  for (int y = 0; y < h2 / 2; y++) memcpy(&lo2[(size_t)y * w2], &lo2[(size_t)(h2 / 2) * w2], w2 * sizeof(V));
  dn = 0;
  par(Hh / 2, [&](int q) {
    int y = Hh / 2 + q;
    F el = ((y + .5f) / Hh - .5f) * PI;
    for (int x = 0; x < W; x++) {
      F az = ((x + .5f) / W - .5f) * 2 * PI;
      V s;
      F w = hero(az / D2R, el / D2R);
      if (w < 1) {
        F fx = (x + .5f) / 2 - .5f, fy = (y + .5f) / 2 - .5f;
        int i = floorf(fx), j = min(h2 - 2, (int)fy);
        fx -= i;
        fy = min(1.f, fy - j);
        int i1 = (i + 1 + w2) % w2;
        i = (i + w2) % w2;
        s = mixv(mixv(lo2[(size_t)j * w2 + i], lo2[(size_t)j * w2 + i1], fx),
                 mixv(lo2[(size_t)(j + 1) * w2 + i], lo2[(size_t)(j + 1) * w2 + i1], fx), fy);
      }
      if (w > 0) {
        V a(0);
        for (int k = 0; k < 2; k++)
          a = a + radiance(dirOf(az + (k - .5f) * .5f / W * 2 * PI, el + (k - .5f) * .5f / Hh * PI), R(x, y, k + 7),
                           false) *
                      .5f;
        s = w < 1 ? mixv(s, a, w) : a;
      }
      V d = dirOf(az, el);
      F an = acosf(clampf(dot(d, SUN), -1, 1));
      if (an < .0085f) {
        F T;
        radiance(d, .5, false, &T);
        s = s + V(620, 400, 205) * (ss(.0078f, .0040f, an) * T * expf(-hazeOD(d.y, 1e9)));
      }
      img[(size_t)y * W + x] = s;
    }
    if (++dn % 256 == 0) fprintf(stderr, "%d ", (int)dn);
  });
  for (int y = 0; y < Hh / 2; y++) memcpy(&img[(size_t)y * W], &img[(size_t)(Hh / 2) * W], W * sizeof(V));
  string D = "";
  {
    vector<uint16_t> b((size_t)W * Hh * 4);
    for (size_t i = 0; i < img.size(); i++) {
      F n = 1 + (R(i & 8191, i >> 13, 3) - .5f) * .0015f;
      b[i * 4] = hf(img[i].x * n);
      b[i * 4 + 1] = hf(img[i].y * n);
      b[i * 4 + 2] = hf(img[i].z * n);
      b[i * 4 + 3] = hf(1);
    }
    FILE* f = fopen((D + "sky" + sfx + ".bin").c_str(), "wb");
    fwrite(b.data(), 2, b.size(), f);
    fclose(f);
  }
  // small map without the disc (sun light is analytic) for lighting
  const int ew = 512, eh = 256, lv = 7;
  vector<V> lo(ew * eh);
  for (int r = 0; r < eh; r++)
    for (int i = 0; i < ew; i++) {
      V s(0);
      int n = 0;
      for (int y = r * Hh / eh; y < (r + 1) * Hh / eh; y++)
        for (int x = i * W / ew; x < (i + 1) * W / ew; x++) {
          V q = img[(size_t)y * W + x];
          F m = max(q.x, max(q.y, q.z));
          if (m > 24) q = q * (24 / m);
          s = s + q;
          n++;
        }
      lo[r * ew + i] = s * (1.f / n);
    }
  auto dir = [&](int i, int r) { return dirOf(((i + .5f) / ew - .5f) * 2 * PI, ((r + .5f) / eh - .5f) * PI); };
  for (int r = 0; r < eh / 2; r++)
    for (int i = 0; i < ew; i++) {
      V sea = V(.030, .105, .115) * 1.1f;
      F k = ss(eh / 2, eh / 2 - 26, r);
      lo[r * ew + i] = lo[(eh / 2 + (eh / 2 - 1 - r)) * ew + i] * (lerp(.55f, .06f, k)) + sea * k;
    }  // sea seen from above in reflections/ambient
  F sh[3][4] = {};
  F ws = 0;
  for (int r = 0; r < eh; r++)
    for (int i = 0; i < ew; i++) {
      V d = dir(i, r);
      F w = cosf(((r + .5f) / eh - .5f) * PI);
      V q = lo[r * ew + i];
      ws += w;
      F b[4] = {1, d.x, d.y, d.z};
      F qv[3] = {q.x, q.y, q.z};
      for (int k = 0; k < 3; k++)
        for (int m = 0; m < 4; m++) sh[k][m] += w * qv[k] * b[m];
    }
  for (int k = 0; k < 3; k++) {
    sh[k][0] *= 1 / ws;
    for (int m = 1; m < 4; m++) sh[k][m] *= 2 / ws;
  }
  vector<uint16_t> eb((size_t)ew * eh * 4 * lv);
  for (int l = 0; l < lv; l++) {
    vector<V> out(ew * eh);
    if (l == 0)
      out = lo;
    else {
      F rough = powf((F)l / (lv - 1), 2.f);
      F al = max(rough * rough, .0004f);
      int ns = 256;
      par(eh, [&](int r) {
        for (int i = 0; i < ew; i++) {
          V n = dir(i, r);
          V up = fabsf(n.y) < .99f ? V(0, 1, 0) : V(1, 0, 0);
          V t = norm(V(up.y * n.z - up.z * n.y, up.z * n.x - up.x * n.z, up.x * n.y - up.y * n.x));
          V bb(n.y * t.z - n.z * t.y, n.z * t.x - n.x * t.z, n.x * t.y - n.y * t.x);
          V s(0);
          F w = 0;
          F j = 0;
          for (int k = 0; k < ns; k++) {
            F u = (k + .5f) / ns, ph = (k * .61803399f + j) * 2 * PI;
            F ct = sqrtf((1 - u) / (1 + (al * al - 1) * u)), st = sqrtf(max(0.f, 1 - ct * ct));
            V h = t * (st * cosf(ph)) + bb * (st * sinf(ph)) + n * ct;
            V L = h * (2 * dot(n, h)) - n;
            F nl = dot(n, L);
            if (nl <= 0) continue;
            F el = asinf(clampf(L.y, -1, 1)), p2 = atan2f(L.x, -L.z);
            F fx = (p2 / (2 * PI) + .5f) * ew - .5f, fy = clampf((el / PI + .5f) * eh - .5f, 0, eh - 1.001f);
            int x = floorf(fx), y = fy;
            fx -= x;
            fy -= y;
            int x1 = (x + 1 + ew) % ew;
            x = (x + ew) % ew;
            V q = mixv(mixv(lo[y * ew + x], lo[y * ew + x1], fx),
                       mixv(lo[(y + 1) * ew + x], lo[(y + 1) * ew + x1], fx), fy);
            s = s + q * nl;
            w += nl;
          }
          out[r * ew + i] = s * (1 / w);
        }
      });
    }
    for (int i = 0; i < ew * eh; i++) {
      size_t q = ((size_t)l * ew * eh + i) * 4;
      eb[q] = hf(out[i].x);
      eb[q + 1] = hf(out[i].y);
      eb[q + 2] = hf(out[i].z);
      eb[q + 3] = hf(1);
    }
  }
  {
    FILE* f = fopen((D + "env" + sfx + ".bin").c_str(), "wb");
    fwrite(eb.data(), 2, eb.size(), f);
    fclose(f);
    f = fopen((D + "sky" + sfx + ".json").c_str(), "w");
    fprintf(f, "{\"w\":%d,\"h\":%d,\"ew\":%d,\"eh\":%d,\"levels\":%d,\"sh\":[", W, Hh, ew, eh, lv);
    for (int k = 0; k < 3; k++) fprintf(f, "%s[%g,%g,%g,%g]", k ? "," : "", sh[k][0], sh[k][1], sh[k][2], sh[k][3]);
    fprintf(f, "]}");
    fclose(f);
  }
  auto pr = [&](const char* n, F az, F el) {
    V q = lo[min(eh - 1, (int)((el / 180 + .5f) * eh)) * ew + (int)((az > 180 ? az - 360 : az) / 360 * ew + ew / 2)];
    fprintf(stderr, "%s %.2f %.2f %.2f\n", n, q.x, q.y, q.z);
  };
  fprintf(stderr, "\nSH0 %g %g %g\n", sh[0][0], sh[1][0], sh[2][0]);
  pr("zenith", 0, 88);
  pr("hor sun", 221, 2);
  pr("hor 261", 261, 2);
  pr("hor 295", 295, 2);
  pr("hor north", 0, 2);
  pr("hor anti", 41, 2);
  {
    int pw = 2048, ph = 512;
    FILE* f = fopen((D + "sky_preview" + sfx + ".ppm").c_str(), "wb");
    fprintf(f, "P6 %d %d 255\n", pw, ph);
    for (int y = 0; y < ph; y++)
      for (int x = 0; x < pw; x++) {
        F el = .75f * (1 - (y + .5f) / ph);
        int sy = min(Hh - 1, (int)((el / PI + .5f) * Hh)), sx = x * W / pw;
        V q = img[(size_t)sy * W + sx];
        auto g = [&](F a) {
          a *= .45f;
          a = 1 - expf(-a);
          return (unsigned char)(255 * powf(a, 1 / 2.2f));
        };
        unsigned char b[3] = {g(q.x), g(q.y), g(q.z)};
        fwrite(b, 1, 3, f);
      }
    fclose(f);
  }
}
