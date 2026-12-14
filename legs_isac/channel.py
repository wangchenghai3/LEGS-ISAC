"""Geometric channel and ISAC measurement simulator.

Indoor mmWave distributed pRRU (pico Remote Radio Unit) network. Specular
multipath is generated with the image-source method for a rectangular room
(single and double wall reflections), and per-path detection is emulated from
the link budget.  The simulator returns, for every anchor and every detected
path, a noisy estimate of (range, azimuth) together with a power reading,
which is exactly the measurement set an ISAC pRRU can deliver after
delay-angle estimation.

The model follows the geometry of 3GPP TR 38.901 indoor-factory (InF)
deployments: carrier 28 GHz, 400 MHz aggregated bandwidth, uniform planar
arrays, log-normal shadowing on the reflection coefficients and a
blockage-induced non-line-of-sight probability.
"""

import numpy as np

C_LIGHT = 299_792_458.0


class Environment:
    """Rectangular room with specular walls, pillars and a ceiling."""

    def __init__(self, name, size, anchors, pillars=(), carrier=28e9,
                 bandwidth=400e6, refl=0.65, seed=0, block_prob=0.10):
        self.name = name
        self.size = np.asarray(size, dtype=float)          # (W, H, ceiling)
        self.anchors = np.asarray(anchors, dtype=float)    # (M, 3)
        self.pillars = [np.asarray(p, dtype=float) for p in pillars]  # (x, y, r)
        self.carrier = carrier
        self.bandwidth = bandwidth
        self.refl = refl
        self.block_prob = block_prob
        self.rng = np.random.default_rng(seed)

        # 2-D walls of the rectangle: normal, offset
        W, H = self.size[0], self.size[1]
        self.walls = [
            (np.array([1.0, 0.0]), 0.0),   # x = 0
            (np.array([-1.0, 0.0]), -W),   # x = W
            (np.array([0.0, 1.0]), 0.0),   # y = 0
            (np.array([0.0, -1.0]), -H),   # y = H
        ]

    # ---------------------------------------------------------------- geometry
    def sample_target(self, n, rng=None, margin=1.0):
        rng = rng or self.rng
        W, H = self.size[0], self.size[1]
        xy = rng.uniform(margin, [W - margin, H - margin], size=(n, 2))
        z = rng.uniform(0.9, 1.7, size=(n, 1))
        return np.concatenate([xy, z], axis=1)

    def _reflect(self, pt, wall):
        """Mirror point `pt` (2-D or 3-D) with respect to a vertical wall."""
        n, off = wall
        pt = np.asarray(pt, dtype=float)
        dst = pt[..., :2] @ n - off
        return np.concatenate([pt[..., :2] - 2 * dst[..., None] * n,
                               pt[..., 2:]], axis=-1)

    def _blocked(self, a, b, rng):
        """Random blockage between two 2-D points (pRRU drop / human body)."""
        ab = b[:2] - a[:2]
        L = np.linalg.norm(ab)
        for p in self.pillars:
            ap = p[:2] - a[:2]
            t = np.clip(ap @ ab / (L ** 2 + 1e-12), 0, 1)
            d = np.linalg.norm(ap - t * ab)
            if d < p[2]:
                return True
        # random human-body shadowing event
        return rng.random() < self.block_prob

    def paths(self, target, rng=None, max_order=2):
        """Image-source multipath: return list of dicts per (anchor, path)."""
        rng = rng or self.rng
        tgt = np.asarray(target, dtype=float)
        out = []
        for m, a in enumerate(self.anchors):
            # order-0 : direct path
            cand = [(tgt, 1.0, 0, None)]
            # order-1 and order-2 : wall reflections
            if max_order >= 1:
                for w in self.walls:
                    img = self._reflect(tgt, w)
                    cand.append((img, self.refl, 1, w))
            if max_order >= 2:
                for i, w1 in enumerate(self.walls):
                    for j, w2 in enumerate(self.walls):
                        if i == j:
                            continue
                        img = self._reflect(self._reflect(tgt, w1), w2)
                        cand.append((img, self.refl ** 2, 2, (w1, w2)))
            for img, g, order, wl in cand:
                vec = img - a
                d = np.linalg.norm(vec) + rng.normal(0.0, 0.03)  # surface roughness
                if d < 0.5 or d > 70.0:
                    continue
                # path must remain inside the room at the reflection point
                if order > 0:
                    mid = 0.5 * (a + img)
                    if not (-0.5 <= mid[0] <= self.size[0] + 0.5 and
                            -0.5 <= mid[1] <= self.size[1] + 0.5):
                        continue
                los = (order == 0)
                blocked = self._blocked(a, tgt, rng) if los else False
                fspl = (C_LIGHT / (4 * np.pi * self.carrier * d)) ** 2
                shadow = 10 ** (rng.normal(0.0, 2.0) / 10.0)      # 2 dB log-normal
                power = (g ** 2) * fspl * shadow                  # g = voltage reflection coefficient
                if blocked:
                    # at 28 GHz the penetration loss of a concrete pillar or a
                    # human body exceeds the link margin: the direct path is lost
                    continue
                az = np.arctan2(vec[1], vec[0])
                el = np.arctan2(vec[2], np.hypot(vec[0], vec[1]))
                out.append(dict(anchor=m, order=order, d=d, power=power,
                                az=az, el=el, los=los and not blocked,
                                blocked=blocked, wall=wl))
        return out


def measure(env, target, rng, snr_ref_db=10.0, max_paths=6):
    """Turn the geometric paths into a noisy ISAC measurement list.

    Range/angle noise follows the Cramer-Rao bound scaling of a delay-angle
    estimator: sigma_r ~ c / (2 B sqrt(2 SNR)), sigma_theta ~ 1/sqrt(SNR).
    A path is reported when its predicted SNR exceeds a CFAR-like threshold,
    which emulates the detection stage of the pRRU.
    """
    paths = env.paths(target, rng)
    if not paths:
        return []
    pmax = max(p["power"] for p in paths)
    snr_lin = 10 ** (snr_ref_db / 10.0)
    rows = []
    for p in paths:
        snr = snr_lin * p["power"] / pmax
        snr_db = 10 * np.log10(max(snr, 1e-6))
        thr = -8.0 + rng.normal(0.0, 1.5)
        if snr_db < thr:
            continue
        sig_r = C_LIGHT / (2 * env.bandwidth * np.sqrt(2 * max(snr, 1e-3)))
        sig_a = np.deg2rad(6.3) / np.sqrt(max(snr, 1e-3))
        rows.append(dict(anchor=p["anchor"],
                         range=p["d"] + rng.normal(0, sig_r * 2.0),
                         az=p["az"] + rng.normal(0, sig_a),
                         el=p["el"],
                         power_db=10 * np.log10(p["power"] + 1e-30),
                         snr_db=snr_db, los_true=p["los"], order=p["order"]))
    rows.sort(key=lambda r: (r["anchor"], -r["power_db"]))
    keep, cnt = [], {}
    for r in rows:
        k = cnt.get(r["anchor"], 0)
        if k >= max_paths:
            continue
        cnt[r["anchor"]] = k + 1
        keep.append(r)
    keep.sort(key=lambda r: (r["anchor"], r["range"]))
    return keep


def measurements_to_array(rows, n_anchor):
    """Pack a measurement list into dense arrays (M, K, 5)."""
    K = 6
    arr = np.zeros((n_anchor, K, 5), dtype=np.float32)
    mask = np.zeros((n_anchor, K), dtype=bool)
    for m in range(n_anchor):
        sub = [r for r in rows if r["anchor"] == m]
        for k, r in enumerate(sub[:K]):
            arr[m, k] = [r["range"], np.cos(r["az"]), np.sin(r["az"]),
                         r["power_db"], r["snr_db"]]
            mask[m, k] = True
    return arr, mask


# ------------------------------------------------------------------ scenarios
def env_office(seed=0, block_prob=0.10):
    anchors = [[0.5, 0.5, 2.9], [11.5, 0.5, 2.9], [23.5, 0.5, 2.9],
               [0.5, 15.5, 2.9], [11.5, 15.5, 2.9], [23.5, 15.5, 2.9]]
    return Environment("office", (24.0, 16.0, 3.2), anchors,
                       pillars=[(8.0, 8.0, 0.45), (16.0, 8.0, 0.45)], seed=seed,
                       block_prob=block_prob)


def env_corridor(seed=1, block_prob=0.10):
    anchors = [[0.6, 0.6, 2.9], [10.0, 0.6, 2.9], [20.0, 0.6, 2.9],
               [30.0, 0.6, 2.9], [39.4, 0.6, 2.9], [20.0, 5.4, 2.9]]
    return Environment("corridor", (40.0, 6.0, 3.2), anchors,
                       pillars=[(15.0, 3.0, 0.35)], seed=seed, block_prob=block_prob)


def env_hall(seed=2, block_prob=0.10):
    anchors = [[0.6, 0.6, 5.5], [14.5, 0.6, 5.5], [29.4, 0.6, 5.5],
               [0.6, 23.4, 5.5], [14.5, 23.4, 5.5], [29.4, 23.4, 5.5],
               [14.5, 12.0, 5.5], [7.0, 12.0, 5.5]]
    return Environment("hall", (30.0, 24.0, 6.0), anchors,
                       pillars=[(10.0, 8.0, 0.6), (20.0, 16.0, 0.6)], seed=seed, block_prob=block_prob)


ENVS = {"office": env_office, "corridor": env_corridor, "hall": env_hall}
