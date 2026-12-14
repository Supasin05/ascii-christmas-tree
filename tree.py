#!/usr/bin/env python3
"""
3D Rotating ASCII Christmas Tree
Real-time 24-bit True Color 3D point-cloud ASCII renderer in Python + NumPy.

Features:
- Progressive bottom-to-top growth animation
- Circular snowy ground with soft radial tree & gift shadows
- Textured trunk and layered drooping pine branches with snow dusting
- Glossy Fibonacci-sphere ornaments
- 170 twinkling spiral & branch fairy lights with soft bloom glow
- 3D golden star topper with shimmering radiating rays
- Wrapped 3D gift boxes with ribbons around the base
- Depth-occluded falling 3D snow particles
- Clean HUD overlay & interactive keyboard controls
"""

from __future__ import annotations

import argparse
import math
import select
import shutil
import signal
import sys
import termios
import time
import tty
from typing import Dict, List, Optional, Tuple

import numpy as np


# Perceptual ASCII luminance ramp (matches classic dense 3D ASCII art)
ASCII_RAMP = " .:-=+*#%@"
RAMP_LEN = len(ASCII_RAMP)

Y_BASE = -1.24
Y_TREE_BOTTOM = -0.96
Y_TREE_TOP = 1.24
TREE_MAX_RADIUS = 0.88
NUM_LIGHTS = 170


def fib_sphere(n: int) -> np.ndarray:
    """Return n evenly distributed unit vectors on a sphere via Fibonacci lattice."""
    i = np.arange(n, dtype=np.float32) + 0.5
    y = 1.0 - 2.0 * i / n
    r = np.sqrt(np.maximum(0.0, 1.0 - y * y))
    theta = np.pi * (3.0 - math.sqrt(5.0)) * i
    return np.stack([r * np.cos(theta), y, r * np.sin(theta)], axis=1).astype(np.float32)


class PointCloud:
    """Batched 3D point cloud accumulator compiled into contiguous float32 NumPy arrays."""

    def __init__(self) -> None:
        self._pos: List[np.ndarray] = []
        self._nrm: List[np.ndarray] = []
        self._col: List[np.ndarray] = []
        self._t0: List[np.ndarray] = []
        self._spec: List[np.ndarray] = []
        self._emis: List[np.ndarray] = []
        self._glyph: List[np.ndarray] = []

    def add(
        self,
        pos: np.ndarray,
        nrm: np.ndarray,
        col: np.ndarray,
        t0: np.ndarray | float = 0.0,
        spec: np.ndarray | float = 0.0,
        emis: np.ndarray | float = 0.0,
        glyph: np.ndarray | int = 0,
    ) -> None:
        """Add a batch of points. glyph=0 uses luminance ramp; >0 overrides ASCII code."""
        pos = np.asarray(pos, dtype=np.float32).reshape(-1, 3)
        n = pos.shape[0]
        if n == 0:
            return

        nrm_arr = np.asarray(nrm, dtype=np.float32)
        if nrm_arr.ndim == 1:
            nrm_arr = np.broadcast_to(nrm_arr[None, :], (n, 3)).copy()
        else:
            nrm_arr = nrm_arr.reshape(n, 3)
        norms = np.linalg.norm(nrm_arr, axis=1, keepdims=True)
        nrm_arr = nrm_arr / np.maximum(norms, 1e-6)

        col_arr = np.asarray(col, dtype=np.float32)
        if col_arr.ndim == 1:
            col_arr = np.broadcast_to(col_arr[None, :], (n, 3)).copy()
        else:
            col_arr = col_arr.reshape(n, 3)

        t0_arr = np.broadcast_to(np.asarray(t0, dtype=np.float32), (n,)).copy()
        spec_arr = np.broadcast_to(np.asarray(spec, dtype=np.float32), (n,)).copy()
        emis_arr = np.broadcast_to(np.asarray(emis, dtype=np.float32), (n,)).copy()
        glyph_arr = np.broadcast_to(np.asarray(glyph, dtype=np.uint8), (n,)).copy()

        self._pos.append(pos)
        self._nrm.append(nrm_arr)
        self._col.append(col_arr)
        self._t0.append(t0_arr)
        self._spec.append(spec_arr)
        self._emis.append(emis_arr)
        self._glyph.append(glyph_arr)

    def compile(self) -> Dict[str, np.ndarray]:
        return {
            "pos": np.concatenate(self._pos, axis=0),
            "nrm": np.concatenate(self._nrm, axis=0),
            "col": np.concatenate(self._col, axis=0),
            "t0": np.concatenate(self._t0, axis=0),
            "spec": np.concatenate(self._spec, axis=0),
            "emis": np.concatenate(self._emis, axis=0),
            "glyph": np.concatenate(self._glyph, axis=0),
        }


def build_gift_specs() -> List[dict]:
    """Return layout specs for gift boxes arranged visibly around the tree base."""
    return [
        {
            "angle": 20.0,
            "dist": 0.96,
            "size": (0.36, 0.27, 0.32),
            "yaw": 14.0,
            "box": (0.94, 0.14, 0.16),
            "ribbon": (0.98, 0.96, 0.92),
            "t0": 5.2,
        },
        {
            "angle": 85.0,
            "dist": 1.02,
            "size": (0.38, 0.30, 0.34),
            "yaw": 68.0,
            "box": (0.16, 0.38, 0.96),
            "ribbon": (0.94, 0.96, 1.00),
            "t0": 5.4,
        },
        {
            "angle": 148.0,
            "dist": 0.94,
            "size": (0.32, 0.24, 0.30),
            "yaw": 132.0,
            "box": (0.98, 0.72, 0.14),
            "ribbon": (0.92, 0.14, 0.16),
            "t0": 5.6,
        },
        {
            "angle": 210.0,
            "dist": 1.00,
            "size": (0.40, 0.28, 0.32),
            "yaw": 196.0,
            "box": (0.86, 0.10, 0.18),
            "ribbon": (1.00, 0.86, 0.26),
            "t0": 5.8,
        },
        {
            "angle": 272.0,
            "dist": 0.96,
            "size": (0.32, 0.25, 0.30),
            "yaw": 254.0,
            "box": (0.92, 0.94, 0.98),
            "ribbon": (0.94, 0.16, 0.20),
            "t0": 6.0,
        },
        {
            "angle": 326.0,
            "dist": 1.02,
            "size": (0.34, 0.25, 0.30),
            "yaw": 308.0,
            "box": (0.16, 0.68, 0.42),
            "ribbon": (1.00, 0.82, 0.22),
            "t0": 6.2,
        },
    ]


def build_ground(cloud: PointCloud, gift_specs: List[dict], rng: np.random.Generator) -> None:
    """Create circular snowy ground disk with soft radial tree & gift shadows."""
    rings = np.linspace(0.08, 1.95, 38, dtype=np.float32)
    pts_list = []
    for r in rings:
        n_ang = max(14, int(round(2.0 * math.pi * r * 20.0)))
        a = np.linspace(0.0, 2.0 * math.pi, n_ang, endpoint=False, dtype=np.float32)
        a += rng.uniform(-0.015, 0.015, n_ang).astype(np.float32)
        rr = r + rng.uniform(-0.014, 0.014, n_ang).astype(np.float32)
        x = rr * np.cos(a)
        z = rr * np.sin(a)
        # Slight snowy mound right around the base skirt
        mound = 0.045 * np.exp(-((rr - 0.55) / 0.42) ** 2)
        y = np.full(n_ang, Y_BASE, dtype=np.float32) + mound
        pts_list.append(np.stack([x, y, z], axis=1))

    pos = np.concatenate(pts_list, axis=0)
    rad = np.sqrt(pos[:, 0] ** 2 + pos[:, 2] ** 2)

    # Shadow hole directly under trunk, bright snowy middle halo, smooth fade at outer horizon
    tree_ao = 0.18 + 0.82 * np.clip((rad - 0.28) / 0.65, 0.0, 1.0) ** 1.1
    edge_fade = np.clip(1.0 - np.clip((rad - 0.98) / 1.00, 0.0, 1.0) ** 1.35, 0.08, 1.0)

    gift_ao = np.ones_like(rad)
    for g in gift_specs:
        ang = math.radians(g["angle"])
        gx = g["dist"] * math.cos(ang)
        gz = g["dist"] * math.sin(ang)
        d = np.sqrt((pos[:, 0] - gx) ** 2 + (pos[:, 2] - gz) ** 2)
        gift_ao *= 0.42 + 0.58 * np.clip(d / 0.36, 0.0, 1.0)

    shimmer = rng.uniform(0.92, 1.05, pos.shape[0]).astype(np.float32)
    shade = (tree_ao * edge_fade * gift_ao * shimmer)[:, None]
    base_snow = np.array([0.86, 0.90, 0.96], dtype=np.float32)
    col = np.clip(base_snow[None, :] * shade, 0.0, 1.0)

    cloud.add(pos, np.array([0.0, 1.0, 0.0], dtype=np.float32), col, t0=0.0, spec=0.02)


def build_trunk(cloud: PointCloud) -> None:
    """Create a cylindrical textured bark trunk at the base of the tree."""
    h_vals = np.linspace(Y_BASE, Y_TREE_BOTTOM + 0.22, 22, dtype=np.float32)
    a_vals = np.linspace(0.0, 2.0 * math.pi, 36, endpoint=False, dtype=np.float32)
    hh, aa = np.meshgrid(h_vals, a_vals, indexing="ij")
    frac = (hh - Y_BASE) / max(1e-5, (Y_TREE_BOTTOM + 0.22 - Y_BASE))
    rad = 0.16 - 0.04 * frac

    pos = np.stack([rad * np.cos(aa), hh, rad * np.sin(aa)], axis=-1).reshape(-1, 3)
    nrm = np.stack([np.cos(aa), np.zeros_like(aa), np.sin(aa)], axis=-1).reshape(-1, 3)
    bark = (0.72 + 0.28 * np.sin(aa * 14.0 + hh * 4.5)).reshape(-1, 1)
    col = np.array([0.52, 0.32, 0.18], dtype=np.float32)[None, :] * bark
    t0 = 0.45 + 0.70 * frac.reshape(-1)
    cloud.add(pos, nrm, col, t0=t0, spec=0.04)


def tree_radius_profile(u: float) -> float:
    """Conical pine tree radius profile for normalized height u in [0, 1]."""
    cone = (1.0 - u) ** 0.94
    tier = 1.0 + 0.13 * math.sin(u * math.pi * 10.5) * (1.0 - 0.35 * u)
    return max(0.055, TREE_MAX_RADIUS * cone * tier)


def build_foliage(cloud: PointCloud, rng: np.random.Generator) -> List[Tuple[np.ndarray, float]]:
    """
    Create layered pine branches with natural droop, ambient occlusion,
    vibrant pine green needle variation, and snow dusting on outer tips.
    """
    tips: List[Tuple[np.ndarray, float]] = []
    num_layers = 23
    golden_angle = math.pi * (3.0 - math.sqrt(5.0))

    for layer_idx in range(num_layers):
        u = layer_idx / (num_layers - 1)
        y = Y_TREE_BOTTOM + u * (Y_TREE_TOP - Y_TREE_BOTTOM)
        R = tree_radius_profile(u)
        n_branches = max(5, int(round(5 + 9 * (1.0 - u) ** 0.85)))
        base_angle = layer_idx * golden_angle

        for b in range(n_branches):
            a = base_angle + (2.0 * math.pi * b / n_branches) + float(rng.uniform(-0.18, 0.18))
            L = R * float(rng.uniform(0.84, 1.06))
            n = int(28 + 85 * L)

            s = (rng.random(n) ** 0.64).astype(np.float32)
            d = np.array([math.cos(a), 0.0, math.sin(a)], dtype=np.float32)
            side = np.array([-math.sin(a), 0.0, math.cos(a)], dtype=np.float32)

            spread = (0.032 + 0.108 * s) * rng.normal(0.0, 1.0, n).astype(np.float32)
            yy = (
                y
                + 0.08 * s * L
                - 0.21 * (s * L) ** 2
                + 0.034 * rng.normal(0.0, 1.0, n).astype(np.float32)
            )
            p = d[None, :] * (s * L)[:, None] + side[None, :] * spread[:, None]
            p[:, 1] = yy

            nrm = (
                d[None, :] * 0.72
                + np.array([0.0, 0.58, 0.0], dtype=np.float32)[None, :]
                + rng.normal(0.0, 0.25, (n, 3)).astype(np.float32)
            )

            # Deep interior shadows -> lush bright pine needle tips
            ao = 0.36 + 0.64 * (s ** 1.15)
            tone = ao * rng.uniform(0.82, 1.18, n).astype(np.float32)
            green_base = np.array([0.08, 0.38, 0.15], dtype=np.float32)
            green_tip = np.array([0.16, 0.48, 0.18], dtype=np.float32)
            col = green_base[None, :] + green_tip[None, :] * (s[:, None] * 0.7 + 0.3)
            col = np.clip(col * tone[:, None], 0.0, 1.0)

            t0 = (1.10 + 4.35 * u + 0.42 * s).astype(np.float32)

            # Frosty snow dusting on upper outer pine tips
            snow_mask = (
                (s > 0.46)
                & (rng.random(n) < (0.14 * s))
                & (nrm[:, 1] > 0.24)
            )
            if np.any(~snow_mask):
                cloud.add(p[~snow_mask], nrm[~snow_mask], col[~snow_mask], t0=t0[~snow_mask], spec=0.06)
            if np.any(snow_mask):
                snow_col = np.array([0.94, 0.97, 1.00], dtype=np.float32)
                cloud.add(
                    p[snow_mask],
                    np.array([0.0, 1.0, 0.0], dtype=np.float32),
                    snow_col,
                    t0=t0[snow_mask] + 0.12,
                    spec=0.12,
                )

            tip_pos = d * (L * 0.96) + np.array([0.0, y + 0.08 * L - 0.21 * L * L, 0.0], dtype=np.float32)
            tip_t0 = 1.10 + 4.35 * u + 0.45
            if 0.06 < u < 0.92:
                tips.append((tip_pos, tip_t0))

    # Full pine crown right below the star
    cap_n = 260
    cap_u = rng.uniform(0.90, 1.0, cap_n).astype(np.float32)
    cap_r = rng.uniform(0.0, 0.13, cap_n).astype(np.float32) * (1.08 - cap_u) * 4.0
    cap_a = rng.uniform(0.0, 2.0 * math.pi, cap_n).astype(np.float32)
    cap_p = np.stack(
        [
            cap_r * np.cos(cap_a),
            Y_TREE_BOTTOM + cap_u * (Y_TREE_TOP - Y_TREE_BOTTOM),
            cap_r * np.sin(cap_a),
        ],
        axis=1,
    )
    cap_nrm = np.stack([np.cos(cap_a), np.full(cap_n, 0.7, dtype=np.float32), np.sin(cap_a)], axis=1)
    cap_col = np.array([0.16, 0.58, 0.24], dtype=np.float32)[None, :] * rng.uniform(0.80, 1.15, (cap_n, 1)).astype(np.float32)
    cloud.add(cap_p, cap_nrm, np.clip(cap_col, 0.0, 1.0), t0=5.45 + (cap_u - 0.90) * 3.0, spec=0.06)

    return tips


def build_ornaments(
    cloud: PointCloud,
    tips: List[Tuple[np.ndarray, float]],
    rng: np.random.Generator,
) -> None:
    """Place glossy Fibonacci-sphere ornaments at well-spaced branch tips."""
    palette = [
        np.array([1.00, 0.14, 0.16], dtype=np.float32),  # Vivid crimson red
        np.array([1.00, 0.14, 0.16], dtype=np.float32),  # Crimson red (higher weight)
        np.array([1.00, 0.80, 0.18], dtype=np.float32),  # Warm gold
        np.array([0.22, 0.56, 1.00], dtype=np.float32),  # Royal blue
        np.array([0.94, 0.96, 1.00], dtype=np.float32),  # Silver pearl
        np.array([0.98, 0.26, 0.56], dtype=np.float32),  # Festive berry
    ]

    unit_sphere = fib_sphere(56)
    indices = rng.permutation(len(tips))
    placed: List[np.ndarray] = []

    for idx in indices:
        pos, tip_t0 = tips[int(idx)]
        if any(float(np.linalg.norm(pos - q)) < 0.26 for q in placed):
            continue
        placed.append(pos)

        r_orn = float(rng.uniform(0.078, 0.105))
        center = pos + np.array([0.0, -r_orn * 0.35, 0.0], dtype=np.float32)
        pts = center[None, :] + unit_sphere * r_orn
        color = palette[len(placed) % len(palette)]
        cloud.add(pts, unit_sphere, color, t0=tip_t0 + 0.32, spec=0.95, emis=0.18)

        if len(placed) >= 40:
            break


def build_star(cloud: PointCloud) -> None:
    """Create a compact glowing 3D golden star topper with crisp radiating light rays."""
    center = np.array([0.0, Y_TREE_TOP + 0.13, 0.0], dtype=np.float32)
    outer_r = 0.145
    inner_r = 0.062
    depth_z = 0.042

    verts = []
    for k in range(10):
        ang = math.pi / 2.0 + k * math.pi / 5.0
        r = outer_r if k % 2 == 0 else inner_r
        verts.append(np.array([r * math.cos(ang), r * math.sin(ang), 0.0], dtype=np.float32))

    star_pts = []
    star_cols = []
    apex_front = np.array([0.0, 0.0, depth_z], dtype=np.float32)
    apex_back = np.array([0.0, 0.0, -depth_z], dtype=np.float32)

    gold_core = np.array([1.00, 0.98, 0.78], dtype=np.float32)
    gold_edge = np.array([1.00, 0.78, 0.18], dtype=np.float32)

    steps = 5
    for k in range(10):
        v1 = verts[k]
        v2 = verts[(k + 1) % 10]
        for apex in (apex_front, apex_back):
            for i in range(steps + 1):
                for j in range(steps + 1 - i):
                    w0 = i / steps
                    w1 = j / steps
                    w2 = 1.0 - w0 - w1
                    pt = w0 * apex + w1 * v1 + w2 * v2
                    col = w0 * gold_core + (1.0 - w0) * gold_edge
                    star_pts.append(center + pt)
                    star_cols.append(col)
                    # Crossed 90-degree star plane for full 360° silhouette
                    pt_rot = np.array([pt[2], pt[1], -pt[0]], dtype=np.float32)
                    star_pts.append(center + pt_rot)
                    star_cols.append(col)

    pos_arr = np.asarray(star_pts, dtype=np.float32)
    col_arr = np.asarray(star_cols, dtype=np.float32)
    cloud.add(pos_arr, pos_arr - center[None, :], col_arr, t0=6.10, spec=0.3, emis=1.0)

    # Crisp golden light rays fanning upward & outward (vertical spire + angled beams)
    ray_specs = [
        # (direction, length, glyph_char)
        (np.array([0.0, 1.0, 0.0], dtype=np.float32), 0.56, "|"),
        (np.array([0.48, 0.88, 0.0], dtype=np.float32), 0.42, "/"),
        (np.array([-0.48, 0.88, 0.0], dtype=np.float32), 0.42, "\\"),
        (np.array([0.0, 0.88, 0.48], dtype=np.float32), 0.42, "/"),
        (np.array([0.0, 0.88, -0.48], dtype=np.float32), 0.42, "\\"),
        (np.array([0.92, 0.22, 0.0], dtype=np.float32), 0.30, "-"),
        (np.array([-0.92, 0.22, 0.0], dtype=np.float32), 0.30, "-"),
        (np.array([0.0, 0.22, 0.92], dtype=np.float32), 0.30, "-"),
        (np.array([0.0, 0.22, -0.92], dtype=np.float32), 0.30, "-"),
    ]
    ray_pts = []
    ray_cols = []
    ray_emis = []
    ray_t0 = []
    ray_glyphs = []
    for direction, length, g_ch in ray_specs:
        direction = direction / np.linalg.norm(direction)
        ts = np.linspace(0.12, length, 14, dtype=np.float32)
        for idx, dist in enumerate(ts):
            frac = idx / max(1, len(ts) - 1)
            fade = (1.0 - frac) ** 1.15
            ray_pts.append(center + direction * dist)
            ray_cols.append(np.array([1.0, 0.90, 0.44], dtype=np.float32) * (0.40 + 0.60 * fade))
            ray_emis.append(0.45 + 0.55 * fade)
            ray_t0.append(6.30 + 0.28 * frac)
            ray_glyphs.append(ord("." if frac > 0.78 else g_ch))

    cloud.add(
        np.asarray(ray_pts, dtype=np.float32),
        np.array([0.0, 1.0, 0.0], dtype=np.float32),
        np.asarray(ray_cols, dtype=np.float32),
        t0=np.asarray(ray_t0, dtype=np.float32),
        emis=np.asarray(ray_emis, dtype=np.float32),
        glyph=np.asarray(ray_glyphs, dtype=np.uint8),
    )


def build_gifts(cloud: PointCloud, gift_specs: List[dict]) -> None:
    """Create wrapped 3D gift boxes with ribbons and top bows resting on the floor."""
    for g in gift_specs:
        ang = math.radians(g["angle"])
        cx = g["dist"] * math.cos(ang)
        cz = g["dist"] * math.sin(ang)
        w, h, d = g["size"]
        yaw = math.radians(g["yaw"])
        cy, sy = math.cos(yaw), math.sin(yaw)
        rot = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float32)

        box_col = np.array(g["box"], dtype=np.float32)
        rib_col = np.array(g["ribbon"], dtype=np.float32)
        ribbon_half = 0.042

        nx, ny, nz = 11, 9, 11
        ux = np.linspace(-w / 2, w / 2, nx, dtype=np.float32)
        uy = np.linspace(0.0, h, ny, dtype=np.float32)
        uz = np.linspace(-d / 2, d / 2, nz, dtype=np.float32)

        faces = [
            (np.meshgrid(ux, uz, indexing="ij"), "top", np.array([0.0, 1.0, 0.0], dtype=np.float32)),
            (np.meshgrid(ux, uy, indexing="ij"), "+z", np.array([0.0, 0.0, 1.0], dtype=np.float32)),
            (np.meshgrid(ux, uy, indexing="ij"), "-z", np.array([0.0, 0.0, -1.0], dtype=np.float32)),
            (np.meshgrid(uz, uy, indexing="ij"), "+x", np.array([1.0, 0.0, 0.0], dtype=np.float32)),
            (np.meshgrid(uz, uy, indexing="ij"), "-x", np.array([-1.0, 0.0, 0.0], dtype=np.float32)),
        ]

        origin = np.array([cx, Y_BASE, cz], dtype=np.float32)
        for (a_grid, b_grid), kind, local_nrm in faces:
            a_flat = a_grid.ravel()
            b_flat = b_grid.ravel()
            if kind == "top":
                local_p = np.stack([a_flat, np.full_like(a_flat, h), b_flat], axis=1)
                is_ribbon = (np.abs(a_flat) < ribbon_half) | (np.abs(b_flat) < ribbon_half)
            elif kind == "+z":
                local_p = np.stack([a_flat, b_flat, np.full_like(a_flat, d / 2)], axis=1)
                is_ribbon = np.abs(a_flat) < ribbon_half
            elif kind == "-z":
                local_p = np.stack([a_flat, b_flat, np.full_like(a_flat, -d / 2)], axis=1)
                is_ribbon = np.abs(a_flat) < ribbon_half
            elif kind == "+x":
                local_p = np.stack([np.full_like(a_flat, w / 2), b_flat, a_flat], axis=1)
                is_ribbon = np.abs(a_flat) < ribbon_half
            else:
                local_p = np.stack([np.full_like(a_flat, -w / 2), b_flat, a_flat], axis=1)
                is_ribbon = np.abs(a_flat) < ribbon_half

            world_p = local_p @ rot.T + origin[None, :]
            world_n = local_nrm @ rot.T
            cols = np.where(is_ribbon[:, None], rib_col[None, :], box_col[None, :])
            spec = np.where(is_ribbon, 0.45, 0.14)
            emis = np.where(is_ribbon, 0.22, 0.14)
            cloud.add(world_p, world_n, cols, t0=g["t0"], spec=spec, emis=emis)

        # Ribbon bow on top
        t_bow = np.linspace(0.0, 2.0 * math.pi, 20, dtype=np.float32)
        bx = 0.072 * np.sin(t_bow)
        by = h + 0.036 + 0.028 * np.abs(np.sin(t_bow))
        bz = 0.036 * np.sin(2.0 * t_bow)
        bow_world = np.stack([bx, by, bz], axis=1) @ rot.T + origin[None, :]
        cloud.add(
            bow_world,
            np.array([0.0, 1.0, 0.0], dtype=np.float32),
            rib_col,
            t0=g["t0"] + 0.08,
            spec=0.5,
            emis=0.25,
        )


class FairyLights:
    """170 twinkling fairy lights spiraling around the tree and nestling on branch tips."""

    def __init__(self, rng: np.random.Generator, count: int = NUM_LIGHTS) -> None:
        self.count = count
        n_spiral = int(count * 0.78)
        n_scatter = count - n_spiral

        u_sp = np.linspace(0.03, 0.95, n_spiral, dtype=np.float32)
        strand = np.arange(n_spiral) % 2
        turns = 6.2
        theta = u_sp * turns * 2.0 * math.pi + strand * math.pi + rng.uniform(-0.14, 0.14, n_spiral).astype(np.float32)
        radii = np.array([tree_radius_profile(float(u)) for u in u_sp], dtype=np.float32) * rng.uniform(0.95, 1.07, n_spiral).astype(np.float32)
        y_sp = Y_TREE_BOTTOM + u_sp * (Y_TREE_TOP - Y_TREE_BOTTOM) + rng.uniform(-0.03, 0.03, n_spiral).astype(np.float32)
        pos_sp = np.stack([radii * np.cos(theta), y_sp, radii * np.sin(theta)], axis=1)

        u_sc = rng.uniform(0.06, 0.92, n_scatter).astype(np.float32)
        a_sc = rng.uniform(0.0, 2.0 * math.pi, n_scatter).astype(np.float32)
        r_sc = np.array([tree_radius_profile(float(u)) for u in u_sc], dtype=np.float32) * rng.uniform(0.88, 1.06, n_scatter).astype(np.float32)
        y_sc = Y_TREE_BOTTOM + u_sc * (Y_TREE_TOP - Y_TREE_BOTTOM)
        pos_sc = np.stack([r_sc * np.cos(a_sc), y_sc, r_sc * np.sin(a_sc)], axis=1)

        self.pos = np.concatenate([pos_sp, pos_sc], axis=0).astype(np.float32)
        u_all = np.concatenate([u_sp, u_sc], axis=0)
        self.t0 = (1.50 + 4.35 * u_all).astype(np.float32)

        palette = np.array(
            [
                [1.00, 0.92, 0.56],  # Warm golden white
                [1.00, 0.84, 0.40],  # Soft warm gold
                [1.00, 0.72, 0.26],  # Amber glow
                [1.00, 0.96, 0.80],  # Champagne white
                [1.00, 0.30, 0.26],  # Festive warm red
                [0.48, 0.88, 1.00],  # Ice blue accent
            ],
            dtype=np.float32,
        )
        weights = np.array([0.36, 0.24, 0.14, 0.12, 0.08, 0.06])
        self.base_col = palette[rng.choice(len(palette), size=count, p=weights)]
        self.phase = rng.uniform(0.0, 2.0 * math.pi, count).astype(np.float32)
        self.freq = rng.uniform(2.2, 5.8, count).astype(np.float32)

    def sample(self, t: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        active = t >= self.t0
        if not np.any(active):
            empty = np.empty((0, 3), dtype=np.float32)
            return empty, empty, np.empty((0,), dtype=np.float32)

        fade_in = np.clip((t - self.t0[active]) / 0.35, 0.0, 1.0)
        pulse = 0.48 + 0.52 * (0.5 + 0.5 * np.sin(t * self.freq[active] + self.phase[active]))
        intensity = (fade_in * (0.60 + 0.65 * pulse)).astype(np.float32)
        col = np.clip(self.base_col[active] * intensity[:, None], 0.0, 1.0)
        return self.pos[active], col, intensity


class SnowSystem:
    """Vectorized 3D falling snow particle system with crisp dot/star glyphs."""

    def __init__(self, rng: np.random.Generator, count: int = 300) -> None:
        self.count = count
        self.y_min = Y_BASE + 0.02
        self.y_max = 2.15
        self.y_span = self.y_max - self.y_min

        self.x0 = rng.uniform(-2.75, 2.75, count).astype(np.float32)
        self.y0 = rng.uniform(self.y_min, self.y_max, count).astype(np.float32)
        self.z0 = rng.uniform(-2.75, 2.75, count).astype(np.float32)
        self.speed = rng.uniform(0.22, 0.52, count).astype(np.float32)
        self.sway_amp = rng.uniform(0.05, 0.16, count).astype(np.float32)
        self.sway_freq = rng.uniform(0.7, 1.8, count).astype(np.float32)
        self.phase = rng.uniform(0.0, 2.0 * math.pi, count).astype(np.float32)
        self.brightness = rng.uniform(0.55, 1.00, count).astype(np.float32)
        # Flake characters: delicate dots and sparkling stars
        self.glyphs = rng.choice(
            np.array([ord("."), ord("."), ord("."), ord("*"), ord("+")], dtype=np.uint8),
            size=count,
        )

    def sample(self, t: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        y = self.y_min + np.mod(self.y0 - self.speed * t - self.y_min, self.y_span)
        x = self.x0 + self.sway_amp * np.sin(t * self.sway_freq + self.phase)
        z = self.z0 + self.sway_amp * 0.7 * np.cos(t * self.sway_freq * 0.8 + self.phase)
        pos = np.stack([x, y, z], axis=1).astype(np.float32)
        base = np.array([0.88, 0.94, 1.00], dtype=np.float32)
        col = base[None, :] * self.brightness[:, None]
        return pos, col, self.glyphs


class AsciiTreeRenderer:
    """Vectorized NumPy 3D point-cloud to 24-bit True Color ASCII renderer."""

    def __init__(
        self,
        seed: int = 2026,
        label: str = "ASCII Christmas Tree · 2026",
        skip_intro: bool = False,
        to_text: str = "To Namkhang",
        bottom_text: str = "Happy Christmas Day's",
    ) -> None:
        self.rng = np.random.default_rng(seed)
        self.label = label
        self.skip_intro = skip_intro
        self.to_text = to_text
        self.bottom_text = bottom_text
        self.show_snow = True

        cloud = PointCloud()
        gift_specs = build_gift_specs()
        build_ground(cloud, gift_specs, self.rng)
        build_trunk(cloud)
        tips = build_foliage(cloud, self.rng)
        build_ornaments(cloud, tips, self.rng)
        build_gifts(cloud, gift_specs)
        build_star(cloud)

        self.static = cloud.compile()
        self.lights = FairyLights(self.rng, count=NUM_LIGHTS)
        self.snow = SnowSystem(self.rng, count=300)

        # Lighting vectors
        key = np.array([0.55, 0.74, -0.64], dtype=np.float32)
        self.light_key = key / np.linalg.norm(key)
        fill = np.array([-0.62, 0.40, -0.35], dtype=np.float32)
        self.light_fill = fill / np.linalg.norm(fill)

        # Precompute Blinn-Phong half vector for view dir (0, 0, -1)
        half = np.array([self.light_key[0], self.light_key[1], self.light_key[2] - 1.0], dtype=np.float32)
        self.half_vec = half / np.linalg.norm(half)

        # Camera parameters (7° downward pitch frames the snowy ground cleanly above HUD)
        self.cam_dist = 4.65
        self.cam_pitch = math.radians(7.0)
        self.cos_p = math.cos(self.cam_pitch)
        self.sin_p = math.sin(self.cam_pitch)
        self.center_y = -0.02
        self.aspect_y = 2.02

        # Cache ANSI escape sequences by quantized RGB tuple for fast encoding
        self._ansi_cache: Dict[Tuple[int, int, int], str] = {}
        self._ramp_ascii = np.array([ord(c) for c in ASCII_RAMP], dtype=np.uint8)

    def _project_and_rasterize(
        self,
        width: int,
        height: int,
        t: float,
        angle_rad: float,
    ) -> Tuple[np.ndarray, np.ndarray, int]:
        """Render one frame into (char_grid_uint8, rgb_grid_float32, active_letter_count)."""
        eff_t = t + (10.0 if self.skip_intro else 0.0)

        cos_a = math.cos(angle_rad)
        sin_a = math.sin(angle_rad)

        usable_h = max(12, height - 6)
        usable_w = max(24, width - 2)
        scale = min(usable_h * 1.08, (usable_w / self.aspect_y) * 1.04)
        cx = width * 0.5
        cy = height * 0.48

        lum_buf = np.zeros((height, width), dtype=np.float32)
        rgb_buf = np.zeros((height, width, 3), dtype=np.float32)
        glyph_buf = np.zeros((height, width), dtype=np.uint8)
        depth_buf = np.full((height, width), np.inf, dtype=np.float32)

        # --- 1. Static scene points ---
        p_all = self.static["pos"]
        t0_all = self.static["t0"]
        mask_t = eff_t >= t0_all

        if np.any(mask_t):
            p = p_all[mask_t]
            # Rotate around Y
            rx = p[:, 0] * cos_a + p[:, 2] * sin_a
            ry = p[:, 1] - self.center_y
            rz = -p[:, 0] * sin_a + p[:, 2] * cos_a

            # Downward pitch camera (+z back projects higher, -z front projects lower)
            py_cam = ry * self.cos_p + rz * self.sin_p
            pz_cam = -ry * self.sin_p + rz * self.cos_p + self.cam_dist

            in_front = pz_cam > 0.45
            inv_z = np.where(in_front, 1.0 / np.maximum(pz_cam, 0.45), 0.0)
            sx = np.rint(cx + rx * inv_z * scale * self.aspect_y).astype(np.int32)
            sy = np.rint(cy - py_cam * inv_z * scale).astype(np.int32)

            in_view = in_front & (sx >= 0) & (sx < width) & (sy >= 0) & (sy < height)
            if np.any(in_view):
                # Sub-index original masked arrays only for on-screen points
                idx_vis = np.flatnonzero(mask_t)[in_view]
                sx_v = sx[in_view]
                sy_v = sy[in_view]
                z_v = pz_cam[in_view]

                n_v = self.static["nrm"][idx_vis]
                c_v = self.static["col"][idx_vis]
                sp_v = self.static["spec"][idx_vis]
                em_v = self.static["emis"][idx_vis]
                gl_v = self.static["glyph"][idx_vis]

                # Rotate normals around Y
                nx = n_v[:, 0] * cos_a + n_v[:, 2] * sin_a
                ny = n_v[:, 1]
                nz = -n_v[:, 0] * sin_a + n_v[:, 2] * cos_a

                ndotl_key = np.maximum(
                    0.0, nx * self.light_key[0] + ny * self.light_key[1] + nz * self.light_key[2]
                )
                ndotl_fill = np.maximum(
                    0.0, nx * self.light_fill[0] + ny * self.light_fill[1] + nz * self.light_fill[2]
                )

                lit = 0.28 + 0.74 * ndotl_key + 0.24 * ndotl_fill

                # Compute specular only on shiny points (ornaments, ribbons)
                spec_term = np.zeros_like(sp_v)
                shiny = sp_v > 0.12
                if np.any(shiny):
                    ndoth = np.maximum(
                        0.0,
                        nx[shiny] * self.half_vec[0]
                        + ny[shiny] * self.half_vec[1]
                        + nz[shiny] * self.half_vec[2],
                    )
                    # Fast power 16 via squaring
                    p2 = ndoth * ndoth
                    p4 = p2 * p2
                    p8 = p4 * p4
                    spec_term[shiny] = sp_v[shiny] * (p8 * p8)

                star_pulse = 1.0 + 0.14 * math.sin(t * 4.5)
                col_v = c_v * (lit[:, None] * (1.0 - em_v[:, None]) + em_v[:, None] * star_pulse)
                if np.any(shiny):
                    col_v[shiny] += spec_term[shiny, None] * np.array([1.0, 0.98, 0.92], dtype=np.float32)

                if not self.skip_intro:
                    fade = np.clip((eff_t - t0_all[idx_vis]) / 0.26, 0.0, 1.0)
                    col_v *= fade[:, None]

                col_v = np.clip(col_v, 0.0, 1.0)

                # Blend perceptual luminance & max-channel so vivid reds/blues/greens get rich ASCII density
                perc_lum = 0.299 * col_v[:, 0] + 0.587 * col_v[:, 1] + 0.114 * col_v[:, 2]
                max_ch = np.maximum(np.maximum(col_v[:, 0], col_v[:, 1]), col_v[:, 2])
                density = np.clip((0.48 * perc_lum + 0.52 * max_ch) ** 0.80, 0.0, 1.0)
                density = np.clip(density * (0.92 + 0.25 * em_v), 0.0, 1.0)

                # Back-to-front Z-buffer assignment
                order = np.argsort(-z_v)
                ox = sx_v[order]
                oy = sy_v[order]
                oz = z_v[order]
                lum_buf[oy, ox] = density[order]
                rgb_buf[oy, ox] = col_v[order]
                glyph_buf[oy, ox] = gl_v[order]
                depth_buf[oy, ox] = oz

                # Soft golden halo around star core points (not rays)
                star_core = (em_v[order] > 0.85) & (gl_v[order] == 0)
                if np.any(star_core):
                    ex = ox[star_core]
                    ey = oy[star_core]
                    ec = col_v[order][star_core] * 0.26
                    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        ny_g = ey + dy
                        nx_g = ex + dx
                        valid = (ny_g >= 0) & (ny_g < height) & (nx_g >= 0) & (nx_g < width)
                        if np.any(valid):
                            rgb_buf[ny_g[valid], nx_g[valid]] = np.clip(
                                rgb_buf[ny_g[valid], nx_g[valid]] + ec[valid], 0.0, 1.0
                            )
                            lum_buf[ny_g[valid], nx_g[valid]] = np.clip(
                                np.maximum(lum_buf[ny_g[valid], nx_g[valid]], 0.28), 0.0, 1.0
                            )

        # --- 2. Twinkling 170 Fairy Lights (with soft neighbor bloom) ---
        l_pos, l_col, l_int = self.lights.sample(eff_t)
        if l_pos.shape[0] > 0:
            lrx = l_pos[:, 0] * cos_a + l_pos[:, 2] * sin_a
            lry = l_pos[:, 1] - self.center_y
            lrz = -l_pos[:, 0] * sin_a + l_pos[:, 2] * cos_a

            lpy = lry * self.cos_p + lrz * self.sin_p
            lpz = -lry * self.sin_p + lrz * self.cos_p + self.cam_dist

            in_front = lpz > 0.45
            inv_z = np.where(in_front, 1.0 / np.maximum(lpz, 0.45), 0.0)
            lsx = np.rint(cx + lrx * inv_z * scale * self.aspect_y).astype(np.int32)
            lsy = np.rint(cy - lpy * inv_z * scale).astype(np.int32)

            in_view = in_front & (lsx >= 0) & (lsx < width) & (lsy >= 0) & (lsy < height)
            if np.any(in_view):
                lsx = lsx[in_view]
                lsy = lsy[in_view]
                lpz = lpz[in_view]
                lc = l_col[in_view]
                li = l_int[in_view]

                visible = (lpz - 0.08) <= depth_buf[lsy, lsx]
                if np.any(visible):
                    vx = lsx[visible]
                    vy = lsy[visible]
                    vz = lpz[visible]
                    vc = lc[visible]
                    vi = li[visible]

                    order = np.argsort(-vz)
                    vx, vy, vc, vi = vx[order], vy[order], vc[order], vi[order]
                    rgb_buf[vy, vx] = np.clip(vc * 1.18, 0.0, 1.0)
                    lum_buf[vy, vx] = np.clip(0.70 + 0.30 * vi, 0.0, 1.0)
                    glyph_buf[vy, vx] = np.where(vi > 0.92, ord("*"), ord("o")).astype(np.uint8)
                    depth_buf[vy, vx] = np.minimum(depth_buf[vy, vx], vz[order])

                    # Soft bloom onto neighboring cells
                    halo_col = vc * 0.24
                    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        ny_g = vy + dy
                        nx_g = vx + dx
                        ok = (ny_g >= 0) & (ny_g < height) & (nx_g >= 0) & (nx_g < width)
                        if np.any(ok):
                            rgb_buf[ny_g[ok], nx_g[ok]] = np.clip(
                                rgb_buf[ny_g[ok], nx_g[ok]] + halo_col[ok], 0.0, 1.0
                            )
                            lum_buf[ny_g[ok], nx_g[ok]] = np.clip(
                                np.maximum(lum_buf[ny_g[ok], nx_g[ok]], 0.22 * vi[ok]), 0.0, 1.0
                            )

        # --- 3. Falling 3D Snowflakes (delicate . * + glyphs, depth-occluded) ---
        if self.show_snow:
            s_pos, s_col, s_gl = self.snow.sample(t)
            snow_a = angle_rad * 0.25
            cs, ss = math.cos(snow_a), math.sin(snow_a)
            srx = s_pos[:, 0] * cs + s_pos[:, 2] * ss
            sry = s_pos[:, 1] - self.center_y
            srz = -s_pos[:, 0] * ss + s_pos[:, 2] * cs

            spy = sry * self.cos_p + srz * self.sin_p
            spz = -sry * self.sin_p + srz * self.cos_p + self.cam_dist

            in_front = spz > 0.65
            inv_z = np.where(in_front, 1.0 / np.maximum(spz, 0.65), 0.0)
            ssx = np.rint(cx + srx * inv_z * scale * self.aspect_y).astype(np.int32)
            ssy = np.rint(cy - spy * inv_z * scale).astype(np.int32)

            in_view = in_front & (ssx >= 0) & (ssx < width) & (ssy >= 0) & (ssy < height)
            if np.any(in_view):
                ssx = ssx[in_view]
                ssy = ssy[in_view]
                spz = spz[in_view]
                sc = s_col[in_view]
                sg = s_gl[in_view]
                visible = spz < depth_buf[ssy, ssx]
                if np.any(visible):
                    vx = ssx[visible]
                    vy = ssy[visible]
                    vz = spz[visible]
                    vc = sc[visible]
                    vg = sg[visible]
                    depth_fade = np.clip(1.22 - vz / 7.8, 0.28, 1.0)
                    rgb_buf[vy, vx] = np.clip(vc * depth_fade[:, None], 0.0, 1.0)
                    lum_buf[vy, vx] = np.clip(0.30 + 0.50 * depth_fade, 0.0, 0.90)
                    glyph_buf[vy, vx] = np.where(vz > 5.2, ord("."), vg).astype(np.uint8)

        # Combine luminance ramp with explicit glyph overrides
        ramp_idx = np.clip((lum_buf * (RAMP_LEN - 1)).astype(np.int32), 0, RAMP_LEN - 1)
        ramp_idx[lum_buf <= 0.05] = 0
        char_grid = self._ramp_ascii[ramp_idx]
        override = glyph_buf > 0
        char_grid[override] = glyph_buf[override]

        active_letters = int(np.count_nonzero(char_grid != 32))
        return char_grid, rgb_buf, active_letters

    def render_frame(
        self,
        width: int,
        height: int,
        t: float,
        angle_deg: float,
        paused: bool = False,
    ) -> Tuple[str, int]:
        """Render a complete ANSI-encoded terminal frame and return (frame_str, letter_count)."""
        char_grid, rgb_buf, active_letters = self._project_and_rasterize(
            width, height, t, math.radians(angle_deg)
        )

        # Quantize RGB to step 8 (32 levels/channel) for super-fast cached ANSI encoding
        rgb_u8 = (np.clip(rgb_buf * 255.0, 0.0, 255.0).astype(np.uint8) & 0xF8)

        # Build HUD & festive greeting overlay map
        hud_lines: Dict[int, List[Tuple[int, str, str]]] = {}
        dim_gray = "\x1b[38;2;140;148;160m"
        soft_red = "\x1b[38;2;215;112;118m"
        warm_gold = "\x1b[1;38;2;254;240;138m"
        cream_gold = "\x1b[1;38;2;254;243;199m"

        # Top-center recipient greeting
        if self.to_text and height >= 12:
            top_banner = f"*  {self.to_text}  *"
            if width > len(top_banner) + 16:
                col_start = max(1, (width - len(top_banner)) // 2)
                hud_lines.setdefault(1, []).append((col_start, top_banner, warm_gold))

        # Centered message directly underneath the Christmas tree
        if self.bottom_text and height >= 14:
            if width > len(self.bottom_text) + 4:
                col_start = max(1, (width - len(self.bottom_text)) // 2)
                hud_lines.setdefault(height - 2, []).append((col_start, self.bottom_text, cream_gold))

        timer_str = f"t {t:05.2f}s"
        if width > len(timer_str) + 2:
            hud_lines.setdefault(0, []).append((width - len(timer_str) - 1, timer_str, soft_red))

        if height >= 8 and width >= 36:
            rot_mod = angle_deg % 360.0
            eff_t = t + (10.0 if self.skip_intro else 0.0)
            active_lights = int(np.count_nonzero(eff_t >= self.lights.t0))
            status_suffix = "  [PAUSED]" if paused else ""
            line1 = f"{self.label}{status_suffix}"
            line2 = f"rotation {rot_mod:6.2f}°    lights {active_lights}"
            line3 = f"letters {active_letters:,}"
            hud_lines.setdefault(height - 3, []).append((1, line1[: width - 2], dim_gray))
            hud_lines.setdefault(height - 2, []).append((1, line2[: width - 2], dim_gray))
            hud_lines.setdefault(height - 1, []).append((1, line3[: width - 2], dim_gray))

        out_rows: List[str] = ["\x1b[H"]
        ansi_cache = self._ansi_cache
        blank_row = " " * width
        char_rows = char_grid.tolist()
        rgb_rows = rgb_u8.tolist()

        for y in range(height):
            hud_items = hud_lines.get(y)
            c_row = char_rows[y]

            if hud_items is None and max(c_row) == 32:
                out_rows.append(blank_row)
                if y < height - 1:
                    out_rows.append("\n")
                continue

            hud_chars: Optional[Dict[int, Tuple[str, str]]] = None
            if hud_items is not None:
                hud_chars = {}
                for start_col, text, color_seq in hud_items:
                    for offset, ch in enumerate(text):
                        c_pos = start_col + offset
                        if 0 <= c_pos < width:
                            hud_chars[c_pos] = (ch, color_seq)

            parts: List[str] = []
            last_color = ""
            r_row = rgb_rows[y]

            for x in range(width):
                if hud_chars is not None and x in hud_chars:
                    ch, col_seq = hud_chars[x]
                    if col_seq != last_color:
                        parts.append(col_seq)
                        last_color = col_seq
                    parts.append(ch)
                    continue

                code = c_row[x]
                if code == 32:
                    parts.append(" ")
                    continue

                rgb_key = (r_row[x][0], r_row[x][1], r_row[x][2])
                col_seq = ansi_cache.get(rgb_key)
                if col_seq is None:
                    col_seq = f"\x1b[38;2;{rgb_key[0]};{rgb_key[1]};{rgb_key[2]}m"
                    ansi_cache[rgb_key] = col_seq
                if col_seq != last_color:
                    parts.append(col_seq)
                    last_color = col_seq
                parts.append(chr(code))

            if last_color:
                parts.append("\x1b[0m")
            out_rows.append("".join(parts))
            if y < height - 1:
                out_rows.append("\n")

        return "".join(out_rows), active_letters


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="3D Rotating True-Color ASCII Christmas Tree in Python + NumPy"
    )
    parser.add_argument("--fps", type=float, default=30.0, help="Target FPS (default: 30)")
    parser.add_argument(
        "--speed", type=float, default=24.0, help="Rotation speed in deg/s (default: 24)"
    )
    parser.add_argument(
        "--no-intro", action="store_true", help="Skip the bottom-to-top growth intro"
    )
    parser.add_argument(
        "--label",
        type=str,
        default="ASCII Christmas Tree · 2026",
        help="Custom label shown in the bottom-left HUD",
    )
    parser.add_argument(
        "--to",
        type=str,
        default="To Namkhang",
        help="Top centered recipient text (default: 'To Namkhang')",
    )
    parser.add_argument(
        "--message",
        type=str,
        default="Happy Christmas Day's",
        help="Centered greeting below the tree (default: \"Happy Christmas Day's\")",
    )
    parser.add_argument("--seed", type=int, default=2026, help="Random seed (default: 2026)")
    parser.add_argument(
        "--duration",
        type=float,
        default=0.0,
        help="Optional auto-exit duration in seconds (0 = run until quit)",
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Run a headless render benchmark and print performance stats",
    )
    return parser.parse_args()


def run_benchmark(args: argparse.Namespace) -> None:
    renderer = AsciiTreeRenderer(
        seed=args.seed,
        label=args.label,
        skip_intro=args.no_intro,
        to_text=args.to,
        bottom_text=args.message,
    )
    width, height = 120, 40
    test_times = [0.25, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 15.0]
    times_ms: List[float] = []
    letter_counts: List[Tuple[float, int]] = []

    # Warm up cache once
    renderer.render_frame(width, height, 10.0, 240.0)

    for t in test_times:
        t0 = time.perf_counter()
        _, letters = renderer.render_frame(width, height, t, t * args.speed)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        times_ms.append(dt_ms)
        letter_counts.append((t, letters))

    avg_ms = sum(times_ms) / len(times_ms)
    max_ms = max(times_ms)
    print(f"Benchmark ({width}x{height}, {renderer.static['pos'].shape[0]:,} static pts):")
    print(f"  Avg frame time: {avg_ms:.2f} ms ({1000.0 / max(avg_ms, 0.01):.1f} FPS capable)")
    print(f"  Max frame time: {max_ms:.2f} ms")
    print("  Growth progression (t -> rendered letters):")
    for t_val, count in letter_counts:
        print(f"    t={t_val:5.2f}s -> {count:,} letters")


def main() -> None:
    args = parse_args()
    if args.benchmark:
        run_benchmark(args)
        return

    renderer = AsciiTreeRenderer(
        seed=args.seed,
        label=args.label,
        skip_intro=args.no_intro,
        to_text=args.to,
        bottom_text=args.message,
    )
    is_tty = sys.stdin.isatty() and sys.stdout.isatty()
    old_term_settings = None
    running = True

    def handle_sigint(_signum: int, _frame: object) -> None:
        nonlocal running
        running = False

    signal.signal(signal.SIGINT, handle_sigint)
    signal.signal(signal.SIGTERM, handle_sigint)

    try:
        if is_tty:
            old_term_settings = termios.tcgetattr(sys.stdin.fileno())
            tty.setcbreak(sys.stdin.fileno())
            sys.stdout.write("\x1b[?1049h\x1b[?25l\x1b[2J\x1b[H")
            sys.stdout.flush()

        frame_dt = 1.0 / max(1.0, args.fps)
        speed_deg = args.speed
        paused = False
        elapsed = 0.0
        angle_deg = 0.0
        prev_wall = time.perf_counter()

        while running:
            now = time.perf_counter()
            dt = min(0.1, now - prev_wall)
            prev_wall = now

            elapsed += dt
            if not paused:
                angle_deg += speed_deg * dt

            if args.duration > 0.0 and elapsed >= args.duration:
                break

            if is_tty and select.select([sys.stdin], [], [], 0.0)[0]:
                key = sys.stdin.read(1)
                if key in ("q", "Q", "\x03"):
                    break
                elif key == " ":
                    paused = not paused
                elif key in ("r", "R"):
                    elapsed = 0.0
                    renderer.skip_intro = False
                elif key in ("s", "S"):
                    renderer.show_snow = not renderer.show_snow
                elif key in ("+", "="):
                    speed_deg = min(120.0, speed_deg + 8.0)
                elif key in ("-", "_"):
                    speed_deg = max(-120.0, speed_deg - 8.0)

            term_size = shutil.get_terminal_size((100, 36))
            width = max(40, term_size.columns)
            height = max(18, term_size.lines)

            frame_str, _ = renderer.render_frame(width, height, elapsed, angle_deg, paused=paused)
            sys.stdout.write(frame_str)
            sys.stdout.flush()

            render_time = time.perf_counter() - now
            sleep_time = frame_dt - render_time
            if sleep_time > 0.0:
                time.sleep(sleep_time)

    finally:
        if is_tty:
            if old_term_settings is not None:
                termios.tcsetattr(sys.stdin.fileno(), termios.TCSADRAIN, old_term_settings)
            sys.stdout.write("\x1b[0m\x1b[?25h\x1b[?1049l")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
