import argparse
import json
import math
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
from shapely import affinity
from shapely.geometry import LineString, Polygon, box
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, confusion_matrix, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    import tkinter as tk
    from tkinter import ttk, messagebox
except Exception:  # pragma: no cover - optional GUI dependency at runtime
    tk = None
    ttk = None
    messagebox = None


# -----------------------------
# Constants
# -----------------------------
SHAPES = ["rectangle", "triangle", "semicircle"]
PARAM_RANGES = {
    "rectangle": {"dim1": (1.0, 4.0), "dim2": (0.8, 3.0)},
    "triangle": {"dim1": (1.0, 4.0), "dim2": (1.0, 3.5)},
    "semicircle": {"dim1": (0.6, 2.2), "dim2": (0.0, 0.0)},
}
HEEL_LIMIT_DEG = 30.0
DEFAULT_FLUID_DENSITY = 1000.0
DEFAULT_GRAVITY = 9.81


# -----------------------------
# Geometry builders
# -----------------------------
def rectangle_polygon(width: float, height: float) -> Polygon:
    return Polygon([(-width / 2, 0.0), (width / 2, 0.0), (width / 2, height), (-width / 2, height)])



def triangle_polygon(width: float, height: float) -> Polygon:
    return Polygon([(-width / 2, 0.0), (width / 2, 0.0), (0.0, height)])



def semicircle_polygon(radius: float, n: int = 240) -> Polygon:
    # Lower semicircle with flat diameter at the top (y = radius), curved bottom.
    angles = np.linspace(0.0, math.pi, n)
    arc = [(radius * np.cos(t), radius - radius * np.sin(t)) for t in angles]
    pts = [(radius, radius)] + arc + [(-radius, radius)]
    return Polygon(pts)



def build_shape(shape: str, dim1: float, dim2: float = 0.0) -> Polygon:
    if shape == "rectangle":
        return rectangle_polygon(dim1, dim2)
    if shape == "triangle":
        return triangle_polygon(dim1, dim2)
    if shape == "semicircle":
        return semicircle_polygon(dim1)
    raise ValueError(f"Unknown shape: {shape}")


# -----------------------------
# Hydrostatics helpers
# -----------------------------
def submerged_polygon_below(poly: Polygon, waterline_y: float):
    minx, miny, maxx, maxy = poly.bounds
    span = max(maxx - minx, maxy - miny) + 10.0
    water_region = box(minx - span, -1000.0, maxx + span, waterline_y)
    return poly.intersection(water_region)



def find_upright_waterline(poly: Polygon, density_ratio: float):
    target_area = poly.area * density_ratio
    minx, miny, maxx, maxy = poly.bounds
    lo, hi = miny - 1.0, maxy + 1.0

    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if submerged_polygon_below(poly, mid).area < target_area:
            lo = mid
        else:
            hi = mid

    wl = 0.5 * (lo + hi)
    return wl, submerged_polygon_below(poly, wl)



def waterline_beam(poly: Polygon, waterline_y: float) -> float:
    minx, miny, maxx, maxy = poly.bounds
    span = max(maxx - minx, maxy - miny) + 10.0
    line = LineString([(minx - span, waterline_y), (maxx + span, waterline_y)])
    inter = poly.boundary.intersection(line)

    xs = []
    geoms = getattr(inter, "geoms", [inter])
    for geom in geoms:
        if geom.geom_type == "Point":
            xs.append(geom.x)
        elif geom.geom_type == "LineString":
            xs.extend([xy[0] for xy in geom.coords])

    if len(xs) < 2:
        return 0.0
    return max(xs) - min(xs)



def initial_gm(shape: str, dim1: float, dim2: float, density_ratio: float, KG: float):
    poly = build_shape(shape, dim1, dim2)
    wl, submerged = find_upright_waterline(poly, density_ratio)

    KB = submerged.centroid.y
    beam = waterline_beam(poly, wl)
    BM = beam**3 / (12.0 * submerged.area)  # unit longitudinal length
    GM = KB + BM - KG

    return {
        "poly": poly,
        "waterline": wl,
        "submerged": submerged,
        "KB": KB,
        "BM": BM,
        "GM": GM,
        "waterline_beam": beam,
        "area_total": poly.area,
        "area_displaced": submerged.area,
    }



def submerged_polygon_world(poly_world: Polygon):
    minx, miny, maxx, maxy = poly_world.bounds
    span = max(maxx - minx, maxy - miny) + 10.0
    water_region = box(minx - span, -1000.0, maxx + span, 0.0)
    return poly_world.intersection(water_region)



def equilibrium_at_heel(poly_body: Polygon, KG: float, density_ratio: float, theta_deg: float):
    target_area = poly_body.area * density_ratio
    G = (0.0, KG)

    rotated = affinity.rotate(poly_body, theta_deg, origin=G, use_radians=False)

    def area_at(y_shift: float) -> float:
        shifted = affinity.translate(rotated, yoff=y_shift)
        return submerged_polygon_world(shifted).area

    lo, hi = -20.0, 20.0
    while area_at(lo) < target_area:
        lo *= 2.0
    while area_at(hi) > target_area:
        hi *= 2.0

    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if area_at(mid) >= target_area:
            lo = mid
        else:
            hi = mid

    y_shift = 0.5 * (lo + hi)
    shifted = affinity.translate(rotated, yoff=y_shift)
    submerged = submerged_polygon_world(shifted)
    B = submerged.centroid
    G_world = (0.0, KG + y_shift)

    return shifted, submerged, G_world, (B.x, B.y), y_shift



def numeric_gm(shape: str, dim1: float, dim2: float, density_ratio: float, KG: float, delta_deg: float = 1.0) -> float:
    poly = build_shape(shape, dim1, dim2)
    _, _, _, B, _ = equilibrium_at_heel(poly, KG, density_ratio, delta_deg)
    GZ = -B[0]
    return GZ / math.sin(math.radians(delta_deg))


# -----------------------------
# Dataset + ML
# -----------------------------
def sample_case(rng: np.random.Generator):
    shape = rng.choice(SHAPES)

    if shape == "rectangle":
        dim1 = float(rng.uniform(1.0, 4.0))
        dim2 = float(rng.uniform(0.8, 3.0))
        char_height = dim2
    elif shape == "triangle":
        dim1 = float(rng.uniform(1.0, 4.0))
        dim2 = float(rng.uniform(1.0, 3.5))
        char_height = dim2
    else:
        dim1 = float(rng.uniform(0.6, 2.2))
        dim2 = 0.0
        char_height = dim1

    density_ratio = float(rng.uniform(0.25, 0.85))
    KG = float(rng.uniform(0.05 * char_height, 1.25 * char_height))

    hydro = initial_gm(shape, dim1, dim2, density_ratio, KG)

    return {
        "shape": shape,
        "dim1": dim1,
        "dim2": dim2,
        "density_ratio": density_ratio,
        "KG": KG,
        "GM": hydro["GM"],
        "stable": int(hydro["GM"] > 0.0),
        "KB": hydro["KB"],
        "BM": hydro["BM"],
        "waterline_beam": hydro["waterline_beam"],
        "displaced_area": hydro["area_displaced"],
    }



def build_models(random_state: int = 42):
    preprocess = ColumnTransformer([
        ("shape", OneHotEncoder(handle_unknown="ignore"), ["shape"]),
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]), ["dim1", "dim2", "density_ratio", "KG"]),
    ])

    regressor = Pipeline([
        ("preprocess", preprocess),
        ("mlp", MLPRegressor(
            hidden_layer_sizes=(64, 64),
            activation="relu",
            solver="adam",
            random_state=random_state,
            max_iter=2000,
            early_stopping=True,
        )),
    ])

    classifier = Pipeline([
        ("preprocess", preprocess),
        ("mlp", MLPClassifier(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            solver="adam",
            random_state=random_state,
            max_iter=2000,
            early_stopping=True,
        )),
    ])
    return regressor, classifier


# -----------------------------
# Visualisation helpers
# -----------------------------
def draw_polygon(ax, poly, **kwargs):
    if poly.is_empty:
        return
    x, y = poly.exterior.xy
    ax.fill(x, y, **kwargs)



def righting_curve(poly, KG, density_ratio, fluid_density=DEFAULT_FLUID_DENSITY, g=DEFAULT_GRAVITY, theta_max=25.0, n=101):
    thetas = np.linspace(-theta_max, theta_max, n)
    target_area = poly.area * density_ratio
    weight = fluid_density * g * target_area
    arms = []
    moments = []
    bx_vals = []
    for theta in thetas:
        _, _, _, B, _ = equilibrium_at_heel(poly, KG, density_ratio, theta)
        GZ = -B[0]
        arms.append(GZ)
        moments.append(weight * GZ)
        bx_vals.append(B[0])
    return thetas, np.array(arms), np.array(moments), np.array(bx_vals)



def save_animation(shape, dim1, dim2, density_ratio, KG, out_path: Path):
    poly = build_shape(shape, dim1, dim2)
    thetas, arms, moments, _ = righting_curve(poly, KG, density_ratio)

    fig = plt.figure(figsize=(11, 5))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.2])
    ax_geom = fig.add_subplot(gs[0, 0])
    ax_curve = fig.add_subplot(gs[0, 1])

    frames = np.linspace(-20.0, 20.0, 61)

    all_polys = []
    for th in frames:
        shifted, submerged, G_world, B, _ = equilibrium_at_heel(poly, KG, density_ratio, th)
        all_polys.append((shifted, submerged, G_world, B))

    xs, ys = [], []
    for shifted, _, G_world, B in all_polys:
        minx, miny, maxx, maxy = shifted.bounds
        xs.extend([minx, maxx, B[0], G_world[0]])
        ys.extend([miny, maxy, B[1], G_world[1]])
    pad_x = 0.5 * (max(xs) - min(xs) + 1.0)
    pad_y = 0.2 * (max(ys) - min(ys) + 1.0)

    def update(i):
        ax_geom.clear()
        ax_curve.clear()

        theta = frames[i]
        shifted, submerged, G_world, B, _ = equilibrium_at_heel(poly, KG, density_ratio, theta)
        GZ = -B[0]
        moment = DEFAULT_FLUID_DENSITY * DEFAULT_GRAVITY * (poly.area * density_ratio) * GZ

        draw_polygon(ax_geom, shifted, color="#d9d9d9", alpha=0.75, edgecolor="black")
        draw_polygon(ax_geom, submerged, color="#7db7ff", alpha=0.85, edgecolor="#2c6fb7")

        ax_geom.axhline(0.0, linewidth=1.5)
        ax_geom.scatter([G_world[0]], [G_world[1]], s=60, marker="x", label="G")
        ax_geom.scatter([B[0]], [B[1]], s=60, marker="o", label="B")
        ax_geom.plot([B[0], B[0]], [-5, 5], linestyle="--", linewidth=1.2)
        ax_geom.set_title(f"Hull heel = {theta:.1f} deg")
        ax_geom.set_aspect("equal", adjustable="box")
        ax_geom.set_xlim(min(xs) - pad_x * 0.15, max(xs) + pad_x * 0.15)
        ax_geom.set_ylim(min(ys) - pad_y * 0.15, max(ys) + pad_y * 0.15)
        ax_geom.legend(loc="upper right")

        ax_curve.plot(thetas, moments, linewidth=2.0)
        ax_curve.scatter([theta], [moment], s=60)
        ax_curve.axhline(0.0, linewidth=1.0)
        ax_curve.axvline(0.0, linewidth=1.0, linestyle="--")
        ax_curve.set_title("Righting moment curve")
        ax_curve.set_xlabel("Heel angle (deg)")
        ax_curve.set_ylabel("Restoring moment (N*m per unit length)")
        ax_curve.set_xlim(thetas.min(), thetas.max())
        ypad = 0.1 * max(1.0, np.max(np.abs(moments)))
        ax_curve.set_ylim(moments.min() - ypad, moments.max() + ypad)

        fig.suptitle(
            f"{shape} | density ratio={density_ratio:.2f} | KG={KG:.3f} m | GZ={GZ:.4f} m",
            fontsize=12,
        )
        return []

    anim = FuncAnimation(fig, update, frames=len(frames), interval=120, blit=False)
    anim.save(out_path, writer=PillowWriter(fps=10))
    plt.close(fig)



def save_static_validation_plot(df: pd.DataFrame, metrics: dict, out_path: Path):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    axes[0].hist(df["GM"], bins=40)
    axes[0].set_title("GM distribution")
    axes[0].set_xlabel("GM (m)")
    axes[0].set_ylabel("Count")

    counts = df["shape"].value_counts().sort_index()
    axes[1].bar(counts.index, counts.values)
    axes[1].set_title("Shape counts")
    axes[1].tick_params(axis="x", rotation=20)

    labels = ["Accuracy", "1 - NRMSE(range)", "R2"]
    vals = [metrics["clf_accuracy"], 1.0 - metrics["reg_nrmse_range"], metrics["reg_r2"]]
    axes[2].bar(labels, vals)
    axes[2].set_ylim(0, 1.05)
    axes[2].set_title("Model score summary")

    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


# -----------------------------
# GUI monitor (Tkinter)
# -----------------------------
def shape_label(shape: str) -> str:
    if shape == "rectangle":
        return "Rectangle"
    if shape == "triangle":
        return "Triangle"
    if shape == "semicircle":
        return "Semicircle"
    return shape



def current_param_ranges(shape: str):
    return PARAM_RANGES[shape]["dim1"], PARAM_RANGES[shape]["dim2"]



def update_interactive_figure(fig, ax_geom, ax_curve, ax_info, params, hydro, pred_gm, pred_label, pred_prob, canvas=None):
    shape = params["shape"]
    dim1 = params["dim1"]
    dim2 = params["dim2"]
    density_ratio = params["density_ratio"]
    KG = params["KG"]
    heel_deg = params["heel_deg"]

    poly = hydro["poly"]
    thetas, _, moments, _ = righting_curve(poly, KG, density_ratio, theta_max=HEEL_LIMIT_DEG, n=121)
    shifted, submerged, G_world, B, _ = equilibrium_at_heel(poly, KG, density_ratio, heel_deg)
    current_gz = -B[0]
    current_moment = DEFAULT_FLUID_DENSITY * DEFAULT_GRAVITY * hydro["area_displaced"] * current_gz

    ax_geom.clear()
    ax_curve.clear()
    ax_info.clear()

    draw_polygon(ax_geom, shifted, color="#d9d9d9", alpha=0.75, edgecolor="black")
    draw_polygon(ax_geom, submerged, color="#7db7ff", alpha=0.85, edgecolor="#2c6fb7")
    ax_geom.axhline(0.0, linewidth=1.3)
    ax_geom.scatter([G_world[0]], [G_world[1]], s=65, marker="x", label="G")
    ax_geom.scatter([B[0]], [B[1]], s=65, marker="o", label="B")
    ax_geom.plot([B[0], B[0]], [-10, 10], linestyle="--", linewidth=1.0, alpha=0.8)
    ax_geom.set_title(f"Geometry @ heel = {heel_deg:.1f} deg")
    ax_geom.set_aspect("equal", adjustable="box")
    minx, miny, maxx, maxy = shifted.bounds
    pad_x = max(0.5, 0.15 * (maxx - minx + 1.0))
    pad_y = max(0.5, 0.15 * (maxy - miny + 1.0))
    ax_geom.set_xlim(minx - pad_x, maxx + pad_x)
    ax_geom.set_ylim(min(miny - pad_y, -0.5), maxy + pad_y)
    ax_geom.legend(loc="upper right")
    ax_geom.grid(alpha=0.25)

    ax_curve.plot(thetas, moments, linewidth=2.0)
    ax_curve.scatter([heel_deg], [current_moment], s=65)
    ax_curve.axhline(0.0, linewidth=1.0)
    ax_curve.axvline(0.0, linewidth=1.0, linestyle="--")
    ax_curve.set_title("Righting moment curve")
    ax_curve.set_xlabel("Heel angle (deg)")
    ax_curve.set_ylabel("Moment (N*m per unit length)")
    ax_curve.set_xlim(thetas.min(), thetas.max())
    ypad = 0.12 * max(1.0, np.max(np.abs(moments)))
    ax_curve.set_ylim(moments.min() - ypad, moments.max() + ypad)
    ax_curve.grid(alpha=0.25)

    ax_info.axis("off")
    status = "Stable" if hydro["GM"] > 0.0 else "Unstable"
    pred_status = "Stable" if pred_label == 1 else "Unstable"
    lines = [
        f"shape: {shape}",
        f"dim1: {dim1:.3f} m",
        f"dim2: {dim2:.3f} m" if shape != "semicircle" else "dim2: N/A",
        f"density ratio: {density_ratio:.2f}",
        f"KG: {KG:.3f} m",
        f"KB: {hydro['KB']:.4f} m",
        f"BM: {hydro['BM']:.4f} m",
        f"GM (physics): {hydro['GM']:.4f} m",
        f"GM (ML): {pred_gm:.4f} m",
        f"physics status: {status}",
        f"model status: {pred_status}",
        f"stable probability: {pred_prob * 100:.2f}%",
        f"GZ at current heel: {current_gz:.4f} m",
        f"moment at current heel: {current_moment:.2f} N*m/m",
    ]
    for idx, line in enumerate(lines):
        color = None
        if "physics status" in line:
            color = "tab:green" if status == "Stable" else "tab:red"
        ax_info.text(0.02, 0.96 - idx * 0.068, line, transform=ax_info.transAxes, fontsize=10.4, color=color)

    fig.suptitle("Buoyancy and stability realtime monitor", fontsize=14)
    if canvas is not None:
        canvas.draw_idle()
    else:
        fig.canvas.draw_idle()

    return current_gz, current_moment


class BuoyancyMonitorApp:
    def __init__(self, root, regressor, classifier, out_dir: Path):
        self.root = root
        self.regressor = regressor
        self.classifier = classifier
        self.out_dir = out_dir
        self.playing = False
        self.direction = 1.0
        self.last_tick = time.perf_counter()
        self._suspend_callbacks = False

        self.root.title("Buoyancy / Stability Interactive Monitor")
        self.root.geometry("1560x900")
        self.root.minsize(1380, 820)

        self.shape_index_var = tk.IntVar(value=0)
        self.shape_name_var = tk.StringVar(value=shape_label(SHAPES[0]))
        self.dim1_var = tk.DoubleVar(value=2.8)
        self.dim2_var = tk.DoubleVar(value=1.4)
        self.density_var = tk.DoubleVar(value=0.52)
        self.kg_ratio_var = tk.DoubleVar(value=0.45)
        self.kg_var = tk.StringVar(value="0.630 m")
        self.heel_var = tk.DoubleVar(value=0.0)
        self.speed_var = tk.DoubleVar(value=8.0)
        self.status_var = tk.StringVar(value="Paused")

        self._build_layout()
        self._refresh_slider_ranges(reset_shape=True)
        self._redraw()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.after(40, self._tick)

    def _build_layout(self):
        self.root.columnconfigure(0, weight=0)
        self.root.columnconfigure(1, weight=1)
        self.root.rowconfigure(0, weight=1)

        controls = ttk.Frame(self.root, padding=12)
        controls.grid(row=0, column=0, sticky="ns")
        controls.columnconfigure(0, weight=1)

        ttk.Label(controls, text="Realtime parameter controls", font=("Segoe UI", 14, "bold")).grid(
            row=0, column=0, sticky="w", pady=(0, 8)
        )
        ttk.Label(
            controls,
            text="형상·적재 조건을 바꾸면 오른쪽 시뮬레이션과 ML 예측이 즉시 갱신됩니다.",
            wraplength=320,
        ).grid(row=1, column=0, sticky="w", pady=(0, 14))

        row = 2
        self.shape_scale = self._make_scale(
            controls,
            row,
            "Shape index (0=rectangle, 1=triangle, 2=semicircle)",
            variable=self.shape_index_var,
            from_=0,
            to=len(SHAPES) - 1,
            resolution=1,
            command=self._on_shape_change,
        )
        row += 2
        ttk.Label(controls, textvariable=self.shape_name_var, font=("Segoe UI", 11, "bold")).grid(
            row=row, column=0, sticky="w", pady=(0, 10)
        )
        row += 1

        self.dim1_scale = self._make_scale(
            controls, row, "Dim1 / width or radius (m)", self.dim1_var, 0.5, 4.0, 0.01, self._on_any_slider
        )
        row += 2
        self.dim2_scale = self._make_scale(
            controls, row, "Dim2 / height (m)", self.dim2_var, 0.0, 3.5, 0.01, self._on_any_slider
        )
        row += 2
        self.density_scale = self._make_scale(
            controls, row, "Density ratio (rho_body / rho_fluid)", self.density_var, 0.25, 0.85, 0.01, self._on_any_slider
        )
        row += 2
        self.kg_ratio_scale = self._make_scale(
            controls, row, "KG ratio (relative to characteristic height)", self.kg_ratio_var, 0.05, 1.25, 0.01, self._on_any_slider
        )
        row += 2
        ttk.Label(controls, text="Computed KG from ratio:").grid(row=row, column=0, sticky="w")
        row += 1
        ttk.Label(controls, textvariable=self.kg_var, font=("Segoe UI", 10, "bold")).grid(row=row, column=0, sticky="w", pady=(0, 8))
        row += 1

        self.heel_scale = self._make_scale(
            controls, row, "Heel angle θ (deg)", self.heel_var, -HEEL_LIMIT_DEG, HEEL_LIMIT_DEG, 0.2, self._on_heel_manual
        )
        row += 2
        self.speed_scale = self._make_scale(
            controls, row, "Playback speed (deg/s)", self.speed_var, 1.0, 30.0, 0.5, self._on_any_slider
        )
        row += 2

        button_row = ttk.Frame(controls)
        button_row.grid(row=row, column=0, sticky="ew", pady=(10, 8))
        for i in range(4):
            button_row.columnconfigure(i, weight=1)

        ttk.Button(button_row, text="Play", command=self.play).grid(row=0, column=0, sticky="ew", padx=(0, 4))
        ttk.Button(button_row, text="Pause", command=self.pause).grid(row=0, column=1, sticky="ew", padx=4)
        ttk.Button(button_row, text="Reset θ", command=self.reset_heel).grid(row=0, column=2, sticky="ew", padx=4)
        ttk.Button(button_row, text="Save snapshot", command=self.save_snapshot).grid(row=0, column=3, sticky="ew", padx=(4, 0))
        row += 1

        ttk.Label(controls, textvariable=self.status_var, font=("Segoe UI", 10, "bold")).grid(
            row=row, column=0, sticky="w", pady=(8, 0)
        )
        row += 1

        notes = (
            "조작 방법\n"
            "- 슬라이더로 형상, 밀도비, KG, 경사각을 변경\n"
            "- Play/Pause 버튼으로 θ 자동 재생/정지\n"
            "- 재생 중에는 -30° ~ +30° 사이에서 왕복 운동\n"
            "- Save snapshot 버튼은 현재 화면을 PNG로 저장"
        )
        ttk.Label(controls, text=notes, justify="left", wraplength=320).grid(row=row, column=0, sticky="nw", pady=(12, 0))

        viz_frame = ttk.Frame(self.root, padding=(6, 8, 10, 10))
        viz_frame.grid(row=0, column=1, sticky="nsew")
        viz_frame.rowconfigure(0, weight=1)
        viz_frame.columnconfigure(0, weight=1)

        self.figure = Figure(figsize=(12.5, 7.3), dpi=100)
        gs = self.figure.add_gridspec(1, 3, width_ratios=[1.05, 1.25, 0.95])
        self.ax_geom = self.figure.add_subplot(gs[0, 0])
        self.ax_curve = self.figure.add_subplot(gs[0, 1])
        self.ax_info = self.figure.add_subplot(gs[0, 2])

        self.canvas = FigureCanvasTkAgg(self.figure, master=viz_frame)
        self.canvas_widget = self.canvas.get_tk_widget()
        self.canvas_widget.grid(row=0, column=0, sticky="nsew")

        toolbar = NavigationToolbar2Tk(self.canvas, viz_frame, pack_toolbar=False)
        toolbar.update()
        toolbar.grid(row=1, column=0, sticky="ew")

    def _make_scale(self, parent, row, text, variable, from_, to, resolution, command):
        wrapper = ttk.Frame(parent)
        wrapper.grid(row=row, column=0, sticky="ew", pady=(0, 6))
        wrapper.columnconfigure(0, weight=1)
        ttk.Label(wrapper, text=text).grid(row=0, column=0, sticky="w")
        scale = tk.Scale(
            wrapper,
            variable=variable,
            from_=from_,
            to=to,
            resolution=resolution,
            orient="horizontal",
            command=command,
            length=330,
        )
        scale.grid(row=1, column=0, sticky="ew")
        return scale

    def _current_shape(self) -> str:
        idx = int(round(self.shape_index_var.get()))
        idx = max(0, min(len(SHAPES) - 1, idx))
        if idx != self.shape_index_var.get():
            self.shape_index_var.set(idx)
        return SHAPES[idx]

    def _characteristic_height(self, shape: str) -> float:
        return float(self.dim1_var.get()) if shape == "semicircle" else float(self.dim2_var.get())

    def _refresh_slider_ranges(self, reset_shape: bool = False):
        shape = self._current_shape()
        self.shape_name_var.set(shape_label(shape))
        (dim1_min, dim1_max), (dim2_min, dim2_max) = current_param_ranges(shape)

        self.dim1_scale.configure(from_=dim1_min, to=dim1_max)
        current_dim1 = float(self.dim1_var.get())
        if reset_shape or current_dim1 < dim1_min or current_dim1 > dim1_max:
            self.dim1_var.set(round(min(max(current_dim1, dim1_min), dim1_max), 3))

        if shape == "semicircle":
            self.dim2_scale.configure(state="disabled", from_=0.0, to=1.0)
            self.dim2_var.set(0.0)
        else:
            self.dim2_scale.configure(state="normal", from_=dim2_min, to=dim2_max)
            current_dim2 = float(self.dim2_var.get())
            if reset_shape or current_dim2 < dim2_min or current_dim2 > dim2_max:
                default_dim2 = 1.4 if shape == "rectangle" else 1.8
                clipped = min(max(default_dim2, dim2_min), dim2_max)
                self.dim2_var.set(round(clipped, 3))

        self._update_kg_label()

    def _update_kg_label(self):
        char_height = self._characteristic_height(self._current_shape())
        kg_value = float(self.kg_ratio_var.get()) * char_height
        self.kg_var.set(f"{kg_value:.3f} m")

    def _build_state(self):
        shape = self._current_shape()
        dim1 = float(self.dim1_var.get())
        dim2 = 0.0 if shape == "semicircle" else float(self.dim2_var.get())
        density_ratio = float(self.density_var.get())
        char_height = self._characteristic_height(shape)
        KG = float(self.kg_ratio_var.get()) * char_height
        heel_deg = float(self.heel_var.get())
        return {
            "shape": shape,
            "dim1": dim1,
            "dim2": dim2,
            "density_ratio": density_ratio,
            "KG": KG,
            "heel_deg": heel_deg,
            "char_height": char_height,
        }

    def _predict(self, state):
        x_live = pd.DataFrame([
            {
                "shape": state["shape"],
                "dim1": state["dim1"],
                "dim2": state["dim2"],
                "density_ratio": state["density_ratio"],
                "KG": state["KG"],
            }
        ])
        pred_gm = float(self.regressor.predict(x_live)[0])
        pred_label = int(self.classifier.predict(x_live)[0])
        if hasattr(self.classifier, "predict_proba"):
            pred_prob = float(self.classifier.predict_proba(x_live)[0, 1])
        else:
            pred_prob = float(pred_label)
        return pred_gm, pred_label, pred_prob

    def _redraw(self):
        state = self._build_state()
        hydro = initial_gm(state["shape"], state["dim1"], state["dim2"], state["density_ratio"], state["KG"])
        pred_gm, pred_label, pred_prob = self._predict(state)
        current_gz, current_moment = update_interactive_figure(
            self.figure,
            self.ax_geom,
            self.ax_curve,
            self.ax_info,
            state,
            hydro,
            pred_gm,
            pred_label,
            pred_prob,
            canvas=self.canvas,
        )

        mode = "Playing" if self.playing else "Paused"
        physics_status = "Stable" if hydro["GM"] > 0.0 else "Unstable"
        self.status_var.set(
            f"{mode} | shape={state['shape']} | θ={state['heel_deg']:.1f}° | GM={hydro['GM']:.4f} m | {physics_status} | GZ={current_gz:.4f} m | M={current_moment:.2f} N·m/m"
        )
        self._update_kg_label()

    def _set_heel(self, new_value: float):
        new_value = max(-HEEL_LIMIT_DEG, min(HEEL_LIMIT_DEG, new_value))
        self._suspend_callbacks = True
        self.heel_var.set(round(new_value, 2))
        self._suspend_callbacks = False

    def _on_shape_change(self, _value=None):
        self._refresh_slider_ranges(reset_shape=False)
        self._redraw()

    def _on_any_slider(self, _value=None):
        if self._suspend_callbacks:
            return
        self._update_kg_label()
        self._redraw()

    def _on_heel_manual(self, _value=None):
        if self._suspend_callbacks:
            return
        self.pause(update_status=False)
        self._redraw()

    def play(self):
        self.playing = True
        self.last_tick = time.perf_counter()
        self._redraw()

    def pause(self, update_status: bool = True):
        self.playing = False
        if update_status:
            self._redraw()

    def reset_heel(self):
        self.pause(update_status=False)
        self._set_heel(0.0)
        self.direction = 1.0
        self._redraw()

    def save_snapshot(self):
        self.out_dir.mkdir(parents=True, exist_ok=True)
        fig_path = self.out_dir / "interactive_monitor_snapshot.png"
        self.figure.savefig(fig_path, dpi=180, bbox_inches="tight")
        if messagebox is not None:
            messagebox.showinfo("Snapshot saved", f"Saved current figure to:\n{fig_path}")

    def _tick(self):
        now = time.perf_counter()
        dt = max(0.0, now - self.last_tick)
        self.last_tick = now

        if self.playing:
            current = float(self.heel_var.get())
            next_angle = current + self.direction * float(self.speed_var.get()) * dt
            if next_angle > HEEL_LIMIT_DEG:
                overshoot = next_angle - HEEL_LIMIT_DEG
                next_angle = HEEL_LIMIT_DEG - overshoot
                self.direction = -1.0
            elif next_angle < -HEEL_LIMIT_DEG:
                overshoot = -HEEL_LIMIT_DEG - next_angle
                next_angle = -HEEL_LIMIT_DEG + overshoot
                self.direction = 1.0
            self._set_heel(next_angle)
            self._redraw()

        self.root.after(40, self._tick)

    def _on_close(self):
        self.playing = False
        self.root.destroy()



def launch_realtime_monitor(regressor, classifier, out_dir: Path):
    if tk is None or ttk is None:
        raise RuntimeError("Tkinter is not available in this Python environment.")

    root = tk.Tk()
    app = BuoyancyMonitorApp(root, regressor, classifier, out_dir)
    root.mainloop()
    return app


# -----------------------------
# Project asset generation
# -----------------------------
def generate_project_assets(out_dir: Path, n_samples: int = 3000):
    rng = np.random.default_rng(42)

    df = pd.DataFrame([sample_case(rng) for _ in range(n_samples)])
    dataset_path = out_dir / "gm_dataset.csv"
    df.to_csv(dataset_path, index=False)

    features = ["shape", "dim1", "dim2", "density_ratio", "KG"]
    X = df[features]
    y_reg = df["GM"]
    y_clf = df["stable"]

    X_train, X_test, y_train_reg, y_test_reg, y_train_clf, y_test_clf = train_test_split(
        X, y_reg, y_clf, test_size=0.2, random_state=42, stratify=y_clf
    )

    regressor, classifier = build_models(random_state=42)
    regressor.fit(X_train, y_train_reg)
    classifier.fit(X_train, y_train_clf)

    pred_reg = regressor.predict(X_test)
    pred_clf = classifier.predict(X_test)

    rmse = float(np.sqrt(mean_squared_error(y_test_reg, pred_reg)))
    reg_range = float(y_test_reg.max() - y_test_reg.min())
    mean_abs_gm = float(np.mean(np.abs(y_test_reg)))
    nrmse_range = float(rmse / reg_range)
    nrmse_meanabs = float(rmse / mean_abs_gm)
    r2 = float(r2_score(y_test_reg, pred_reg))
    acc = float(accuracy_score(y_test_clf, pred_clf))
    cm = confusion_matrix(y_test_clf, pred_clf).tolist()

    validation_cases = [
        ("rectangle", 2.4, 1.3, 0.48, 0.55),
        ("triangle", 2.6, 1.8, 0.52, 0.45),
        ("semicircle", 1.2, 0.0, 0.50, 0.50),
    ]
    validation_rows = []
    for shape, dim1, dim2, ratio, KG in validation_cases:
        analytic = initial_gm(shape, dim1, dim2, ratio, KG)["GM"]
        numeric = numeric_gm(shape, dim1, dim2, ratio, KG, delta_deg=1.0)
        rel_err = abs(analytic - numeric) / max(1e-8, abs(analytic))
        validation_rows.append({
            "shape": shape,
            "dim1": dim1,
            "dim2": dim2,
            "density_ratio": ratio,
            "KG": KG,
            "GM_formula": analytic,
            "GM_numeric_small_angle": numeric,
            "relative_error": rel_err,
        })
    validation_df = pd.DataFrame(validation_rows)
    validation_df.to_csv(out_dir / "physics_validation.csv", index=False)

    joblib.dump(regressor, out_dir / "gm_regressor.joblib")
    joblib.dump(classifier, out_dir / "stability_classifier.joblib")

    save_animation(
        shape="rectangle",
        dim1=2.8,
        dim2=1.4,
        density_ratio=0.52,
        KG=0.62,
        out_path=out_dir / "righting_moment_animation.gif",
    )

    metrics = {
        "reg_rmse": rmse,
        "reg_nrmse_range": nrmse_range,
        "reg_nrmse_meanabs": nrmse_meanabs,
        "reg_r2": r2,
        "clf_accuracy": acc,
        "confusion_matrix": cm,
        "stable_ratio": float(df["stable"].mean()),
        "n_samples": int(len(df)),
        "shape_counts": df["shape"].value_counts().sort_index().to_dict(),
        "validation_mean_relative_error": float(validation_df["relative_error"].mean()),
    }
    save_static_validation_plot(df, metrics, out_dir / "summary_metrics.png")

    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    report = f"""# Project 2-2 수행 결과: 부력과 안정성 시뮬레이션 + 신경망 기반 전복 예측

## 1. 구현 범위
- 단면 3종: rectangle, triangle, semicircle
- 경사각(heel angle)에 따른 잠긴 형상 재계산
- 부심(Center of Buoyancy) 추적
- 초기 메타센터 높이 GM 계산
- 3,000개 시뮬레이션 데이터 생성
- MLPRegressor / MLPClassifier 학습
- 복원모멘트 곡선 GIF 애니메이션 생성
- Tkinter trackbar + Play/Pause 기반 실시간 제어창 추가

## 2. 물리 모델
- 아르키메데스 원리: 잠긴 면적(단위 길이당)이 전체 단면적 x density_ratio와 같도록 물선을 조정
- 초기 GM:
  - KB = upright submerged centroid height
  - BM = I_waterplane / displaced_area
  - GM = KB + BM - KG
- 복원팔:
  - GZ = -x_B
- 복원모멘트:
  - M = rho_f * g * displaced_area * GZ

## 3. 모델 성능
- 샘플 수: {len(df)}
- 안정 비율: {df['stable'].mean():.3f}
- GM 회귀 RMSE: {rmse:.6f}
- 정규화 RMSE (test GM range 기준): {100 * nrmse_range:.3f}%
- 정규화 RMSE (mean |GM| 기준): {100 * nrmse_meanabs:.3f}%
- GM 회귀 R^2: {r2:.6f}
- 안정/불안정 분류 정확도: {100 * acc:.3f}%
- Confusion matrix: {cm}

## 4. 물리 검증
- small-angle 수치 GM 과 공식 GM 의 평균 상대오차:
  - {100 * validation_df['relative_error'].mean():.3f}%

## 5. 생성 파일
- gm_dataset.csv
- gm_regressor.joblib
- stability_classifier.joblib
- physics_validation.csv
- metrics.json
- summary_metrics.png
- righting_moment_animation.gif
- interactive_monitor_snapshot.png (Save snapshot 클릭 시 저장)

## 6. 실행 방법
```bash
python buoyancy_stability_project.py
```

GUI를 띄우지 않고 결과 파일만 생성하려면:
```bash
python buoyancy_stability_project.py --no-gui
```
"""
    (out_dir / "REPORT.md").write_text(report, encoding="utf-8")

    src_path = Path(__file__)
    if src_path.exists():
        (out_dir / "buoyancy_stability_project.py").write_text(src_path.read_text(encoding="utf-8"), encoding="utf-8")

    return regressor, classifier, metrics



def ensure_assets(out_dir: Path, force_retrain: bool = False, n_samples: int = 3000):
    reg_path = out_dir / "gm_regressor.joblib"
    clf_path = out_dir / "stability_classifier.joblib"
    metrics_path = out_dir / "metrics.json"
    required = [reg_path, clf_path, metrics_path]

    if force_retrain or any(not p.exists() for p in required):
        return generate_project_assets(out_dir=out_dir, n_samples=n_samples)

    regressor = joblib.load(reg_path)
    classifier = joblib.load(clf_path)
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    return regressor, classifier, metrics


# -----------------------------
# Main execution
# -----------------------------
def main():
    parser = argparse.ArgumentParser(description="Buoyancy and stability simulator with ML predictor")
    parser.add_argument("--samples", type=int, default=3000, help="number of synthetic samples for training")
    parser.add_argument("--force-retrain", action="store_true", help="rebuild dataset and retrain models")
    parser.add_argument("--no-gui", action="store_true", help="skip realtime Tkinter monitor")
    args = parser.parse_args()

    out_dir = Path("/mnt/data/buoyancy_project_outputs")
    out_dir.mkdir(parents=True, exist_ok=True)

    regressor, classifier, metrics = ensure_assets(
        out_dir=out_dir,
        force_retrain=args.force_retrain,
        n_samples=args.samples,
    )

    print(json.dumps(metrics, indent=2))

    if not args.no_gui:
        try:
            launch_realtime_monitor(regressor, classifier, out_dir)
        except Exception as exc:  # pragma: no cover - desktop dependent
            print("[WARN] Realtime Tkinter monitor could not be started.")
            print(exc)
            print("[HINT] Run this script in a local desktop Python environment with Tk support, or use --no-gui.")


if __name__ == "__main__":
    main()
