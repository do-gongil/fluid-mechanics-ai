
import math
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from shapely.geometry import Polygon, LineString, box
from shapely import affinity
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, confusion_matrix, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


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
    _, submerged, _, B, _ = equilibrium_at_heel(poly, KG, density_ratio, delta_deg)
    # Restoring-arm sign convention: positive if it opposes positive heel
    GZ = -B[0]
    return GZ / math.sin(math.radians(delta_deg))


# -----------------------------
# Dataset + ML
# -----------------------------
def sample_case(rng: np.random.Generator):
    shape = rng.choice(["rectangle", "triangle", "semicircle"])

    if shape == "rectangle":
        dim1 = float(rng.uniform(1.0, 4.0))   # width
        dim2 = float(rng.uniform(0.8, 3.0))   # height
        char_height = dim2
    elif shape == "triangle":
        dim1 = float(rng.uniform(1.0, 4.0))
        dim2 = float(rng.uniform(1.0, 3.5))
        char_height = dim2
    else:
        dim1 = float(rng.uniform(0.6, 2.2))   # radius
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
            ("scaler", StandardScaler())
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
# Visualisation
# -----------------------------
def draw_polygon(ax, poly, **kwargs):
    if poly.is_empty:
        return
    x, y = poly.exterior.xy
    ax.fill(x, y, **kwargs)


def righting_curve(poly, KG, density_ratio, fluid_density=1000.0, g=9.81, theta_max=25.0, n=101):
    thetas = np.linspace(-theta_max, theta_max, n)
    target_area = poly.area * density_ratio
    weight = fluid_density * g * target_area  # per unit length
    arms = []
    moments = []
    bx_vals = []
    for theta in thetas:
        _, submerged, G_world, B, _ = equilibrium_at_heel(poly, KG, density_ratio, theta)
        GZ = -B[0]  # positive if restoring for positive heel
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

    # geometry limits
    xs, ys = [], []
    for shifted, submerged, G_world, B in all_polys:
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
        moment = 1000.0 * 9.81 * (poly.area * density_ratio) * GZ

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
            fontsize=12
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
# Main execution
# -----------------------------
def main():
    out_dir = Path("/mnt/data/buoyancy_project_outputs")
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(42)

    # 1) Generate dataset
    n_samples = 3000
    df = pd.DataFrame([sample_case(rng) for _ in range(n_samples)])
    dataset_path = out_dir / "gm_dataset.csv"
    df.to_csv(dataset_path, index=False)

    # 2) Train models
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

    # 3) Physics validation using small-angle theory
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

    # 4) Save models
    joblib.dump(regressor, out_dir / "gm_regressor.joblib")
    joblib.dump(classifier, out_dir / "stability_classifier.joblib")

    # 5) Create animation
    anim_path = out_dir / "righting_moment_animation.gif"
    save_animation(
        shape="rectangle",
        dim1=2.8,
        dim2=1.4,
        density_ratio=0.52,
        KG=0.62,
        out_path=anim_path,
    )

    # 6) Save summary figure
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

    # 7) Write JSON metrics
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    # 8) Write report
    report = f"""# Project 2-2 수행 결과: 부력과 안정성 시뮬레이션 + 신경망 기반 전복 예측

## 1. 구현 범위
- 단면 3종: rectangle, triangle, semicircle
- 경사각(heel angle)에 따른 잠긴 형상 재계산
- 부심(Center of Buoyancy) 추적
- 초기 메타센터 높이 GM 계산
- 3,000개 시뮬레이션 데이터 생성
- MLPRegressor / MLPClassifier 학습
- 복원모멘트 곡선 GIF 애니메이션 생성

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
- 안정 비율: {df["stable"].mean():.3f}
- GM 회귀 RMSE: {rmse:.6f}
- 정규화 RMSE (test GM range 기준): {100*nrmse_range:.3f}%
- 정규화 RMSE (mean |GM| 기준): {100*nrmse_meanabs:.3f}%
- GM 회귀 R^2: {r2:.6f}
- 안정/불안정 분류 정확도: {100*acc:.3f}%
- Confusion matrix: {cm}

## 4. 물리 검증
- small-angle 수치 GM 과 공식 GM 의 평균 상대오차:
  - {100*validation_df["relative_error"].mean():.3f}%

## 5. 생성 파일
- gm_dataset.csv
- gm_regressor.joblib
- stability_classifier.joblib
- physics_validation.csv
- metrics.json
- summary_metrics.png
- righting_moment_animation.gif

## 6. 실행 방법
```bash
python buoyancy_stability_project.py
```

## 7. 해석
- GM > 0이면 초기 복원성이 존재하므로 안정으로 분류
- KG가 커질수록 GM이 감소하여 불안정 확률이 증가
- waterline beam 이 커질수록 BM = I/V 항이 증가하여 안정성이 증가하는 경향이 나타남
"""
    (out_dir / "REPORT.md").write_text(report, encoding="utf-8")

    # 9) Save source code copy inside output folder for convenience
    src_path = Path(__file__)
    if src_path.exists():
        (out_dir / "buoyancy_stability_project.py").write_text(src_path.read_text(encoding="utf-8"), encoding="utf-8")

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
