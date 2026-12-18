"""
visualize.py — GZ 곡선, 모델 성능, 경사각 애니메이션 시각화
==========================================================
Matplotlib 기반. 정적 그래프와 동적 애니메이션 모두 생성.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import FancyArrowPatch
from shapely.geometry import box

# 한글 폰트 설정
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False


# ═══════════════════════════════════════════
# 1. GZ 곡선 비교 (정적)
# ═══════════════════════════════════════════

def plot_gz_curves(curves_dict: dict, save_path: str = "gz_curves.png"):
    """
    여러 단면의 GZ 곡선을 하나의 그래프에 비교.

    Parameters
    ----------
    curves_dict : dict
        {label: {'thetas': array, 'GZ': array}, ...}
    """
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))

    colors = ['#2196F3', '#FF5722', '#4CAF50']
    for i, (label, curve) in enumerate(curves_dict.items()):
        ax.plot(curve['thetas'], curve['GZ'],
                color=colors[i % 3], linewidth=2.5, label=label)

    ax.axhline(y=0, color='black', linewidth=0.8, linestyle='--')
    ax.set_xlabel('Heel Angle θ (degrees)', fontsize=13)
    ax.set_ylabel('Righting Lever GZ (m)', fontsize=13)
    ax.set_title('GZ Curve Comparison — 3 Cross-Sections', fontsize=15, fontweight='bold')
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 60)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"[저장] {save_path}")


# ═══════════════════════════════════════════
# 2. GM 히트맵 (밀도비 × 형상비)
# ═══════════════════════════════════════════

def plot_gm_heatmap(section_class, param_name: str,
                    s_range=(0.1, 0.95), aspect_range=(0.5, 5.0),
                    n=50, save_path: str = "gm_heatmap.png"):
    """
    GM 값의 2D 히트맵.
    """
    from geometry import RectSection
    from hydrostatics import compute_gm_numerical

    s_arr = np.linspace(s_range[0], s_range[1], n)
    a_arr = np.linspace(aspect_range[0], aspect_range[1], n)
    GM_grid = np.zeros((n, n))

    for i, s in enumerate(s_arr):
        for j, a in enumerate(a_arr):
            try:
                sec = RectSection(b=a * 2.0, h=2.0)  # 고정 h=2, b/h = a
                gm = sec.analytical_GM(s)
                GM_grid[i, j] = gm
            except Exception:
                GM_grid[i, j] = np.nan

    fig, ax = plt.subplots(figsize=(10, 7))
    im = ax.contourf(a_arr, s_arr, GM_grid, levels=30, cmap='RdYlGn')
    ax.contour(a_arr, s_arr, GM_grid, levels=[0], colors='black', linewidths=2)
    cbar = fig.colorbar(im, ax=ax, label='GM (m)')

    ax.set_xlabel('Aspect Ratio (b/h)', fontsize=13)
    ax.set_ylabel('Density Ratio (s = ρ_body/ρ_fluid)', fontsize=13)
    ax.set_title('Metacentric Height GM — Rectangle Section\n(Black line: GM=0, stability boundary)',
                 fontsize=14, fontweight='bold')

    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"[저장] {save_path}")


# ═══════════════════════════════════════════
# 3. 모델 성능 시각화
# ═══════════════════════════════════════════

def plot_model_performance(reg_result, clf_result, data,
                           save_path: str = "model_performance.png"):
    """회귀 산점도 + 혼동행렬."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # (a) 회귀: 예측 vs 실제
    ax = axes[0]
    y_true = data['y_gm_test']
    y_pred = reg_result['y_pred']
    ax.scatter(y_true, y_pred, alpha=0.5, s=20, c='#2196F3', edgecolors='none')
    lims = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
    ax.plot(lims, lims, 'r--', linewidth=1.5, label='Perfect prediction')
    ax.set_xlabel('Actual GM (m)', fontsize=12)
    ax.set_ylabel('Predicted GM (m)', fontsize=12)
    ax.set_title(f'GM Regression\nRMSE={reg_result["rmse"]:.4f}m, '
                 f'R²={reg_result["r2"]:.4f}', fontsize=13, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # (b) 분류: 혼동행렬
    ax = axes[1]
    cm = clf_result['confusion_matrix']
    im = ax.imshow(cm, cmap='Blues', interpolation='nearest')
    fig.colorbar(im, ax=ax, fraction=0.046)
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(['Unstable', 'Stable'], fontsize=11)
    ax.set_yticklabels(['Unstable', 'Stable'], fontsize=11)
    ax.set_xlabel('Predicted', fontsize=12)
    ax.set_ylabel('Actual', fontsize=12)
    ax.set_title(f'Stability Classification\nAccuracy={clf_result["accuracy"]*100:.1f}%',
                 fontsize=13, fontweight='bold')

    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha='center', va='center',
                    fontsize=18, fontweight='bold',
                    color='white' if cm[i, j] > cm.max()/2 else 'black')

    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"[저장] {save_path}")


# ═══════════════════════════════════════════
# 4. 경사각 변화 애니메이션 (핵심 시각화)
# ═══════════════════════════════════════════

def create_stability_animation(section, s, kg_offset=0.0,
                               theta_max=45, n_frames=91,
                               save_path="stability_animation.gif"):
    """단일 단면 애니메이션 (하위 호환용). 통합 함수 사용 권장."""
    create_combined_animation(
        [(section, s, kg_offset)],
        theta_max=theta_max, n_frames=n_frames, save_path=save_path
    )


def create_combined_animation(section_configs, theta_max=45, n_frames=91,
                              save_path="animation_combined.gif"):
    """
    3종 단면을 3행×2열 하나의 GIF로 통합.

    Parameters
    ----------
    section_configs : list of (section, s, kg_offset)
        각 단면의 설정 리스트 (최대 3개)
    """
    from hydrostatics import compute_gz, compute_gm_numerical

    n_sections = len(section_configs)
    thetas = np.linspace(0, theta_max, n_frames)

    # ── 사전 계산 ──
    precomputed = []
    for section, s, kg_offset in section_configs:
        results = []
        for theta in thetas:
            res = compute_gz(section, s, theta, kg_offset)
            results.append(res)
        gm_init = compute_gm_numerical(section, s, kg_offset)
        gz_arr = [r['GZ'] for r in results]
        body0 = section.get_polygon(kg_offset)
        x_range = max(abs(body0.bounds[0]), abs(body0.bounds[2])) * 2.5
        y_range = max(abs(body0.bounds[1]), abs(body0.bounds[3])) * 2.5
        view_r = max(x_range, y_range)
        precomputed.append({
            'section': section, 's': s, 'kg_offset': kg_offset,
            'results': results, 'gm_init': gm_init,
            'gz_arr': gz_arr, 'view_r': view_r,
        })

    # ── Figure: 3행 × 2열 ──
    fig, axes = plt.subplots(n_sections, 2, figsize=(14, 5 * n_sections))
    if n_sections == 1:
        axes = axes.reshape(1, 2)

    fig.suptitle('Buoyancy & Stability — Heel Angle Simulation (3 Cross-Sections)',
                 fontsize=15, fontweight='bold', y=0.995)

    section_colors = ['#E65100', '#1B5E20', '#0D47A1']
    body_fills   = ['#FFE0B2', '#C8E6C9', '#BBDEFB']
    sub_fills    = ['#FFCC80', '#A5D6A7', '#90CAF9']
    gz_colors    = ['#FF5722', '#4CAF50', '#2196F3']

    def animate(frame):
        for row, pc in enumerate(precomputed):
            ax_body = axes[row, 0]
            ax_gz   = axes[row, 1]
            ax_body.clear()
            ax_gz.clear()

            res   = pc['results'][frame]
            theta = thetas[frame]
            sec   = pc['section']
            gm_i  = pc['gm_init']
            gz_a  = pc['gz_arr']
            vr    = pc['view_r']

            sc = section_colors[row % 3]
            bf = body_fills[row % 3]
            sf = sub_fills[row % 3]
            gc = gz_colors[row % 3]

            # ── 좌측: 단면 시각화 ──
            body_poly = res['body_poly']
            y_w = res['waterline']

            ax_body.fill_between([-vr, vr], -vr, y_w,
                                 color='#B3E5FC', alpha=0.4)

            if body_poly is not None and body_poly.geom_type in ('Polygon', 'MultiPolygon'):
                if body_poly.geom_type == 'Polygon':
                    bx, by = body_poly.exterior.xy
                    ax_body.fill(bx, by, color=bf, edgecolor=sc,
                                 linewidth=2, zorder=3)
                if res['sub_poly'] is not None and not res['sub_poly'].is_empty:
                    sp = res['sub_poly']
                    if sp.geom_type == 'Polygon':
                        sx, sy = sp.exterior.xy
                        ax_body.fill(sx, sy, color=sf, edgecolor=sc,
                                     linewidth=1.5, alpha=0.8, zorder=4)

            ax_body.axhline(y=y_w, color='#0288D1', linewidth=1.5, zorder=5)

            # G 점
            ax_body.plot(0, 0, 'ro', markersize=8, zorder=10)
            ax_body.annotate('G', (0, 0), textcoords="offset points",
                             xytext=(8, 4), fontsize=9, fontweight='bold', color='red')

            # B' 점
            bpx, bpy = res['B_prime']
            ax_body.plot(bpx, bpy, 'bs', markersize=8, zorder=10)
            ax_body.annotate("B'", (bpx, bpy), textcoords="offset points",
                             xytext=(8, -8), fontsize=9, fontweight='bold', color='blue')

            # GZ 화살표
            if abs(res['GZ']) > 0.001:
                ax_body.annotate('', xy=(bpx, bpy + 0.08), xytext=(0, bpy + 0.08),
                                 arrowprops=dict(arrowstyle='->', color='green', lw=2))
                ax_body.text(bpx / 2, bpy + 0.13, f'GZ={res["GZ"]:.3f}m',
                             ha='center', fontsize=8, color='green', fontweight='bold')

            status = "STABLE" if res['GZ'] >= 0 else "UNSTABLE"
            scolor = '#4CAF50' if res['GZ'] >= 0 else '#F44336'
            ax_body.text(0.02, 0.97,
                         f'θ={theta:.1f}°  GM₀={gm_i:.3f}m  {status}',
                         transform=ax_body.transAxes, fontsize=9, fontweight='bold',
                         verticalalignment='top', color=scolor,
                         bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.9))

            ax_body.set_xlim(-vr, vr)
            ax_body.set_ylim(-vr, vr)
            ax_body.set_aspect('equal')
            ax_body.set_xlabel('x (m)', fontsize=9)
            ax_body.set_ylabel('y (m)', fontsize=9)
            ax_body.set_title(f'{sec.name.capitalize()} Section',
                              fontsize=11, fontweight='bold', color=sc)
            ax_body.grid(True, alpha=0.2)

            # ── 우측: GZ 곡선 ──
            ax_gz.plot(thetas, gz_a, color=gc, linewidth=1, linestyle='--', alpha=0.3)
            ax_gz.plot(thetas[:frame+1], gz_a[:frame+1], color=gc, linewidth=2.5)
            ax_gz.plot(theta, gz_a[frame], 'ro', markersize=8, zorder=10)
            ax_gz.axhline(y=0, color='black', linewidth=0.8, linestyle='--')

            theta_line = np.linspace(0, 20, 50)
            gz_line = gm_i * np.sin(np.radians(theta_line))
            ax_gz.plot(theta_line, gz_line, 'g--', linewidth=1, alpha=0.4,
                       label=f'GM·sin(θ)')

            ax_gz.set_xlabel('θ (deg)', fontsize=9)
            ax_gz.set_ylabel('GZ (m)', fontsize=9)
            ax_gz.set_title('GZ Curve', fontsize=11, fontweight='bold', color=sc)
            ax_gz.set_xlim(0, theta_max)
            gz_max = max(abs(min(gz_a)), abs(max(gz_a)), 0.01)
            ax_gz.set_ylim(-gz_max * 1.3, gz_max * 1.3)
            ax_gz.legend(fontsize=8, loc='upper right')
            ax_gz.grid(True, alpha=0.3)

        fig.tight_layout(rect=[0, 0, 1, 0.97])

    ani = animation.FuncAnimation(fig, animate, frames=n_frames,
                                   interval=80, repeat=True)
    ani.save(save_path, writer='pillow', fps=15, dpi=100)
    plt.close(fig)
    print(f"[저장] {save_path} ({n_frames} frames)")
