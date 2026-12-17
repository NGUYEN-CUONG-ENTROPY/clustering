import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    mo.md(
        r"""
        # 02 — Nghiên cứu Khảo sát Thành phần (Ablation Study) & Các Cải tiến Đề xuất

        **Phụ trách notebook:** Phạm Trần Anh Quân (MSSV: `24127226`).  
        Notebook này thiết kế **4 thực nghiệm ablation độc lập không có trong bài báo gốc** nhằm kiểm chứng cơ chế hoạt động của từng thành phần kỹ thuật trong `SpectACl` và đánh giá định lượng 3 cải tiến đề xuất:
        1. **Ablation 1 — Chiếu dấu (Signed vs. $|V|$ vs. Split-SpectACl $[V^+\Lambda_+^{1/2}, V^-\Lambda_+^{1/2}]$) & `LA` vs. `LM`:** Kiểm chứng định lý tăng cường Nhận xét 1 ($\delta(v^\pm, W) \ge \lambda$) và phân tích sự đánh đổi giữa *noiseless Two Moons* và *Two Circles*.
        2. **Ablation 2 — Tách bạch Loại Đồ thị ($\epsilon$, $k$-NN, SNN, Self-Tuning) $\times$ Chuẩn hóa Bậc Phân số ($\alpha \in [0, 0.5]$):** Giải mã nguồn gốc thực sự của sự phân kỳ trong Bảng 2 giữa Pulsar/Sloan và MNIST/SNAP.
        3. **Ablation 3 — Trọng số Khuếch tán Lũy thừa ($|\lambda_k|^p \leftrightarrow W^t$) & Chọn chiều Phổ Tự động ($d_{\text{eff}}$):** Kiểm chứng khả năng triệt nhiễu phổ đuôi `[0.4, 0.54]` trên `SpectACl(N)` và cảnh báo khi áp dụng $p > 0.5$ cho đồ thị đa mật độ chưa chuẩn hóa.
        4. **Ablation 4 — Tổng hợp Đối chiếu Các Biến thể Cải tiến** trên toàn bộ tập tổng hợp và thực tế.
        """
    )
    return (mo,)


@app.cell
def _():
    import sys
    import time
    from pathlib import Path

    PROJECT_ROOT = Path(__file__).resolve().parent.parent
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))

    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    from src.data import (
        generate_synthetic_dataset,
        load_mnist,
        load_pulsar,
        load_sloan,
        load_snap_email_eu,
    )
    from src.metrics import evaluate_clustering
    from src.model import SpectACl, rayleigh_quotient
    from src.model_extensions import AdaptiveSpectACl
    from src.utils import (
        IEEE_COLORS,
        WandBTracker,
        save_figure,
        save_results_json,
        set_global_seed,
        setup_ieee_plot_style,
    )

    SEED = 42
    set_global_seed(SEED)
    setup_ieee_plot_style()

    FIG_DIR = PROJECT_ROOT / "report" / "figures"
    RES_DIR = PROJECT_ROOT / "results"
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)

    tracker = WandBTracker(project="spectacl-clustering-repro")
    return (
        AdaptiveSpectACl,
        FIG_DIR,
        IEEE_COLORS,
        RES_DIR,
        SEED,
        SpectACl,
        evaluate_clustering,
        generate_synthetic_dataset,
        load_mnist,
        load_pulsar,
        load_sloan,
        load_snap_email_eu,
        np,
        pd,
        plt,
        rayleigh_quotient,
        save_figure,
        save_results_json,
        time,
        tracker,
    )


@app.cell
def _(mo):
    mo.md(
        r"""
        ## Ablation 1 — So sánh Phép chiếu Vector riêng: `Signed` vs. `Abs (SpectACl)` vs. `Split-SpectACl`

        Với $W \ge 0$ đối xứng và $Wv = \lambda v$ ($\lambda > 0$), phân tách $v = v^+ - v^-$ thỏa:
        $$\delta(v^+, W) = \lambda + \frac{(v^+)^\top W v^-}{\|v^+\|_2^2} \ge \lambda, \qquad \delta(v^-, W) \ge \lambda,$$
        đồng thời nhân cảm sinh $(SS^\top)_{jl} = \sum_k \lambda_k \max(V_{jk} V_{lk}, 0)$ là **cận trên không âm chặt hơn** so với $(UU^\top)_{jl} = \sum_k |\lambda_k||V_{jk}V_{lk}|$.
        """
    )
    return


@app.cell
def _(
    AdaptiveSpectACl,
    FIG_DIR,
    SEED,
    evaluate_clustering,
    generate_synthetic_dataset,
    load_mnist,
    load_pulsar,
    load_sloan,
    load_snap_email_eu,
    mo,
    np,
    pd,
    plt,
    rayleigh_quotient,
    save_figure,
    tracker,
):
    _ab1_rows = []
    _syn_cases = [
        ("Moons (n=0.0)", "moons", 0.0),
        ("Moons (n=0.1)", "moons", 0.10),
        ("Circles (n=0.1)", "circles", 0.10),
        ("Blobs (n=0.1)", "blobs", 0.10),
    ]
    _proj_modes = [
        ("Signed (V)", "signed", "epsilon", 0.0, 0.5),
        ("SpectACl (|V|)", "abs", "epsilon", 0.0, 0.5),
        ("Split-SpectACl", "split", "epsilon", 0.0, 0.5),
        ("Split-SpectACl(N)", "split", "knn", 0.5, 0.5),
        ("SNN+Split (a=0.25)", "split", "snn", 0.25, 1.0),
    ]

    for _label, _shape, _noise in _syn_cases:
        _ds = generate_synthetic_dataset(_shape, n_samples=1500, noise=_noise, random_state=SEED)
        for _mname, _proj, _aff, _alpha, _p in _proj_modes:
            _k = 20 if _aff == "snn" else 10
            _mod = AdaptiveSpectACl(
                n_clusters=_ds.n_clusters,
                d=50,
                affinity=_aff,
                alpha=_alpha,
                projection=_proj,
                power_p=_p,
                n_neighbors=_k,
                random_state=SEED,
            )
            _yp = _mod.fit_predict(_ds.X)
            _ev = evaluate_clustering(_ds.y, _yp)
            _ab1_rows.append(
                {
                    "Dataset": _label,
                    "Variant": _mname,
                    "ACC": _ev["ACC"],
                    "F1": _ev["F1"],
                    "NMI": _ev["NMI"],
                    "ARI": _ev["ARI"],
                }
            )
            tracker.log_run(
                run_name=f"ab1_{_label}_{_mname}",
                config={"ablation": "projection", "dataset": _label, "variant": _mname, "seed": SEED},
                metrics={"F1": _ev["F1"], "ACC": _ev["ACC"], "NMI": _ev["NMI"], "ARI": _ev["ARI"]},
                group="02_ablation_study",
                tags=["ablation1", "projection"],
            )

    # Also evaluate projection ablation on real-world datasets (matched affinity)
    _real_ds_list = [
        load_pulsar(),
        load_sloan(),
        load_mnist(n_samples=10000, random_state=SEED),
        load_snap_email_eu(),
    ]
    for _ds in _real_ds_list:
        _is_graph = _ds.X is None
        _inp = _ds.W if _is_graph else _ds.X
        _aff_unnorm = "precomputed" if _is_graph else "epsilon"
        _aff_norm = "precomputed" if _is_graph else "knn"
        _configs = [
            ("Signed (unnorm)", "signed", _aff_unnorm, 0.0),
            ("SpectACl (|V|)", "abs", _aff_unnorm, 0.0),
            ("Split-SpectACl", "split", _aff_unnorm, 0.0),
            ("SpectACl(N) (|V|)", "abs", _aff_norm, 0.5),
            ("Split-SpectACl(N)", "split", _aff_norm, 0.5),
        ]
        for _mname, _proj, _aff, _alpha in _configs:
            _mod = AdaptiveSpectACl(
                n_clusters=_ds.n_clusters,
                d=50,
                affinity=_aff,
                alpha=_alpha,
                projection=_proj,
                n_neighbors=10,
                random_state=SEED,
            )
            _yp = _mod.fit_predict(_inp)
            _ev = evaluate_clustering(_ds.y, _yp)
            _ab1_rows.append(
                {
                    "Dataset": _ds.name,
                    "Variant": _mname,
                    "ACC": _ev["ACC"],
                    "F1": _ev["F1"],
                    "NMI": _ev["NMI"],
                    "ARI": _ev["ARI"],
                }
            )

    ab1_df = pd.DataFrame(_ab1_rows)

    # Verify Split density theorem numerically on Two Circles
    _ds_tc = generate_synthetic_dataset("circles", n_samples=1000, noise=0.10, random_state=SEED)
    _mod_tc = AdaptiveSpectACl(n_clusters=2, d=20, affinity="epsilon", alpha=0.0, projection="split", random_state=SEED).fit(_ds_tc.X)
    assert _mod_tc.eigenvalues_ is not None and _mod_tc.eigenvectors_ is not None and _mod_tc.adjacency_ is not None
    _split_check = []
    for _k in range(min(8, len(_mod_tc.eigenvalues_))):
        _lam = float(_mod_tc.eigenvalues_[_k])
        _v = _mod_tc.eigenvectors_[:, _k]
        _vp = np.maximum(_v, 0.0)
        _vn = np.maximum(-_v, 0.0)
        _split_check.append(
            {
                "k": _k + 1,
                "lambda": round(_lam, 3),
                "delta(v+)": round(rayleigh_quotient(_vp, _mod_tc.adjacency_), 3) if np.linalg.norm(_vp) > 1e-8 else None,
                "delta(v-)": round(rayleigh_quotient(_vn, _mod_tc.adjacency_), 3) if np.linalg.norm(_vn) > 1e-8 else None,
                "delta(|v|)": round(rayleigh_quotient(np.abs(_v), _mod_tc.adjacency_), 3),
            }
        )
    split_theorem_df = pd.DataFrame(_split_check)

    # Plot Figure 7: Ablation 1 synthetic comparison
    _syn_sub = ab1_df[ab1_df["Dataset"].isin([c[0] for c in _syn_cases])]
    _pivot1 = _syn_sub.pivot(index="Dataset", columns="Variant", values="F1").reindex([c[0] for c in _syn_cases])
    _col_order = [m[0] for m in _proj_modes]
    _pivot1 = _pivot1[_col_order]

    _fig7, _ax7 = plt.subplots(figsize=(7.16, 2.7))
    _x = np.arange(len(_pivot1))
    _w = 0.15
    _colors7 = ["#7F7F7F", "#D55E00", "#009E73", "#0072B2", "#CC79A7"]
    for _i, _col in enumerate(_col_order):
        _ax7.bar(_x + (_i - 2) * _w, _pivot1[_col].values, width=_w, label=_col, color=_colors7[_i])
    _ax7.set_xticks(_x)
    _ax7.set_xticklabels(_pivot1.index, fontsize=8.5)
    _ax7.set_ylabel("F-measure (Macro)")
    _ax7.set_ylim(0, 1.12)
    _ax7.set_title("Ablation 1: Ảnh hưởng của phép chiếu dấu trên dữ liệu tổng hợp ($d = 50$)")
    _ax7.legend(loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.28), frameon=True, fontsize=7.5)
    _fig7.tight_layout()
    save_figure(_fig7, FIG_DIR / "fig7_ablation_projection")
    plt.close(_fig7)

    mo.vstack(
        [
            mo.md(r"### Kiểm chứng định lý mật độ cho Split-SpectACl ($\delta(v^\pm, W) \ge \lambda$)"),
            split_theorem_df,
            mo.md("### Kết quả Ablation 1 (Tổng hợp & Thực tế)"),
            ab1_df.round(4),
        ]
    )
    return ab1_df, split_theorem_df


@app.cell
def _(mo):
    mo.md(
        r"""
        ## Ablation 2 — Tách bạch Loại Đồ thị ($\epsilon$, $k$-NN, SNN, Self-Tuning) $\times$ Chuẩn hóa Phân số $W_\alpha = D^{-\alpha} W D^{-\alpha}$

        Trong bài báo gốc, `SpectACl` dùng đồ thị $\epsilon$ chưa chuẩn hóa ($\alpha=0$), còn `SpectACl(N)` dùng đồ thị $k$-NN chuẩn hóa đối xứng ($\alpha=0.5$), khiến hai yếu tố **loại đồ thị** và **chuẩn hóa bậc** bị trộn lẫn. Thực nghiệm này tách riêng hai yếu tố trên cả 4 tập thực tế và khảo sát thêm bộ chọn tự động $\alpha = \text{auto}$.
        """
    )
    return


@app.cell
def _(
    AdaptiveSpectACl,
    FIG_DIR,
    SEED,
    evaluate_clustering,
    load_mnist,
    load_pulsar,
    load_sloan,
    load_snap_email_eu,
    mo,
    np,
    pd,
    plt,
    save_figure,
    tracker,
):
    _alphas = [0.0, 0.15, 0.25, 0.35, 0.5]
    _ds_map = {
        "Pulsar": load_pulsar(),
        "Sloan": load_sloan(),
        "MNIST (10k)": load_mnist(n_samples=10000, random_state=SEED),
        "SNAP": load_snap_email_eu(),
    }

    _ab2_rows = []
    for _dname, _ds in _ds_map.items():
        _is_graph = _ds.X is None
        _inp = _ds.W if _is_graph else _ds.X
        _affinities = ["precomputed"] if _is_graph else ["epsilon", "knn", "snn", "self_tuning"]

        for _aff in _affinities:
            _k_use = 20 if _aff == "snn" else 10
            # Build raw adjacency matrix ONCE per (dataset, graph) and reuse across alphas
            _builder = AdaptiveSpectACl(
                n_clusters=_ds.n_clusters, d=50, affinity=_aff, n_neighbors=_k_use, random_state=SEED
            )
            _W_raw = _builder._build_raw_adjacency(_inp)
            for _a in _alphas:
                _mod = AdaptiveSpectACl(
                    n_clusters=_ds.n_clusters,
                    d=50,
                    affinity="precomputed",
                    alpha=_a,
                    projection="abs",
                    random_state=SEED,
                )
                _yp = _mod.fit_predict(_W_raw)
                _ev = evaluate_clustering(_ds.y, _yp)
                _ab2_rows.append(
                    {
                        "Dataset": _dname,
                        "Graph": _aff,
                        "alpha": float(_a),
                        "alpha_label": f"{_a:.2f}",
                        "ACC": _ev["ACC"],
                        "F1": _ev["F1"],
                        "NMI": _ev["NMI"],
                        "ARI": _ev["ARI"],
                    }
                )
                tracker.log_run(
                    run_name=f"ab2_{_dname}_{_aff}_a{_a:.2f}",
                    config={"ablation": "graph_alpha", "dataset": _dname, "graph": _aff, "alpha": _a, "seed": SEED},
                    metrics={"NMI": _ev["NMI"], "ACC": _ev["ACC"], "ARI": _ev["ARI"], "F1": _ev["F1"]},
                    group="02_ablation_study",
                    tags=["ablation2", _dname, _aff],
                )
            # Also evaluate unsupervised alpha="auto" reusing _W_raw
            _mod_auto = AdaptiveSpectACl(
                n_clusters=_ds.n_clusters,
                d=50,
                affinity="precomputed",
                alpha="auto",
                projection="abs",
                auto_alpha_grid=(0.0, 0.25, 0.5),
                random_state=SEED,
            )
            _yp_auto = _mod_auto.fit_predict(_W_raw)
            _ev_auto = evaluate_clustering(_ds.y, _yp_auto)
            _ab2_rows.append(
                {
                    "Dataset": _dname,
                    "Graph": _aff,
                    "alpha": float(_mod_auto.alpha_used_),
                    "alpha_label": f"auto({_mod_auto.alpha_used_:.2f})",
                    "ACC": _ev_auto["ACC"],
                    "F1": _ev_auto["F1"],
                    "NMI": _ev_auto["NMI"],
                    "ARI": _ev_auto["ARI"],
                }
            )

    ab2_df = pd.DataFrame(_ab2_rows)

    # Plot Figure 8: NMI vs alpha per dataset for each graph construction
    _fig8, _axes8 = plt.subplots(1, 4, figsize=(7.16, 2.35), sharey=False)
    _g_colors = {
        "epsilon": "#D55E00",
        "knn": "#0072B2",
        "snn": "#009E73",
        "self_tuning": "#CC79A7",
        "precomputed": "#0072B2",
    }
    _g_markers = {"epsilon": "o", "knn": "s", "snn": "^", "self_tuning": "D", "precomputed": "o"}
    for _ax, _dname in zip(_axes8, ["Pulsar", "Sloan", "MNIST (10k)", "SNAP"]):
        _sub = ab2_df[(ab2_df["Dataset"] == _dname) & (~ab2_df["alpha_label"].str.startswith("auto"))]
        for _g in _sub["Graph"].unique():
            _sg = _sub[_sub["Graph"] == _g].sort_values("alpha")
            _ax.plot(
                _sg["alpha"],
                _sg["NMI"],
                label=_g,
                color=_g_colors[_g],
                marker=_g_markers[_g],
                linewidth=1.5,
            )
        _ax.set_title(_dname, fontsize=8.5)
        _ax.set_xlabel(r"Hệ số chuẩn hóa $\alpha$")
        _ax.set_xticks(_alphas)
        _ax.set_xticklabels(["0", ".15", ".25", ".35", ".5"], fontsize=7.5)
    _axes8[0].set_ylabel("NMI")
    _h8, _l8 = _axes8[0].get_legend_handles_labels()
    _fig8.legend(_h8, _l8, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.06), frameon=True)
    _fig8.tight_layout(rect=(0, 0.06, 1, 1))
    save_figure(_fig8, FIG_DIR / "fig8_ablation_graph_alpha")
    plt.close(_fig8)

    mo.vstack([mo.md("### Kết quả Ablation 2 (Đồ thị × Hệ số chuẩn hóa phân số $\\alpha$)"), ab2_df.round(4)])
    return (ab2_df,)


@app.cell
def _(mo):
    mo.md(
        r"""
        ## Ablation 3 — Trọng số Khuếch tán Lũy thừa ($|\lambda_k|^p$) & Chọn chiều Phổ Tự động ($d_{\text{eff}}$)

        Khi thay trọng số $|\lambda_k|^{1/2}$ bằng $|\lambda_k|^p$ ($p = t/2$), phép nhúng tương ứng với ma trận kề khuếch tán $t$-bước $W^t = V \Lambda^t V^\top$. Ta khảo sát tác động của $p \in \{0.0, 0.5, 1.0, 1.5, 2.0\}$ và chiến lược chọn $d$ tự động (`fixed`, `energy`, `eigengap`) trên *Two Circles* (chuẩn hóa vs. chưa chuẩn hóa) ở $d \in [10, 150]$, cũng như trên `MNIST (10k)` và `SNAP`.
        """
    )
    return


@app.cell
def _(
    AdaptiveSpectACl,
    FIG_DIR,
    SEED,
    evaluate_clustering,
    generate_synthetic_dataset,
    load_mnist,
    load_snap_email_eu,
    mo,
    np,
    pd,
    plt,
    save_figure,
    tracker,
):
    _ds_tc = generate_synthetic_dataset("circles", n_samples=1500, noise=0.10, random_state=SEED)
    _d_vals = [10, 25, 50, 75, 100, 125, 150]
    _p_vals = [0.0, 0.5, 1.0, 1.5, 2.0]

    from sklearn.cluster import KMeans as _KM3

    _ab3_curve_rows = []
    for _mode_label, _aff, _alpha in [("SpectACl(N) (k-NN, a=0.5)", "knn", 0.5), ("SpectACl (eps, a=0.0)", "epsilon", 0.0)]:
        _base_mod = AdaptiveSpectACl(
            n_clusters=2, d=max(_d_vals), affinity=_aff, alpha=_alpha, projection="abs", power_p=0.5, random_state=SEED
        ).fit(_ds_tc.X)
        assert _base_mod.eigenvalues_ is not None and _base_mod.eigenvectors_ is not None
        for _p in _p_vals:
            for _dval in _d_vals:
                _w_p = np.power(np.abs(_base_mod.eigenvalues_[:_dval]), _p)
                _U_p = np.abs(_base_mod.eigenvectors_[:, :_dval]) * _w_p[np.newaxis, :]
                _yp = _KM3(n_clusters=2, n_init=10, random_state=SEED).fit_predict(_U_p)
                _ev = evaluate_clustering(_ds_tc.y, _yp)
                _ab3_curve_rows.append(
                    {
                        "Regime": _mode_label,
                        "p": _p,
                        "d": _dval,
                        "F1": _ev["F1"],
                        "NMI": _ev["NMI"],
                        "ARI": _ev["ARI"],
                    }
                )

    ab3_curves_df = pd.DataFrame(_ab3_curve_rows)

    # Adaptive d_selection + power_p on Two Circles (d_max=120), SNAP, and MNIST 10k
    _ds_snap = load_snap_email_eu()
    _ds_mnist = load_mnist(n_samples=10000, random_state=SEED)
    _ab3_sel_rows = []
    _eval_targets = [
        ("Two Circles (N)", _ds_tc.X, _ds_tc.y, 2, "knn", 0.5, 120),
        ("MNIST (10k, N)", _ds_mnist.X, _ds_mnist.y, 10, "knn", 0.5, 80),
        ("SNAP (N)", _ds_snap.W, _ds_snap.y, _ds_snap.n_clusters, "precomputed", 0.5, 80),
        ("SNAP (unnorm)", _ds_snap.W, _ds_snap.y, _ds_snap.n_clusters, "precomputed", 0.0, 80),
    ]
    _strategies = [
        ("Fixed (d=d_max, p=0.5)", "fixed", 0.5, 0.90),
        ("Energy 90% (p=0.5)", "energy", 0.5, 0.90),
        ("Energy 80% (p=0.5)", "energy", 0.5, 0.80),
        ("Eigengap (p=0.5)", "eigengap", 0.5, 0.90),
        ("Power-Sharpened (p=1.5)", "fixed", 1.5, 0.90),
        ("Power-Sharpened (p=2.0)", "fixed", 2.0, 0.90),
    ]
    for _tname, _inp, _yt, _r, _aff, _alpha, _dmax in _eval_targets:
        for _sname, _strat, _p, _eth in _strategies:
            _mod = AdaptiveSpectACl(
                n_clusters=_r,
                d=_dmax,
                affinity=_aff,
                alpha=_alpha,
                projection="abs",
                power_p=_p,
                d_selection=_strat,
                energy_threshold=_eth,
                random_state=SEED,
            )
            _yp = _mod.fit_predict(_inp)
            _ev = evaluate_clustering(_yt, _yp)
            _ab3_sel_rows.append(
                {
                    "Target": _tname,
                    "Strategy": _sname,
                    "d_eff": _mod.d_eff_,
                    "ACC": _ev["ACC"],
                    "F1": _ev["F1"],
                    "NMI": _ev["NMI"],
                    "ARI": _ev["ARI"],
                }
            )
            tracker.log_run(
                run_name=f"ab3_{_tname}_{_sname}",
                config={"ablation": "power_dim", "target": _tname, "strategy": _sname, "d_eff": _mod.d_eff_, "seed": SEED},
                metrics={"F1": _ev["F1"], "NMI": _ev["NMI"], "ACC": _ev["ACC"], "ARI": _ev["ARI"]},
                group="02_ablation_study",
                tags=["ablation3", _tname],
            )
    ab3_sel_df = pd.DataFrame(_ab3_sel_rows)

    # Plot Figure 9: F-measure vs d across power_p for Normalized vs Unnormalized Two Circles
    _fig9, _axes9 = plt.subplots(1, 2, figsize=(7.16, 2.55), sharey=True)
    _p_colors = {0.0: "#7F7F7F", 0.5: "#D55E00", 1.0: "#0072B2", 1.5: "#009E73", 2.0: "#CC79A7"}
    _p_markers = {0.0: "x", 0.5: "o", 1.0: "s", 1.5: "^", 2.0: "D"}
    for _ax, _reg in zip(_axes9, ["SpectACl(N) (k-NN, a=0.5)", "SpectACl (eps, a=0.0)"]):
        _sub = ab3_curves_df[ab3_curves_df["Regime"] == _reg]
        for _p in _p_vals:
            _sp = _sub[_sub["p"] == _p].sort_values("d")
            _ax.plot(
                _sp["d"],
                _sp["F1"],
                label=rf"$p = {_p:.1f}$",
                color=_p_colors[_p],
                marker=_p_markers[_p],
                linewidth=1.5,
            )
        _ax.set_title(_reg, fontsize=8.5)
        _ax.set_xlabel(r"Số chiều phổ $d$")
        _ax.set_ylim(0.35, 1.05)
    _axes9[0].set_ylabel("F-measure trên Two Circles")
    _h9, _l9 = _axes9[0].get_legend_handles_labels()
    _fig9.legend(_h9, _l9, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.05), frameon=True)
    _fig9.tight_layout(rect=(0, 0.06, 1, 1))
    save_figure(_fig9, FIG_DIR / "fig9_ablation_power_dim")
    plt.close(_fig9)

    mo.vstack([mo.md("### Kết quả Ablation 3 (Chọn chiều $d$ tự động & Trọng số lũy thừa $p$)"), ab3_sel_df.round(4)])
    return ab3_curves_df, ab3_sel_df


@app.cell
def _(mo):
    mo.md(
        r"""
        ## Ablation 4 — Đối chiếu Tổng hợp Các Biến thể Cải tiến

        So sánh trực tiếp `SpectACl`, `SpectACl(N)`, `Split-SpectACl`, `Fractional-SpectACl` ($\alpha = 0.25$), và biến thể kết hợp `SNN-Split-SpectACl` ($\alpha = 0.25, p = 1.0$) trên toàn bộ bộ dữ liệu thực tế và tổng hợp.
        """
    )
    return


@app.cell
def _(
    AdaptiveSpectACl,
    RES_DIR,
    SEED,
    ab1_df,
    ab2_df,
    ab3_curves_df,
    ab3_sel_df,
    evaluate_clustering,
    generate_synthetic_dataset,
    load_mnist,
    load_pulsar,
    load_sloan,
    load_snap_email_eu,
    mo,
    pd,
    save_results_json,
    split_theorem_df,
    time,
    tracker,
):
    _bench_items = [
        ("Moons (n=0.0)", generate_synthetic_dataset("moons", 1500, 0.0, SEED)),
        ("Circles (n=0.1)", generate_synthetic_dataset("circles", 1500, 0.10, SEED)),
        ("Pulsar", load_pulsar()),
        ("Sloan", load_sloan()),
        ("MNIST (10k)", load_mnist(n_samples=10000, random_state=SEED)),
        ("SNAP", load_snap_email_eu()),
    ]

    _ab4_rows = []
    for _bname, _ds in _bench_items:
        _is_g = _ds.X is None
        _inp = _ds.W if _is_g else _ds.X
        _variants = [
            ("SpectACl (orig)", "precomputed" if _is_g else "epsilon", 0.0, "abs", 0.5, 10),
            ("SpectACl(N) (orig)", "precomputed" if _is_g else "knn", 0.5, "abs", 0.5, 10),
            ("Split-SpectACl", "precomputed" if _is_g else "epsilon", 0.0, "split", 0.5, 10),
            ("Frac-SpectACl (a=0.25)", "precomputed" if _is_g else "epsilon", 0.25, "abs", 0.5, 10),
            ("Power-SpectACl(N, p=1.5)", "precomputed" if _is_g else "knn", 0.5, "abs", 1.5, 10),
            ("SNN-Split (a=0.25, p=1.0)", "precomputed" if _is_g else "snn", 0.25, "split", 1.0, 20),
        ]
        for _vname, _aff, _alpha, _proj, _p, _k in _variants:
            _t0 = time.perf_counter()
            _mod = AdaptiveSpectACl(
                n_clusters=_ds.n_clusters,
                d=50,
                affinity=_aff,
                alpha=_alpha,
                projection=_proj,
                power_p=_p,
                n_neighbors=_k,
                random_state=SEED,
            )
            _yp = _mod.fit_predict(_inp)
            _dt = time.perf_counter() - _t0
            _ev = evaluate_clustering(_ds.y, _yp)
            _ab4_rows.append(
                {
                    "Dataset": _bname,
                    "Variant": _vname,
                    "ACC": _ev["ACC"],
                    "F1": _ev["F1"],
                    "NMI": _ev["NMI"],
                    "ARI": _ev["ARI"],
                    "Runtime_s": _dt,
                }
            )
            tracker.log_run(
                run_name=f"ab4_{_bname}_{_vname}",
                config={"ablation": "summary", "dataset": _bname, "variant": _vname, "seed": SEED},
                metrics={"ACC": _ev["ACC"], "F1": _ev["F1"], "NMI": _ev["NMI"], "ARI": _ev["ARI"], "Runtime_s": _dt},
                group="02_ablation_study",
                tags=["ablation4", _bname],
            )

    ab4_df = pd.DataFrame(_ab4_rows)

    save_results_json(
        {
            "split_theorem_verification": split_theorem_df.to_dict(orient="records"),
            "ablation1_projection": ab1_df.to_dict(orient="records"),
            "ablation2_graph_alpha": ab2_df.to_dict(orient="records"),
            "ablation3_power_curves": ab3_curves_df.to_dict(orient="records"),
            "ablation3_dim_selection": ab3_sel_df.to_dict(orient="records"),
            "ablation4_combined_summary": ab4_df.to_dict(orient="records"),
        },
        RES_DIR / "02_ablation_study.json",
    )

    mo.vstack([mo.md("### Bảng tổng hợp Ablation 4: Đối chiếu các biến thể đề xuất"), ab4_df.round(4)])
    return (ab4_df,)


if __name__ == "__main__":
    app.run()
