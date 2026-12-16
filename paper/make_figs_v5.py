# make_figs_v5.py -- TNSW paper figures, 2026-12-15 revision (E36 redo4 data).
# House style: figures4papers (Chen Liu): blues = ours, reds = baselines, bars with
# black edges and value labels, top/right spines off, frameless legends, no grid,
# 300 dpi PDF+PNG.  Every number comes from results_redo4.json (consolidate_redo4.py).
import json, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, Ellipse, FancyBboxPatch, Rectangle
from matplotlib.ticker import FixedLocator, FixedFormatter, NullFormatter, NullLocator

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "figures")
os.makedirs(OUT, exist_ok=True)
DATA = json.load(open(os.path.join(HERE, "results_redo4.json"), encoding="utf-8"))["results"]

# ----------------------------------------------------------------------------- style
P = {"blue_main": "#0F4D92", "blue_secondary": "#3775BA", "blue_light": "#DCE6F5",
     "green_1": "#DDF3DE", "green_2": "#AADCA9", "green_3": "#8BCF8B", "green_dk": "#2F6B2E",
     "red_1": "#F6CFCB", "red_2": "#E9A6A1", "red_strong": "#B64342",
     "neutral": "#CFCECE", "grey": "#7F7F7F", "gold": "#FFD700", "teal": "#42949E",
     "violet": "#9A4D8E"}
matplotlib.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8, "axes.labelsize": 8.5, "axes.titlesize": 9,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.9, "legend.frameon": False, "pdf.fonttype": 42,
    "ps.fonttype": 42, "savefig.dpi": 300, "mathtext.default": "regular",
})
C = {"HNSW": P["grey"], "PIGR": P["red_strong"], "TNSW": P["blue_main"],
     "NSG": "#5FA85C", "IVFPQ": P["teal"]}
MK = {"HNSW": "s", "PIGR": "o", "TNSW": "D", "NSG": "^", "IVFPQ": "v"}
DS = [("sift1m", "SIFT1M"), ("gist1m", "GIST1M"), ("deep1m", "DEEP1M"),
      ("dbpedia1m", "DBPEDIA"), ("mnist", "MNIST"), ("sift10m", "SIFT10M")]
EFS = [16, 24, 32, 48, 64, 96, 128, 192]
W = 7.1   # \linewidth of a figure* in the PVLDB/acmart layout (inches)
PIGR_ITERS = 8


def save(fig, name, pad=0.02):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), bbox_inches="tight",
                    pad_inches=pad, dpi=300)
    plt.close(fig)


# ============================================================== 1. method schematic
# Verified against the code (2026-12-15):
#   harvest   driver_inc/graph/hnsw.hpp:403 (base-layer beam: adopt = the neighbour
#             enters the ef-candidate set) and :461 (upper-layer greedy descent:
#             adopt = neighbour closer to x than the current node)
#   aggregate src/tnsw_online.cpp:484-660 (records folded in flight on the folding
#             threads into per-round per-edge tables; :813-886 writes adopt>0 only)
#   prune     include/tnsw/impl/refine_hnsw_impl.hpp:3249-3303 (per layer: sort by
#             discard/adopt desc, take ceil(rho*|C_l|) >= 1, at most one per vertex) and
#             :1283-1300 (only edges currently in the graph get a counter)
#   add       gateway (reference beam efq=2000, target beam 500, recall@20 < 0.90) and
#             bridging (k=20 nearest visited, J-hop reachability); beam widths fixed
def _edge(ax, N, u, v, color="#555555", lw=0.9, ls="-", z=1):
    (x1, y1), (x2, y2) = N[u][:2], N[v][:2]
    ax.plot([x1, x2], [y1, y2], color=color, lw=lw, ls=ls, zorder=z, solid_capstyle="round")


def _eval(ax, N, u, v, adopted):
    """One evaluated neighbour during a search: expanded node u -> neighbour v."""
    (x1, y1), (x2, y2) = N[u][:2], N[v][:2]
    c = P["blue_main"] if adopted else "#8A8A8A"
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=6.5,
                                 color=c, lw=1.3 if adopted else 1.0,
                                 linestyle="-" if adopted else (0, (2.2, 1.4)),
                                 shrinkA=3.4, shrinkB=3.4, zorder=4))
    if not adopted:
        ax.plot([x1 + 0.72 * (x2 - x1)], [y1 + 0.72 * (y2 - y1)], marker="x", ms=3.6,
                mew=1.0, color=P["red_strong"], ls="none", zorder=6)


def _node(ax, N, k, fs=5.8, label=None, dx=0, dy=-7.5):
    x, y, kind = N[k]
    if kind == "x":
        ax.plot([x], [y], marker="*", ms=9.5, mfc=P["gold"], mec="k", mew=0.5, ls="none", zorder=7)
    elif kind == "l1":
        ax.plot([x], [y], marker="D", ms=5.6, mfc=P["teal"], mec="k", mew=0.5, ls="none", zorder=5)
    elif kind == "reached":
        ax.plot([x], [y], marker="o", ms=6.2, mfc="white", mec="k", mew=1.0, ls="none", zorder=5)
    else:
        ax.plot([x], [y], marker="o", ms=6.2, mfc=P["blue_light"], mec=P["blue_main"], mew=0.6, ls="none", zorder=5)
    ha = "right" if dx < 0 else ("left" if dx > 0 else "center")
    ax.text(x + dx, y + dy, label if label is not None else k, fontsize=fs, ha=ha, va="center", zorder=8)


def _box(ax, x, y, w, h, text, fs=5.4, fc="white", ec="#555555", lw=0.5):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.6,rounding_size=1.2",
                                fc=fc, ec=ec, lw=lw, zorder=3))
    ax.text(x, y, text, fontsize=fs, ha="center", va="center", zorder=4, linespacing=1.2)


def _graph(ax, N, e0, e1=None, nocounter=(), pruned=(), counter=None, xnode=True, off=None):
    for u, v in e0:
        if (u, v) in nocounter or (v, u) in nocounter:
            _edge(ax, N, u, v, color="#9A9A9A", lw=0.9, ls=(0, (1.2, 1.2)))
        elif (u, v) in pruned or (v, u) in pruned:
            _edge(ax, N, u, v, color=P["red_strong"], lw=1.3, ls=(0, (3, 1.5)))
        else:
            _edge(ax, N, u, v)
    for u, v in e1 or ():
        if (u, v) in pruned or (v, u) in pruned:
            _edge(ax, N, u, v, color=P["red_strong"], lw=1.3, ls=(0, (3, 1.5)))
        else:
            _edge(ax, N, u, v, color=P["teal"], lw=1.0)
    for u, v in (("A", "a"), ("B", "b")):
        if u in N and v in N:
            _edge(ax, N, u, v, color="#888888", lw=0.8, ls=":")
    for k, (x, y, kind) in N.items():
        if kind == "x" and not xnode:
            continue
        _node(ax, N, k, label=k, **(off or {}).get(k, {}))
    for (u, v), txt in (counter or {}).items():
        (x1, y1), (x2, y2) = N[u][:2], N[v][:2]
        ax.text((x1 + x2) / 2, (y1 + y2) / 2, txt, fontsize=5.0, ha="center", va="center", zorder=9,
                bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.95))
    for (u, v) in pruned:
        (x1, y1), (x2, y2) = N[u][:2], N[v][:2]
        ax.plot([(x1 + x2) / 2], [(y1 + y2) / 2], marker="x", ms=7, mew=1.6, color=P["red_strong"],
                ls="none", zorder=10)


def _glyph(ax, x, y, kind):
    if kind == "l0":
        ax.plot([x], [y], marker="o", ms=6.2, mfc=P["blue_light"], mec=P["blue_main"], mew=0.6, ls="none")
    elif kind == "l1":
        ax.plot([x], [y], marker="D", ms=5.6, mfc=P["teal"], mec="k", mew=0.5, ls="none")
    elif kind == "x":
        ax.plot([x], [y], marker="*", ms=9.5, mfc=P["gold"], mec="k", mew=0.5, ls="none")
    elif kind == "edge":
        ax.plot([x - 3, x + 3], [y, y], color="#555555", lw=1.0)
    elif kind == "adopt":
        ax.add_patch(FancyArrowPatch((x - 4, y), (x + 4, y), arrowstyle="-|>", mutation_scale=6.5,
                                     color=P["blue_main"], lw=1.3, shrinkA=0, shrinkB=0))
    elif kind == "discard":
        ax.add_patch(FancyArrowPatch((x - 4, y), (x + 4, y), arrowstyle="-|>", mutation_scale=6.5,
                                     color="#8A8A8A", lw=1.0, linestyle=(0, (2.2, 1.4)), shrinkA=0, shrinkB=0))
        ax.plot([x + 0.5], [y], marker="x", ms=4, mew=1.0, color=P["red_strong"], ls="none")
    elif kind == "noc":
        ax.plot([x - 3, x + 3], [y, y], color="#9A9A9A", lw=0.9, ls=(0, (1.2, 1.2)))
    elif kind == "counter":
        ax.text(x, y, "1/9", fontsize=5.4, ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="#555555", lw=0.4))
    elif kind == "pruned":
        ax.plot([x], [y], marker="x", ms=6, mew=1.6, color=P["red_strong"], ls="none")
    elif kind == "gateway":
        ax.plot([x - 3, x + 3], [y, y], color=P["green_dk"], lw=2.8)
        ax.plot([x - 3, x + 3], [y, y], color=P["green_3"], lw=1.7)
    elif kind == "bridge":
        ax.plot([x - 3, x + 3], [y, y], color=P["violet"], lw=1.8)
    elif kind == "ref":
        ax.add_patch(Rectangle((x - 3.5, y - 2.3), 7, 4.6, fc=P["blue_main"], alpha=0.16, ec="none"))
    elif kind == "tgt":
        ax.add_patch(Rectangle((x - 3.5, y - 2.3), 7, 4.6, fc="none", ec=P["blue_main"], lw=0.8, ls=(0, (2.5, 1.5))))
    elif kind == "reached":
        ax.plot([x], [y], marker="o", ms=6.2, mfc="white", mec="k", mew=1.0, ls="none")
    elif kind == "newlink":
        ax.plot([x - 3, x + 3], [y, y], color="k", lw=0.8, ls=(0, (3, 1.5)))
    elif kind == "same":
        ax.plot([x - 3, x + 3], [y, y], color="#888888", lw=0.9, ls=":")


# ================================================================== 2. build cost
# Minutes.  Accounting (user rule 2026-12-15):
#   base    = bare HNSW build (process wall; it is exactly PIGR's input index)
#   PIGR    = base + post-build wall clock at iteration 8 (4 pruning + 4 insertion
#             iterations), split by the per-iteration timers; "other" = post-build
#             time not covered by the iteration timers (index load/save, calibration)
#   TNSW    = whole process wall (/usr/bin/time -v); harvest = TNSW build timer -
#             bare HNSW build; "other" = pseudo-query monitoring pair + load/save
def phases(key):
    r = DATA[key]; b = r["build"]; t = r["tnsw"]
    p_other = b["pigr_post_s_at_8"] - b["pigr_prune_s"] - b["pigr_add_s"]
    # refinement timer minus the operator timers = per-iteration setup (statistics
    # load, working copy of the graph); wall minus timers = pseudo-query pair + index I/O
    t_setup = t["refine_s"] - b["tnsw_prune_s"] - b["tnsw_add_s"]
    t_other = b["tnsw_s"] - t["total_s"]
    return dict(base=b["hnsw_s"], p_prune=b["pigr_prune_s"], p_add=b["pigr_add_s"], p_other=p_other,
                t_harvest=b["harvest_s"], t_aggr=t["aggr_s"], t_prune=b["tnsw_prune_s"],
                t_add=b["tnsw_add_s"], t_setup=t_setup, t_other=t_other, pt=b["pigr_total_s_at_8"], tt=b["tnsw_s"])


SEG = {"p_prune": ("PIGR: self-query sweep + pruning ($\\times$4)", P["red_strong"], None),
       "p_add": ("PIGR: edge insertion ($\\times$4)", P["red_2"], None),
       "p_other": ("PIGR: calibration, index I/O", P["red_1"], None),
       "t_harvest": ("TNSW: trail harvest (in the build)", P["blue_secondary"], None),
       "t_aggr": ("TNSW: aggregation", P["teal"], None),
       "t_prune": ("TNSW: pruning ($\\times$2)", P["blue_light"], None),
       "t_add": ("TNSW: edge insertion ($\\times$2)", P["blue_main"], None),
       "t_setup": ("TNSW: setup, index I/O", "#E4E4E4", None)}


def _fmt(v):
    return f"{v:.2f}" if v < 10 else f"{v:.1f}"


def fig_build():
    fig, axes = plt.subplots(1, 6, figsize=(W, 1.75))
    for ax, (key, name) in zip(axes.flat, DS):
        d = phases(key)
        bars = [("HNSW", [("base", d["base"])]),
                ("PIGR", [("base", d["base"]), ("p_prune", d["p_prune"]), ("p_add", d["p_add"]), ("p_other", d["p_other"])]),
                ("TNSW", [("base", d["base"]), ("t_harvest", d["t_harvest"]), ("t_aggr", d["t_aggr"]),
                          ("t_prune", d["t_prune"]), ("t_add", d["t_add"]), ("t_setup", d["t_setup"] + d["t_other"])])]
        for xi, (_, parts) in enumerate(bars):
            bottom = 0.0
            for seg, val in parts:
                if seg == "base":
                    fc, hatch = P["neutral"], None
                else:
                    _, fc, hatch = SEG[seg]
                ax.bar(xi, val / 60.0, 0.62, bottom=bottom / 60.0, color=fc, edgecolor="black", linewidth=0.5,
                       hatch=hatch, zorder=3)
                bottom += val
            ax.text(xi, bottom / 60.0, _fmt(bottom / 60.0), ha="center", va="bottom", fontsize=6.6, weight="bold")
        ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["HNSW", "PIGR", "TNSW"], fontsize=7)
        top = max(d["pt"], d["tt"]) / 60.0
        ax.set_ylim(0, top * 1.27)
        sav = 100.0 * (1 - d["tt"] / d["pt"])
        ax.annotate("", xy=(2, d["tt"] / 60.0 * 1.004), xytext=(1, d["pt"] / 60.0 * 1.004),
                    arrowprops=dict(arrowstyle="-", color="black", lw=0.6, ls=(0, (2, 1.5)),
                                    shrinkA=0, shrinkB=0), zorder=2)
        ax.text(1.5, top * 1.14, f"$-${sav:.0f}%", ha="center", va="center", fontsize=8.5,
                weight="bold", color=P["blue_main"])
        ax.set_title(name, fontsize=8.5, pad=3)
        ax.tick_params(axis="x", length=0)
        ax.yaxis.set_major_locator(plt.MaxNLocator(4))
        ax.tick_params(axis="y", labelsize=6.8, pad=1.5)
        if ax is axes[0]:
            ax.set_ylabel("build time (min)", fontsize=8)
    handles = [Rectangle((0, 0), 1, 1, fc=P["neutral"], ec="black", lw=0.5, label="bare HNSW build (shared)")]
    handles += [Rectangle((0, 0), 1, 1, fc=fc, ec="black", lw=0.5, hatch=ht, label=lab)
                for k, (lab, fc, ht) in SEG.items()]
    fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.05),
               handlelength=1.3, handleheight=0.9, columnspacing=1.0, labelspacing=0.3, fontsize=6.8)
    fig.tight_layout(pad=0.3, w_pad=0.5, h_pad=0.5, rect=(0, 0, 1, 0.76))
    save(fig, "fig_build_time", pad=0.10)
    for key, name in DS:
        d = phases(key)
        print(f"build {name:8s} HNSW {d['base']/60:7.2f}  PIGR {d['pt']/60:7.2f} (prune {d['p_prune']/60:.1f} add {d['p_add']/60:.1f} other {d['p_other']/60:.1f})"
              f"  TNSW {d['tt']/60:7.2f} (harvest {d['t_harvest']/60:.2f} aggr {d['t_aggr']/60:.2f} prune {d['t_prune']/60:.2f} add {d['t_add']/60:.1f} setup {d['t_setup']/60:.2f} other {d['t_other']/60:.2f})"
              f"  ratio {d['tt']/d['pt']:.3f}")


# ================================================ 3. throughput at equal accuracy
KEY = {"HNSW": "hnsw", "PIGR": "pigr", "TNSW": "tnsw_main", "NSG": "nsg"}


def _qps_at_recall(ds, m, target, ev=None, skip=None):
    e = (ev or DATA[ds]["eval"])[KEY.get(m, m)]
    pts = sorted((v["recall"], v["qps"]) for k, v in e.items() if skip is None or int(k) not in skip)
    r = np.array([p[0] for p in pts]); q = np.array([p[1] for p in pts])
    if target < r.min() or target > r.max():
        return None
    return float(np.interp(target, r, q))


def interp_check():
    """Leave-one-out: interpolate across a doubled gap (remove every other ef) and
    compare with the measured QPS at the removed settings."""
    errs = []
    for key, _ in DS:
        for m in ("HNSW", "PIGR", "TNSW", "NSG"):
            for i in range(1, len(EFS) - 1):
                skip = {EFS[i]}
                e = DATA[key]["eval"][KEY[m]]
                q = _qps_at_recall(key, m, e[str(EFS[i])]["recall"], skip=skip)
                if q is not None:
                    errs.append(abs(q / e[str(EFS[i])]["qps"] - 1))
    errs = np.array(errs)
    print(f"interp check: n={len(errs)} median {np.median(errs)*100:.1f}% max {errs.max()*100:.1f}%")


def fig_rq():
    fig, axes = plt.subplots(1, 6, figsize=(W, 1.85))
    REF_EF = [32, 96]
    xs = np.arange(len(REF_EF))
    off = {"PIGR": -0.25, "TNSW": 0.0, "NSG": 0.25}
    ms = {"PIGR": 6.4, "TNSW": 7.4, "NSG": 6.4}
    for ax, (key, name) in zip(axes.flat, DS):
        e = DATA[key]["eval"]
        vals = {m: [] for m in off}
        for f in REF_EF:
            t = e["hnsw"][str(f)]["recall"]
            for m in off:
                q = _qps_at_recall(key, m, t)
                vals[m].append(None if q is None else q / e["hnsw"][str(f)]["qps"])
        print("rq", key, f, vals)
        allv = [v for m in vals for v in vals[m] if v is not None] + [1.0]
        lo = np.floor((min(allv) - 0.045) * 20) / 20
        hi = np.ceil((max(allv) + 0.085) * 20) / 20
        ax.set_ylim(lo, hi)
        ax.axhline(1.0, color=P["grey"], lw=1.0, zorder=2)
        for m in off:
            for i, v in enumerate(vals[m]):
                if v is None:
                    continue
                x = xs[i] + off[m]
                ax.plot([x, x], [1.0, v], color=C[m], lw=1.3, zorder=3)
                ax.plot([x], [v], marker=MK[m], ms=ms[m], color=C[m], ls="none", zorder=4,
                        mec="white" if m == "TNSW" else C[m], mew=0.6)
                above = v >= 1.0
                ax.annotate(f"{v:.2f}", (x, v), xytext=(0, 4 if above else -4), textcoords="offset points",
                            fontsize=6.0, ha="center", va="bottom" if above else "top",
                            color=C[m], weight="bold" if m == "TNSW" else "normal")
        dp = [(vals["TNSW"][i] / vals["PIGR"][i] - 1) if (vals["TNSW"][i] is not None and vals["PIGR"][i] is not None) else None
              for i in range(len(REF_EF))]
        txt = "TNSW $-$ PIGR:\n" + " / ".join(f"{v * 100:+.1f}%" if v is not None else "n/a" for v in dp)
        bx = (0.97, 0.97, "right") if vals["TNSW"][0] is None else (0.03, 0.97, "left")
        ax.text(bx[0], bx[1], txt, transform=ax.transAxes, ha=bx[2], va="top", fontsize=5.6, color=P["blue_main"],
                linespacing=1.15, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=P["blue_light"], lw=0.6))
        if vals["TNSW"][0] is None:
            ax.text(0.03, 0.97, "TNSW and PIGR\nabove this level\nat every $ef$", fontsize=5.2,
                    transform=ax.transAxes, ha="left", va="top", color=P["blue_main"], linespacing=1.15)
        ax.set_title(name, fontsize=8.5, pad=3)
        ax.set_xlim(-0.55, len(REF_EF) - 0.45)
        ax.xaxis.set_major_locator(FixedLocator(xs))
        ax.xaxis.set_major_formatter(FixedFormatter(
            [f"{e['hnsw'][str(f)]['recall']:.3f}\n$ef{{=}}${f}" for f in REF_EF]))
        ax.tick_params(axis="x", labelsize=6.2, length=0, pad=3)
        ax.tick_params(axis="y", labelsize=6.8, pad=1.5)
        ax.yaxis.set_major_locator(plt.MultipleLocator(0.1))
        ax.yaxis.set_minor_locator(plt.MultipleLocator(0.05))
        if ax is axes[0]:
            ax.set_ylabel("QPS / QPS of HNSW\nat equal recall@10", fontsize=7.6)
    hl = plt.Line2D([], [], color=P["grey"], lw=1.0, label="HNSW (parity, 1.00)")
    hs = [plt.Line2D([], [], color=C[m], marker=MK[m], ls="", ms=6.5, label=l)
          for m, l in [("TNSW", "TNSW (ours)"), ("PIGR", "PIGR"), ("NSG", "NSG")]]
    fig.legend([hl] + hs, [h.get_label() for h in [hl] + hs], loc="upper center", ncol=4,
               bbox_to_anchor=(0.5, 1.06), columnspacing=2.0, handlelength=1.6, fontsize=7.5)
    fig.tight_layout(pad=0.4, w_pad=0.5, h_pad=0.6, rect=(0, 0, 1, 0.93))
    save(fig, "fig_match_recall", pad=0.03)
    for key, name in DS:
        e = DATA[key]["eval"]
        for f in REF_EF:
            t = e["hnsw"][str(f)]["recall"]
            row = [f"{_qps_at_recall(key, m, t) / e['hnsw'][str(f)]['qps']:.3f}" if _qps_at_recall(key, m, t) else "  -  "
                   for m in ("TNSW", "PIGR", "NSG")]
            print(f"rq {name:8s} ef{f:3d} " + " ".join(row))


# ================================================= 4. relative to bare HNSW at same ef
def _curve(ds, m):
    e = DATA[ds]["eval"][m]
    return (np.array([e[str(f)]["recall"] for f in EFS]),
            np.array([e[str(f)]["qps"] for f in EFS]))


def fig_gap():
    fig, axes = plt.subplots(2, 6, figsize=(W, 2.3))
    means = []
    for j, (key, name) in enumerate(DS):
        rt, qt = _curve(key, "tnsw_main"); rp, qp = _curve(key, "pigr"); rh, qh = _curve(key, "hnsw")
        x = np.arange(len(EFS))
        a, b = axes[0, j], axes[1, j]
        a.axhline(0, color=P["neutral"], lw=0.8, zorder=1)
        a.plot(x, rp - rh, color=C["PIGR"], lw=1.2, ls=(0, (3, 1.5)), marker=MK["PIGR"], ms=3.0, label="PIGR")
        a.plot(x, rt - rh, color=C["TNSW"], lw=1.6, marker=MK["TNSW"], ms=3.4, label="TNSW (ours)")
        a.set_title(name, fontsize=8.6, pad=3)
        b.axhline(1, color=P["neutral"], lw=0.8, zorder=1)
        b.plot(x, qp / qh, color=C["PIGR"], lw=1.2, ls=(0, (3, 1.5)), marker=MK["PIGR"], ms=3.0)
        b.plot(x, qt / qh, color=C["TNSW"], lw=1.6, marker=MK["TNSW"], ms=3.4)
        means.append((qt / qh).mean())
        b.text(0.96, 0.08, f"$\\times${(qt / qh).mean():.2f}", transform=b.transAxes, ha="right", va="bottom",
               fontsize=6.4, color=P["blue_main"], weight="bold")
        a.set_ylim(min(0.0, (rp - rh).min()) - 0.004, max((rt - rh).max(), (rp - rh).max()) * 1.2)
        lo2 = min(qp.min() / qh.min(), (qt / qh).min()); b.set_ylim(np.floor((lo2 - 0.03) * 20) / 20, 1.06)
        for ax in (a, b):
            ax.xaxis.set_major_locator(FixedLocator(x))
            if ax is b:
                ax.xaxis.set_major_formatter(FixedFormatter([str(f) for f in EFS]))
                ax.set_xlabel("$ef$")
            else:
                ax.xaxis.set_major_formatter(NullFormatter()); ax.tick_params(axis="x", length=0)
            ax.tick_params(axis="x", labelsize=6.2, pad=1.5, labelrotation=90)
            ax.yaxis.set_major_locator(plt.MaxNLocator(4))
            ax.tick_params(axis="y", labelsize=5.9, pad=1.2)
    axes[0, 0].set_ylabel("$\\Delta$recall@10 vs. HNSW", fontsize=7)
    axes[1, 0].set_ylabel("QPS / QPS of HNSW", fontsize=7)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h[::-1], l[::-1], loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.075), columnspacing=2.0,
               handlelength=2.2, fontsize=7.8)
    fig.tight_layout(pad=0.3, w_pad=0.35, h_pad=0.6, rect=(0, 0, 1, 0.965))
    save(fig, "fig_recall_gap", pad=0.03)
    print("gap: mean TNSW/HNSW QPS ratio per dataset:", ", ".join(f"{m:.2f}" for m in means))
    # matched-ef TNSW/PIGR QPS ratio statistics
    rr = []
    for key, _ in DS:
        _, qt = _curve(key, "tnsw_main"); _, qp = _curve(key, "pigr")
        rr += list(qt / qp)
    rr = np.array(rr)
    print(f"gap: TNSW/PIGR QPS at matched ef: within 3% in {(np.abs(rr - 1) <= 0.03).sum()} of {len(rr)}; "
          f"min {rr.min():.3f} max {rr.max():.3f}")


# ================================================= 5. per-iteration progress
def fig_iters():
    fig, axes = plt.subplots(1, 6, figsize=(W, 1.55))
    for ax, (key, name) in zip(axes.flat, DS):
        r = DATA[key]; hn = r["build"]["hnsw_s"]
        h64 = r["eval"]["hnsw"]["64"]["recall"]
        ax.axhline(h64, color=P["grey"], lw=1.0, ls=(0, (3, 1.5)), zorder=2, label="bare HNSW")
        pg = [x for x in r["pigr_rounds"] if x["iter"] <= PIGR_ITERS]
        px = [x["cum_wall"] / 60.0 for x in pg]
        py = [r["snap"]["pigr"][str(x["iter"])]["64"]["recall"] for x in pg]
        ax.plot(px, py, color=C["PIGR"], lw=1.2, marker=MK["PIGR"], ms=3.6, zorder=4, label="PIGR")
        tn = r["tnsw"]["rounds"]
        tx = [(x["cum_wall"] - hn) / 60.0 for x in tn]
        ty = [r["snap"]["tnsw_main"][str(x["iter"])]["64"]["recall"] for x in tn]
        ax.plot(tx, ty, color=C["TNSW"], lw=1.5, marker=MK["TNSW"], ms=4.4, mec="white", mew=0.6, zorder=5,
                label="TNSW (ours), $R{=}2$")
        for x, y, it in zip(tx, ty, [x["iter"] for x in tn]):
            ax.annotate(str(it), (x, y), xytext=(4, -6), textcoords="offset points", fontsize=5.6,
                        color=C["TNSW"], ha="left", va="top")
        # mark PIGR's 8th iteration (its accounting point)
        x8 = [x["cum_wall"] / 60.0 for x in pg if x["iter"] == PIGR_ITERS][0]
        ax.axvline(x8, color=C["PIGR"], lw=0.7, ls=(0, (2, 1.5)), zorder=1, label="PIGR after 8 steps")
        # R = 4 operating point (ablation arm, 8 iterations): one marker
        s4 = r["abl_run"].get("tnsw_split4")
        if s4:
            ax.plot([(s4["total_s"] - hn) / 60.0], [r["abl"]["tnsw_split4"]["64"]["recall"]], marker="D", ms=4.8,
                    mfc="white", mec=C["TNSW"], mew=1.1, ls="none", zorder=6, label="TNSW, $R{=}4$")
        ax.set_title(name, fontsize=8.5, pad=3)
        ax.set_xlim(0, max(px[-1], tx[-1]) * 1.12)
        lo = min(min(py), min(ty), h64); hi = max(max(py), max(ty))
        if s4:
            hi = max(hi, r["abl"]["tnsw_split4"]["64"]["recall"])
        ax.set_ylim(lo - 0.22 * (hi - lo), hi + 0.12 * (hi - lo))
        ax.yaxis.set_major_locator(plt.MaxNLocator(4))
        ax.tick_params(axis="y", labelsize=6.6, pad=1.5)
        ax.tick_params(axis="x", labelsize=6.6, pad=2)
        if ax is axes[0]:
            ax.set_ylabel("recall@10 at $ef{=}64$", fontsize=7.8)
        ax.set_xlabel("minutes", fontsize=7.2)
    h, l = axes[0].get_legend_handles_labels()
    o = [2, 1, 4, 3, 0]
    fig.legend([h[i] for i in o], [l[i] for i in o], loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.09),
               columnspacing=1.6, handlelength=2.0, fontsize=7.5, borderaxespad=0)
    fig.tight_layout(pad=0.4, w_pad=0.5, h_pad=0.6, rect=(0, 0, 1, 0.93))
    save(fig, "fig_iters", pad=0.03)
    for key, name in DS:
        r = DATA[key]; hn = r["build"]["hnsw_s"]
        tn = r["tnsw"]["rounds"]; pg = [x for x in r["pigr_rounds"] if x["iter"] <= PIGR_ITERS]
        print(f"iters {name:8s} TNSW " + " ".join(f"i{x['iter']}:{(x['cum_wall']-hn)/60:.1f}m/{r['snap']['tnsw_main'][str(x['iter'])]['64']['recall']:.4f}" for x in tn)
              + " | PIGR " + " ".join(f"i{x['iter']}:{x['cum_wall']/60:.1f}m/{r['snap']['pigr'][str(x['iter'])]['64']['recall']:.4f}" for x in pg))


# ================================================= 6. peak memory
def fig_memory():
    fig, axes = plt.subplots(1, 6, figsize=(W, 1.5))
    for ax, (key, name) in zip(axes.flat, DS):
        mem = DATA[key]["mem"]
        vals = [mem["hnsw"]["peak_gb"], mem["pigr"]["peak_gb"], mem["tnsw_main"]["peak_gb"]]
        for xi, (m, v) in enumerate(zip(("HNSW", "PIGR", "TNSW"), vals)):
            ax.bar(xi, v, 0.66, color=C[m], edgecolor="black", linewidth=0.5, zorder=3)
            ax.text(xi, v, f"{v:.2f}" if v < 10 else f"{v:.1f}", ha="center", va="bottom", fontsize=6.8,
                    weight="bold" if m == "TNSW" else "normal")
        ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["HNSW", "PIGR", "TNSW"], fontsize=6.6)
        ax.tick_params(axis="x", length=0)
        ax.set_ylim(0, max(vals) * 1.3)
        ax.set_title(f"{name}  ({vals[2] / vals[1]:.2f}$\\times$)", fontsize=8.2, pad=3, color=P["blue_main"])
        ax.yaxis.set_major_locator(plt.MaxNLocator(3))
        ax.tick_params(axis="y", labelsize=6.6, pad=1.5)
    axes[0].set_ylabel("peak RSS (GB)", fontsize=7.8)
    fig.tight_layout(pad=0.4, w_pad=0.8)
    save(fig, "fig_memory", pad=0.03)
    print("memory:", " ".join(f"{n}:{DATA[k]['mem']['tnsw_main']['peak_gb']/DATA[k]['mem']['pigr']['peak_gb']:.2f}" for k, n in DS))


from fig_method_v5 import fig_method as _fig_method_v5
fig_method = lambda: _fig_method_v5(W, P, save, _edge, _eval, _node, _box, _graph, _glyph)

if __name__ == "__main__":
    which = sys.argv[1:] or ["method", "build", "rq", "gap", "iters", "memory"]
    for name, fn in [("method", fig_method), ("build", fig_build), ("rq", fig_rq), ("gap", fig_gap),
                     ("iters", fig_iters), ("memory", fig_memory)]:
        if name in which:
            fn(); print(name, "done")
    if "rq" in which:
        interp_check()
