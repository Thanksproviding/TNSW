# fig_method_v5.py -- schematic of the TNSW pipeline (Fig. 1), 2026-12-15 revision.
# Imported by make_figs_v5.py, which supplies the palette, helpers and save().
#
# Every element follows the code (checked 2026-12-11):
#   harvest   driver_inc/graph/hnsw.hpp:403  base-layer beam: adopt = the neighbour
#             enters the ef-candidate set
#             driver_inc/graph/hnsw.hpp:461  upper layers: adopt = neighbour closer to
#             x than the current node
#   aggregate src/tnsw_online.cpp:484-660        records folded in flight on 16 folding
#             threads into per-round per-edge tables; :813-886 writes adopt>0 only
#   prune     include/tnsw/impl/refine_hnsw_impl.hpp:3249-3303  per layer: sort by
#             discard/adopt, take ceil(rho*|C_l|) (>= 1), at most one edge per vertex;
#             :1283-1300  only edges currently in the graph get a counter
#   add       gateway (reference beam efq=2000 over every vertex; target beam width
#             re-calibrated each adding step as the smallest width whose recall@20 on the
#             1000 pseudo-queries against the reference top-20 reaches 0.90 -- 22/48 on
#             SIFT1M, 252/94 GIST1M, 42/20 DEEP1M, 20/20 DBPEDIA+MNIST, 34/20 SIFT10M;
#             a vertex with recall@20 < 0.9 gets up to two missed reference neighbours
#             linked from the returned vertex nearest to each) and bridging
#             (every vertex at layers 0-1, beam 1000, k=20, J = 2*sqrt(k) = 8 hops,
#             at most one bridge per vertex and step, both directions)
#
# The running example is consistent with a beam of width 3 under the coordinates below:
#   d(x,*)  h 31.4 < a 31.9 < d 33.7 < c 40.2 < g 43.4 < f 48.8 < A 53.2 < B 55.0 < b 60.6 < E 61.0
#   upper layers: A (53.2) closer than E (61.0) -> move; B (55.0) not closer than A -> stay.
#   layer 0: a expanded -> d, c adopted (beam not full), f discarded (beam full: 48.8 > 40.2)
#            c expanded -> g discarded (43.4 > 40.2)
#            d expanded -> h adopted (31.4 < 40.2), replaces c
#            h expanded -> b discarded (60.6 > 33.7); the next candidate g is farther than
#            the worst beam member -> stop.  8 records, final beam {a, d, h}.
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Ellipse, FancyBboxPatch, Rectangle

# One running example shared by panels 1-3.  The layer-1 copies of a and b are A and B.
NX = {"E": (14, 79, "l1"), "A": (42, 81, "l1"), "B": (72, 77, "l1"),
      "a": (30, 58, "l0"), "c": (11, 45, "l0"), "d": (54, 60, "l0"), "f": (90, 50, "l0"),
      "b": (95, 64, "l0"), "g": (4, 33, "l0"), "h": (66, 52, "l0"), "x": (47, 27, "x")}
E0 = [("a", "c"), ("a", "d"), ("a", "f"), ("c", "d"), ("c", "g"), ("d", "f"),
      ("d", "h"), ("f", "b"), ("h", "b")]
E1 = [("E", "A"), ("A", "B")]
OFF = {"E": dict(dx=-3.8, dy=-4.2), "A": dict(dx=0, dy=4.0), "B": dict(dx=4.4, dy=-4.2),
       "a": dict(dx=-3.8, dy=-2.0), "c": dict(dx=-3.6, dy=-3.4), "d": dict(dx=0, dy=4.2),
       "f": dict(dx=0, dy=-4.6), "b": dict(dx=4.4, dy=-3.4), "g": dict(dx=-3.6, dy=-3.2),
       "h": dict(dx=3.8, dy=-2.0), "x": dict(dx=0, dy=-5.0)}
NXc = {k: v for k, v in NX.items() if k != "x"}


def fig_method(W, P, save, edge, evl, node, box, graph, glyph):
    fig = plt.figure(figsize=(W, 3.2))
    y0 = 0.345
    pw = (1.0 - 0.012) / 4
    axs = [fig.add_axes([i * (pw + 0.004), y0, pw, 0.995 - y0]) for i in range(4)]
    for ax in axs:
        ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")
    a1, a2, a3, a4 = axs
    T = dict(fontsize=7.2, weight="bold", ha="left", va="top", linespacing=1.15)
    S5 = dict(fontsize=4.9, ha="center", va="center", linespacing=1.2)
    D = dict(fontsize=4.9, ha="left", va="top", linespacing=1.25)
    BLUE = P["blue_main"]

    # ------------------------------------------------------------------ (1) harvest
    ax = a1
    ax.text(1, 99, "(1) Harvest\ninsert(x) records every\nneighbour it evaluates", **T)
    ax.add_patch(Ellipse((50, 56), 58, 30, angle=-10, fc=BLUE, alpha=0.10, ec="none", zorder=0))
    evl(ax, NX, "E", "A", True)      # upper layer: A is closer to x than E -> move to A
    evl(ax, NX, "A", "B", False)     # upper layer: B is not closer than A -> stay at A
    evl(ax, NX, "a", "d", True)      # beam not full yet
    evl(ax, NX, "a", "c", True)      # beam not full yet
    evl(ax, NX, "a", "f", False)     # beam full (3): f is farther than its worst member
    evl(ax, NX, "c", "g", False)     # beam full: g is farther than its worst member
    evl(ax, NX, "d", "h", True)      # closer than the worst beam member
    evl(ax, NX, "h", "b", False)     # farther than the worst beam member -> stop
    graph(ax, NX, E0, E1, xnode=True, off=OFF)
    for u, v in [("x", "d"), ("x", "h")]:
        edge(ax, NX, u, v, color="k", lw=0.8, ls=(0, (3, 1.5)), z=3)
    ax.text(84, 88.5, "layer 1:\ngreedy descent", fontsize=4.9, color=P["teal"], ha="center", va="center", linespacing=1.2)
    ax.text(1, 65.5, "layer 0: beam search, width $ef_C$ = 3", fontsize=4.9, color=BLUE, ha="left", va="center")
    ax.text(25, 36.5, "beam = {a, d, h}", fontsize=4.9, color=BLUE, ha="center", va="center")
    ax.text(3, 16.5, "8 records, one per evaluation", fontsize=4.9, weight="bold", ha="left", va="center")
    ax.text(3, 11.0, "$\\langle$from, to, layer, adopt$\\rangle$", fontsize=5.2, ha="left", va="center", style="italic")
    ax.text(3, 1.5, "E,A,1,1   A,B,1,0   a,d,0,1   a,c,0,1\na,f,0,0   c,g,0,0   d,h,0,1   h,b,0,0",
            fontsize=4.9, ha="left", va="bottom", linespacing=1.25, family="DejaVu Sans Mono")

    # ---------------------------------------------------------------- (2) aggregate
    ax = a2
    ax.text(1, 99, "(2) Aggregate\nsum the records of the round\'s\ninsertions per directed edge", **T)
    rows = [("a,d,0", 7, 2, "keep"), ("a,c,0", 1, 4, "keep"), ("a,f,0", 0, 3, "drop"),
            ("d,h,0", 5, 1, "keep"), ("c,d,0", 1, 9, "keep"), ("c,g,0", 0, 14, "drop"),
            ("f,b,0", 0, 0, "drop")]
    box(ax, 14, 58, 25, 50, "records of the\nround\'s insertions\n\nfolded in flight,\none table per round", fs=5.1, fc="#F4F7FB")
    ax.add_patch(FancyArrowPatch((27.5, 58), (32.5, 58), arrowstyle="-|>", mutation_scale=5.5, color="k", lw=0.8, zorder=4))
    cx = [42, 62, 78, 92]
    hdr = ["edge", "adopt", "dis-\ncard", "kept"]
    ytop, rh = 80, 6.6
    ax.add_patch(Rectangle((33, ytop - rh * (len(rows) + 1) + 1.0), 65, rh * (len(rows) + 1),
                           fc="white", ec="#555555", lw=0.5, zorder=2))
    for j, h in enumerate(hdr):
        ax.text(cx[j], ytop - rh / 2 + 1, h, fontsize=5.1, ha="center", va="center", weight="bold", zorder=3,
                linespacing=0.9)
    ax.plot([33, 98], [ytop - rh + 1, ytop - rh + 1], color="#555555", lw=0.5, zorder=3)
    for i, (e, ad, ds_, keep) in enumerate(rows):
        yy = ytop - rh * (i + 1) - rh / 2 + 1
        if keep == "drop":
            ax.add_patch(Rectangle((33.3, yy - rh / 2 + 0.3), 64.4, rh - 0.6, fc="#EDEDED", ec="none", zorder=2))
        for j, t in enumerate([e, str(ad), str(ds_), keep]):
            ax.text(cx[j], yy, t, fontsize=5.1, ha="center", va="center", zorder=3,
                    color=(BLUE if keep == "keep" else "#8A8A8A") if j == 3 else "k",
                    weight="bold" if (j == 3 and keep == "keep") else "normal")
    ax.text(65.5, ytop + 3.6, "evidence table $\\Sigma$", fontsize=5.1, ha="center", va="center", weight="bold")
    box(ax, 50, 14.5, 99, 10.5, "support gate: an edge is written to $\\Sigma$\nonly if its adopt sum is > 0",
        fs=5.1, fc="#FFF8DC")
    ax.text(50, 1.5, "SIFT1M: $1.50\\times10^{9}$ records in two rounds $\\to$ 16.6M and\n"
                     "16.6M adopt-supported edges in the two round tables", fontsize=4.9, ha="center", va="bottom", linespacing=1.2)

    # ------------------------------------------------------------------- (3) prune
    ax = a3
    ax.text(1, 99, "(3) Support-gated pruning\ncut the edges that searches\nevaluate but rarely take", **T)
    cnt = {("a", "d"): "7/2", ("a", "c"): "1/4", ("c", "d"): "1/9", ("d", "h"): "5/1",
           ("h", "b"): "7/5", ("d", "f"): "3/1", ("A", "B"): "6/1", ("E", "A"): "9/2"}
    graph(ax, NXc, E0, E1, nocounter=[("a", "f"), ("c", "g"), ("f", "b")],
          pruned=[("c", "d"), ("A", "B")], counter=cnt, xnode=False, off=OFF)
    ax.text(50, 38.0, "edge label = adopt/discard", fontsize=4.9, ha="center", va="center", color="#444444")
    ax.text(50, 30.5, "c–d: 9 discards per adopt, worst of layer 0 $\\to$ cut\n"
                      "A–B: 6 per adopt, worst of layer 1 $\\to$ cut",
            fontsize=4.9, color=P["red_strong"], ha="center", va="center", linespacing=1.25)
    ax.text(50, 21.0, "dotted grey: no counter in $\\Sigma$, never a candidate", fontsize=4.9,
            color="#666666", ha="center", va="center")
    box(ax, 50, 6.5, 99, 13.0, "per layer: rank the edges that have a counter by\n"
                               "discard/adopt and cut the top $\\rho$ = 2%\n"
                               "(at least one edge, at most one per vertex)",
        fs=5.1, fc="#FFF8DC")

    # --------------------------------------------------------------------- (4) add
    ax = a4
    ax.text(1, 99, "(4) Connectivity completion\ntwo stages on the pruned graph", **T)
    NG = {"v": (25, 41, "reached"), "r1": (9, 54, "reached"), "r2": (41, 56, "reached"), "w": (34, 78, "l0")}
    ax.add_patch(Ellipse((25, 62), 48, 38, fc=BLUE, alpha=0.14, ec="none", zorder=0))
    ax.add_patch(Ellipse((25, 49), 36, 24, fc="none", ec=BLUE, lw=0.8, ls=(0, (3, 1.5)), zorder=1))
    edge(ax, NG, "v", "r1"); edge(ax, NG, "v", "r2")
    (x1, y1), (x2, y2) = NG["r2"][:2], NG["w"][:2]
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="<|-|>", mutation_scale=6, color=P["green_dk"],
                                 lw=2.8, shrinkA=3.4, shrinkB=3.4, zorder=4))
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="<|-|>", mutation_scale=5, color=P["green_3"],
                                 lw=1.7, shrinkA=3.4, shrinkB=3.4, zorder=5))
    for k, o in {"v": dict(dx=0, dy=-4.4), "r1": dict(dx=-3.8, dy=-3.6), "r2": dict(dx=4.4, dy=-2.6),
                 "w": dict(dx=4.4, dy=-2.6)}.items():
        node(ax, NG, k, **o)
    ax.text(25, 84.5, "reference beam (2000): reference set", fontsize=4.9, ha="center", va="center")
    ax.text(25, 29.5, "target beam (width set for\n90% recall@20) from v: returns\nr$_1$, r$_2$ but misses w", **S5)
    ax.plot([50, 50], [3, 82], color="#BBBBBB", lw=0.6)
    NB = {"u": (76, 40, "reached"), "s1": (60, 54, "l0"), "s2": (72, 75, "l0"), "s3": (88, 56, "l0"),
          "s4": (97, 68, "l0"), "s5": (95, 30, "l0")}
    ax.add_patch(Rectangle((55, 47), 43, 33, fc=BLUE, alpha=0.09, ec=BLUE, lw=0.5, ls=":", zorder=0))
    for u, v in [("u", "s1"), ("u", "s3"), ("s1", "s2"), ("u", "s5")]:
        edge(ax, NB, u, v)
    edge(ax, NB, "s3", "s4", color=P["violet"], lw=2.0, z=3)
    for k, o in {"u": dict(dx=0, dy=-4.4), "s1": dict(dx=-3.8, dy=-3.4), "s2": dict(dx=0, dy=3.8),
                 "s3": dict(dx=-4.6, dy=-3.4), "s4": dict(dx=-1.0, dy=3.8), "s5": dict(dx=0, dy=-4.4)}.items():
        node(ax, NB, k, **o)
    ax.text(75, 84.5, "top-$k$ returned set of u", fontsize=4.9, ha="center", va="center")
    ax.text(3, 21.0, "(4a) Gateway", fontsize=5.9, weight="bold", ha="left", va="center")
    ax.text(3, 16.0, "w is in the reference\nset but the target beam\nmisses it: link w to\nthe reached vertex\n"
                     "nearest to it\n(at most two per v)", **D)
    ax.text(52, 21.0, "(4b) Bridging", fontsize=5.9, weight="bold", ha="left", va="center")
    ax.text(52, 16.0, "s$_3$ reaches the fewest\npeers of the set within\n$J$ hops: add s$_3$–s$_4$\n(both directions)\n"
                      "to the unreachable\npeer that connects most", **D)

    # ------------------------------------------------------------------ legend band
    lg = fig.add_axes([0.0, 0.0, 1.0, 0.328]); lg.set_xlim(0, 100); lg.set_ylim(0, 100); lg.axis("off")
    lg.add_patch(Rectangle((0.2, 1), 99.6, 98, fc="#FAFAFA", ec="#BBBBBB", lw=0.5))
    lg.text(1.0, 93.5, "Legend", fontsize=6.3, weight="bold", ha="left", va="center")
    cols = [
        [("l0", "layer-0 vertex"), ("l1", "layer-1 vertex (E: entry point)"), ("x", "point x being inserted"),
         ("edge", "existing edge: layer 0 (grey), layer 1 (teal)"), ("same", "same vertex on both layers"),
         ("newlink", "link x adds to a beam vertex")],
        [("adopt", "neighbour evaluated and adopted\n(it enters the beam)"),
         ("discard", "evaluated and discarded; every\nevaluation is one record"),
         ("counter", "adopt/discard counts of the edge in $\\Sigma$"),
         ("noc", "edge without a counter in $\\Sigma$:\nnever a pruning candidate"),
         ("ref", "reference set of the wide beam (shaded)"), ("tgt", "target beam (dashed outline)")],
        [("reached", "vertex returned by the target beam"), ("pruned", "edge cut in stage 3 (worst discard/adopt)"),
         ("gateway", "gateway edge added in stage 4a"), ("bridge", "bridge edge added in stage 4b"),
         ("edge", "edges of 4a/4b carry no counter:\nexempt from stage 3")],
    ]
    for ci, col in enumerate(cols):
        gx = 2.0 + ci * 33.2
        for ri, (kind, text) in enumerate(col):
            yv = 83.0 - ri * 15.6
            glyph(lg, gx, yv, kind)
            lg.text(gx + 4.2, yv, text, fontsize=5.4, ha="left", va="center", linespacing=1.15)
    save(fig, "fig_method")
