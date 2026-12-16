"""Consolidate the E36 redo4 evaluation (TNSW main experiment, 2026-12-14) into one
canonical file: results_redo4.json + results_redo4.md.

Source: the raw outputs of the runs, copied under
  reproduce/results/e36/out/<ds>/{eval,eval_abl,eval_snap}.txt, mem.<m>.txt
  reproduce/results/e36/logs/<ds>.log, <ds>.abl.log
(or another directory with the same layout through the E36_RESULTS environment variable).

One test: 5 methods x 6 datasets on one machine (Xeon Gold 6342, 18 pinned cores).
  eval.txt      5 reps per method, ef in {16..192} (IVFPQ: nprobe)
  eval_abl.txt  1 rep per ablation arm (add_only / gate_off / split2 / split4)
  eval_snap.txt 1 rep per refinement iteration (TNSW main and PIGR)
Build time accounting (user rule 2026-12-15):
  PIGR build time = bare HNSW build time (its input index is exactly that run).
  TNSW build time = whole process wall (build incl. trail harvest + aggregation +
  calibration pair + refinement), measured with /usr/bin/time -v.
"""
import re, os, json, statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.environ.get("E36_RESULTS", os.path.join(HERE, "..", "reproduce", "results", "e36"))
EFS = [16, 24, 32, 48, 64, 96, 128, 192]
METHODS = ["hnsw", "tnsw_main", "pigr", "nsg", "ivfpq"]
GRAPH = ["hnsw", "tnsw_main", "pigr", "nsg"]
ARMS = ["tnsw_add_only", "tnsw_gate_off", "tnsw_split2", "tnsw_split4"]
DATASETS = {
    "sift1m":    dict(name="SIFT1M",    n=1000000,  dim=128),
    "gist1m":    dict(name="GIST1M",    n=1000000,  dim=960),
    "deep1m":    dict(name="DEEP1M",    n=1000000,  dim=256),
    "dbpedia1m": dict(name="DBPEDIA",   n=990000,   dim=1536),
    "mnist":     dict(name="MNIST",     n=60000,    dim=784),
    "sift10m":   dict(name="SIFT10M",   n=10000000, dim=128),
}
PIGR_ITERS = 8


def read(p):
    with open(p, encoding="utf-8", errors="ignore") as f:
        return f.read().replace("\r", "")


def parse_eval(path):
    """-> {name: {ef: [(recall, qps), ...]}}  (one tuple per rep)."""
    out, cur = {}, None
    for l in read(path).splitlines():
        m = re.match(r"#{6,} (\S+) rep (\d+)", l)
        if m:
            cur = m.group(1); out.setdefault(cur, {}); continue
        m = re.match(r"(?:ef|nprobe)=(\d+) recall@10=([\d.]+) .*?qps=([\d.]+)", l)
        if m and cur is not None:
            out[cur].setdefault(int(m.group(1)), []).append((float(m.group(2)), float(m.group(3))))
    return out


def finalize(raw):
    o = {}
    for p, lst in sorted(raw.items()):
        r = [x[0] for x in lst]; q = [x[1] for x in lst]
        o[str(p)] = dict(recall=round(st.mean(r), 4), recall_min=round(min(r), 4), recall_max=round(max(r), 4),
                         qps=round(st.mean(q), 1),
                         qps_std=round(st.stdev(q), 1) if len(q) > 1 else 0.0, n_rep=len(q))
    return o


def parse_mem(path):
    if not os.path.exists(path):
        return None
    wall, rss = None, 0
    for l in read(path).splitlines():
        m = re.search(r"Elapsed \(wall clock\) time \(h:mm:ss or m:ss\): (\S+)", l)
        if m:
            parts = [float(x) for x in m.group(1).split(":")]
            wall = parts[0] * 3600 + parts[1] * 60 + parts[2] if len(parts) == 3 else parts[0] * 60 + parts[1]
        m = re.search(r"Maximum resident set size \(kbytes\): (\d+)", l)
        if m:
            rss = max(rss, int(m.group(1)))
    csv = path.replace(".txt", ".csv")
    if os.path.exists(csv):
        for l in read(csv).splitlines():
            try:
                rss = max(rss, int(l.split()[1]))
            except (ValueError, IndexError):
                pass
    return dict(wall_s=round(wall, 1), peak_gb=round(rss / 1048576, 2))


def section(log, start, end):
    i = log.rfind(start)
    if i < 0:
        return ""
    j = log.find(end, i)
    return log[i: j if j > 0 else None]


def parse_rounds(seg):
    rl = []
    for l in seg.splitlines():
        m = re.search(r"\[e36 round\] iter=(\d+) op=(\w+) op_time=([\d.]+)(?: iter_wall=([\d.]+))? cum_wall=([\d.]+) "
                      r"op_edges=(\d+) pruned_cum=(\d+) truth_add_cum=(\d+) tree_add_cum=(\d+)", l)
        if m:
            g = m.groups()
            rl.append(dict(iter=int(g[0]), op=g[1], op_time=float(g[2]),
                           iter_wall=float(g[3]) if g[3] else None, cum_wall=float(g[4]),
                           op_edges=int(g[5]), pruned_cum=int(g[6]), truth_add_cum=int(g[7]), tree_add_cum=int(g[8])))
    return rl


def parse_v4(seg):
    d = {}
    m = re.search(r"v4 done: arm=(\w+) build=([\d.]+)s aggr=([\d.]+)s pseudoq=([\d.e+-]+)s refine=([\d.]+)s total=([\d.]+)s events=(\d+)", seg)
    if not m:
        return None
    g = m.groups()
    d.update(arm=g[0], build_s=float(g[1]), aggr_s=float(g[2]), pseudoq_s=float(g[3]), refine_s=float(g[4]),
             total_s=float(g[5]), events=int(g[6]))
    m = re.search(r"fold_thread=([\d.]+)s build_stalled=([\d.]+)s", seg)
    if m:
        d.update(fold_thread_s=float(m.group(1)), build_stalled_s=float(m.group(2)))
    d["batches"] = [dict(insertions=int(a), events=int(b), distinct=int(c), kept=int(e))
                    for a, b, c, e in re.findall(r"v4 batch \d+: (?:chunks=\[[^\)]*\) )?insertions=(\d+) events=(\d+) distinct=(\d+) kept=(\d+)", seg)]
    d["schedule"] = [(int(a), int(c)) for a, c in re.findall(r"\[e36 schedule\] round \d+: insertions=\[(\d+),(\d+)\)", seg)]
    d["events_per_search_final"] = (None if not re.search(r"x ([\d.]+) events per search", seg)
                                    else float(re.search(r"x ([\d.]+) events per search", seg).group(1)))
    d["rounds"] = parse_rounds(seg)
    return d


def qps_at_recall(ev, target):
    """Linear interpolation of QPS in recall@10 over the ef sweep (None if out of range)."""
    pts = sorted((v["recall"], v["qps"]) for k, v in ev.items())
    if target < pts[0][0] or target > pts[-1][0]:
        return None
    for (r0, q0), (r1, q1) in zip(pts, pts[1:]):
        if r0 <= target <= r1:
            return None if r1 == r0 else q0 + (q1 - q0) * (target - r0) / (r1 - r0)
    return None


data = dict(meta=dict(
    run="E36 redo4 (finished 2026-12-14 22:11 UTC)", source=SRC,
    machine="one Xeon Gold 6342 host, taskset 0-17, 18 threads build, 16 folding threads; single-thread queries",
    methods=METHODS, ablation_arms=ARMS, efs=EFS, datasets={k: dict(n=v["n"], dim=v["dim"]) for k, v in DATASETS.items()},
    pigr_iters=PIGR_ITERS,
    build_time_rule="PIGR total = bare HNSW build + PIGR post-build wall (cum_wall at iter 8); TNSW total = process wall (/usr/bin/time -v)",
    qps_at_recall="linear interpolation in recall@10 over the ef sweep"),
    results={})

for ds, meta in DATASETS.items():
    o = f"{SRC}/out/{ds}"
    ev_raw = parse_eval(f"{o}/eval.txt")
    ev = {m: finalize(ev_raw[m]) for m in METHODS if m in ev_raw}
    abl_raw = parse_eval(f"{o}/eval_abl.txt")
    abl = {m: finalize(abl_raw[m]) for m in abl_raw}
    sn_raw = parse_eval(f"{o}/eval_snap.txt")
    snap = {"tnsw_main": {}, "pigr": {}}
    for k, v in sn_raw.items():
        m = re.match(r"(tnsw_main|pigr)_snap/iter(\d+)", k)
        if m:
            snap[m.group(1)][int(m.group(2))] = finalize(v)
    mem = {m: parse_mem(f"{o}/mem.{m}.txt") for m in METHODS + ARMS}
    log = read(f"{SRC}/logs/{ds}.log")
    tn = parse_v4(section(log, f"=== [{ds}] tnsw_main START", f"=== [{ds}] tnsw_main END"))
    pg = parse_rounds(section(log, f"=== [{ds}] pigr START", f"=== [{ds}] pigr END"))
    al = read(f"{SRC}/logs/{ds}.abl.log")
    ablrun = {}
    for arm in ARMS:
        v = parse_v4(section(al, f"=== [{ds}] {arm} START", f"=== [{ds}] {arm} END"))
        if v:
            ablrun[arm] = v
    pg8 = [r for r in pg if r["iter"] <= PIGR_ITERS]
    hnsw_s = mem["hnsw"]["wall_s"]
    pigr_post8 = pg8[-1]["cum_wall"]
    pigr_post_all = pg[-1]["cum_wall"]
    tnsw_s = mem["tnsw_main"]["wall_s"]
    build = dict(
        hnsw_s=hnsw_s, pigr_post_s_at_8=round(pigr_post8, 1), pigr_total_s_at_8=round(hnsw_s + pigr_post8, 1),
        pigr_total_s_all_iters=round(hnsw_s + pigr_post_all, 1), pigr_iters_run=len(pg),
        tnsw_s=tnsw_s, tnsw_timers_total_s=tn["total_s"],
        ratio=round(tnsw_s / (hnsw_s + pigr_post8), 4), saving=round(1 - tnsw_s / (hnsw_s + pigr_post8), 4),
        harvest_s=round(tn["build_s"] - hnsw_s, 1),
        pigr_prune_s=round(sum(r["op_time"] for r in pg8 if r["op"] == "prune"), 1),
        pigr_add_s=round(sum(r["op_time"] for r in pg8 if r["op"] == "add"), 1),
        tnsw_prune_s=round(sum(r["op_time"] for r in tn["rounds"] if r["op"] == "prune"), 1),
        tnsw_add_s=round(sum(r["op_time"] for r in tn["rounds"] if r["op"] == "add"), 1),
    )
    build["pigr_other_s"] = round(pigr_post8 - build["pigr_prune_s"] - build["pigr_add_s"], 1)
    # equal-recall QPS: targets = HNSW recall@10 at ef 32 and 96
    eq = {}
    for f in (32, 64, 96):
        t = ev["hnsw"][str(f)]["recall"]
        eq[str(f)] = dict(target=t, **{m: (None if qps_at_recall(ev[m], t) is None else round(qps_at_recall(ev[m], t), 1))
                                      for m in GRAPH})
    for arm in ARMS:
        if arm in abl:
            a = abl[arm]
            eq[arm] = {f: (None if qps_at_recall(a, eq[str(f)]["target"]) is None else round(qps_at_recall(a, eq[str(f)]["target"]), 1))
                       for f in (32, 64, 96)}
    data["results"][ds] = dict(name=meta["name"], n=meta["n"], dim=meta["dim"], eval=ev, abl=abl, snap=snap,
                               mem=mem, build=build, tnsw=tn, pigr_rounds=pg, abl_run=ablrun, equal_recall=eq)

with open(os.path.join(HERE, "results_redo4.json"), "w", encoding="utf-8") as f:
    json.dump(data, f, indent=1, ensure_ascii=False)

# ------------------------------------------------------------------ markdown
L = [f"# E36 redo4 results ({data['meta']['run']})", "",
     "recall@10 / QPS = mean over reps; build times in seconds (process wall).", ""]
for ds, r in data["results"].items():
    ev, b, mem = r["eval"], r["build"], r["mem"]
    L += [f"\n## {r['name']} (n={r['n']}, d={r['dim']})", "",
          "| ef | " + " | ".join(f"{m} rec / qps" for m in METHODS) + " |", "|" + "---|" * (len(METHODS) + 1)]
    for f in EFS:
        row = f"| {f} |"
        for m in METHODS:
            v = ev[m].get(str(f))
            row += f" {v['recall']:.4f} / {v['qps']:.0f} |" if v else " - |"
        L.append(row)
    L += ["", "Equal-recall QPS (target = HNSW recall at ef):", "| target ef | recall | " + " | ".join(GRAPH + ARMS) + " |", "|" + "---|" * (3 + len(GRAPH) + len(ARMS))]
    for f in ("32", "64", "96"):
        e = r["equal_recall"][f]
        row = f"| {f} | {e['target']:.4f} |"
        for m in GRAPH:
            row += f" {e[m]:.0f} |" if e[m] is not None else " - |"
        for a in ARMS:
            row += f" {r['equal_recall'][a][int(f)]:.0f} |" if r["equal_recall"].get(a, {}).get(int(f)) is not None else " - |"
        L.append(row)
    t = r["tnsw"]
    L += ["", f"Build (s): HNSW {b['hnsw_s']:.0f} | PIGR@8 total {b['pigr_total_s_at_8']:.0f} (post {b['pigr_post_s_at_8']:.0f}: prune {b['pigr_prune_s']:.0f} / add {b['pigr_add_s']:.0f} / other {b['pigr_other_s']:.0f}; iters run {b['pigr_iters_run']}, all-iters post {b['pigr_total_s_all_iters']:.0f}) | "
          f"TNSW {b['tnsw_s']:.0f} (timers: build {t['build_s']:.0f} incl. harvest {b['harvest_s']:.0f}, aggr {t['aggr_s']:.1f}, pseudoq {t['pseudoq_s']:.1f}, refine {t['refine_s']:.0f}: prune {b['tnsw_prune_s']:.0f} / add {b['tnsw_add_s']:.0f}) | TNSW/PIGR {b['ratio']:.3f} saving {b['saving']:.3f}",
          "", "Peak GB / wall: " + " | ".join(f"{m} {mem[m]['peak_gb']} GB {mem[m]['wall_s']:.0f}s" for m in METHODS + ARMS if mem[m]),
          "", "TNSW batches: " + "; ".join(f"ins {x['insertions']} events {x['events']} distinct {x['distinct']} kept {x['kept']}" for x in t["batches"]) +
          f" | schedule {t['schedule']} events/search on final graph {t['events_per_search_final']}",
          "TNSW rounds: " + "; ".join(f"i{x['iter']} {x['op']} {x['op_time']:.0f}s cum {x['cum_wall']:.0f}" for x in r["tnsw"]["rounds"]),
          "PIGR rounds: " + "; ".join(f"i{x['iter']} {x['op']} {x['op_time']:.0f}s cum {x['cum_wall']:.0f}" for x in r["pigr_rounds"]),
          "", "Ablation (ef64): " + " | ".join(f"{a} rec {r['abl'][a]['64']['recall']:.4f} qps {r['abl'][a]['64']['qps']:.0f} total {r['abl_run'][a]['total_s']:.0f}s" for a in ARMS),
          "Snapshots rec@ef64: TNSW " + " ".join(f"{r['snap']['tnsw_main'][k]['64']['recall']:.4f}" for k in sorted(r['snap']['tnsw_main'])) +
          " | PIGR " + " ".join(f"{r['snap']['pigr'][k]['64']['recall']:.4f}" for k in sorted(r['snap']['pigr'])), ""]
with open(os.path.join(HERE, "results_redo4.md"), "w", encoding="utf-8") as f:
    f.write("\n".join(L) + "\n")
print("wrote results_redo4.json / .md")
for ds, r in data["results"].items():
    print(f"{ds:10s} reps={ {m: len(r['eval'][m]['64']) if '64' in r['eval'][m] else 0 for m in METHODS} } ratio={r['build']['ratio']} saving={r['build']['saving']}")
