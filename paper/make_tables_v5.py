# make_tables_v5.py -- print the LaTeX table rows of main.tex from results_redo4.json
# (same source as make_figs_v5.py).  Paste the output into main.tex verbatim.
import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
D = json.load(open(os.path.join(HERE, "results_redo4.json"), encoding="utf-8"))["results"]
DS = [("sift1m", "SIFT1M   ($d{=}128$)"), ("gist1m", "GIST1M   ($d{=}960$)"), ("deep1m", "DEEP1M   ($d{=}256$)"),
      ("dbpedia1m", "DBPEDIA  ($d{=}1536$)"), ("mnist", "MNIST    ($d{=}784$)"), ("sift10m", "SIFT10M  ($d{=}128$)")]
M = {"HNSW": "hnsw", "PIGR": "pigr", "TNSW": "tnsw_main", "NSG": "nsg", "IVFPQ": "ivfpq"}


def m1(s):
    return f"{s / 60:.2f}" if s < 600 else f"{s / 60:.1f}"


def phases(key):
    r = D[key]; b = r["build"]; t = r["tnsw"]
    return dict(base=b["hnsw_s"], harvest=b["harvest_s"], aggr=t["aggr_s"], prune=b["tnsw_prune_s"], add=b["tnsw_add_s"],
                setup=(t["refine_s"] - b["tnsw_prune_s"] - b["tnsw_add_s"]) + (b["tnsw_s"] - t["total_s"]),
                p_prune=b["pigr_prune_s"], p_add=b["pigr_add_s"],
                p_other=b["pigr_post_s_at_8"] - b["pigr_prune_s"] - b["pigr_add_s"], tt=b["tnsw_s"], pt=b["pigr_total_s_at_8"])


print("% ---- tab:build (minutes; peak RSS GB; ratio)")
for key, name in DS:
    r = D[key]; mem = r["mem"]
    b = r["build"]
    print(f"    {name} & {m1(mem['hnsw']['wall_s'])} & {m1(b['pigr_total_s_at_8'])} & {m1(b['tnsw_s'])} & "
          f"{m1(mem['nsg']['wall_s'])} & {m1(mem['ivfpq']['wall_s'])} & {b['ratio']:.2f} & "
          f"{mem['hnsw']['peak_gb']:.2f} & {mem['pigr']['peak_gb']:.1f} & {mem['tnsw_main']['peak_gb']:.1f} \\\\")

print("% ---- tab:phases (minutes)")
for key, name in DS:
    d = phases(key)
    f = lambda s: (f"{s/60:.3f}" if s < 6 else (f"{s/60:.2f}" if s < 600 else f"{s/60:.1f}"))
    print(f"    {name} & {f(d['base'])} & {f(d['harvest'])} & {f(d['aggr'])} & {f(d['prune'])} & {f(d['add'])} & {f(d['setup'])} & "
          f"{f(d['base'])} & {f(d['p_prune'])} & {f(d['p_add'])} & {f(d['p_other'])} \\\\")

print("% ---- per-step costs (minutes per pruning step / per adding step)")
for key, name in DS:
    d = phases(key)
    print(f"    {name}: TNSW prune/step {d['prune']/120:.2f} add/step {d['add']/120:.2f} | "
          f"PIGR prune/step {d['p_prune']/240:.1f} add/step {d['p_add']/240:.1f} | sweep/prune-step ratio {(d['p_prune']/240)/(d['prune']/120):.0f} | "
          f"harv+aggr {(d['harvest']+d['aggr'])/60:.2f}")

print("% ---- tab:recall (ef 64 / 96 / 192; IVFPQ nprobe 32)")
for key, name in DS:
    r = D[key]; ev = r["eval"]
    cells = []
    for f in ("64", "96", "192"):
        vals = {m: ev[k][f]["recall"] for m, k in M.items() if m != "IVFPQ"}
        best = max(vals["HNSW"], vals["PIGR"], vals["TNSW"])
        for m in ("HNSW", "PIGR", "TNSW"):
            v = vals[m]
            cells.append(("\\textbf{" + f"{v:.4f}" + "}") if (v == best and v > max(vals["HNSW"], vals["PIGR"] if m == "TNSW" else vals["TNSW"]))
                         else f"{v:.4f}")
        cells.append(f"{vals['NSG']:.4f}")
    print(f"    {name} & " + " & ".join(cells) + f" & {ev['ivfpq']['32']['recall']:.4f} \\\\")

print("% ---- TNSW - PIGR recall differences")
for key, name in DS:
    ev = D[key]["eval"]
    print("   ", name, " ".join(f"ef{f}:{ev['tnsw_main'][f]['recall']-ev['pigr'][f]['recall']:+.4f}" for f in ("64", "96", "128", "192")),
          "| TNSW-HNSW ef96", f"{ev['tnsw_main']['96']['recall']-ev['hnsw']['96']['recall']:+.4f}")

print("% ---- tab:qps (mean (std)) at ef 64 / 96 / 192")
for key, name in DS:
    ev = D[key]["eval"]
    for f in ("64", "96", "192"):
        row = [f"{ev[k][f]['qps']:.0f}\\,({ev[k][f]['qps_std']:.0f})" for k in ("hnsw", "pigr", "tnsw_main", "nsg")]
        print(f"    {name} & {f} & " + " & ".join(row) + " \\\\")
print("% IVFPQ QPS nprobe32:", "; ".join(f"{n.split()[0]} {D[k]['eval']['ivfpq']['32']['qps']:.0f} ({D[k]['eval']['ivfpq']['32']['qps_std']:.0f})" for k, n in DS))
print("% IVFPQ recall by nprobe:", {k: {p: v["recall"] for p, v in D[k]["eval"]["ivfpq"].items()} for k in ("sift1m",)})

print("% ---- tab:ablation (ef64 recall / QPS / pruned edges / total wall min)")
ARMS = [("tnsw_main", "TNSW (main: prune first, $R{=}2$, gate on)"), ("tnsw_add_only", "\\quad add first, $R{=}2$, gate on"),
        ("tnsw_gate_off", "\\quad prune first, $R{=}2$, gate off"), ("tnsw_split2", "\\quad interleaved split, $R{=}2$"),
        ("tnsw_split4", "\\quad interleaved split, $R{=}4$")]
for key, name in DS:
    r = D[key]
    for i, (arm, lab) in enumerate(ARMS):
        if arm == "tnsw_main":
            rec, qps, run, wall = r["eval"][arm]["64"]["recall"], r["eval"][arm]["64"]["qps"], r["tnsw"], r["mem"][arm]["wall_s"]
        else:
            rec, qps, run, wall = r["abl"][arm]["64"]["recall"], r["abl"][arm]["64"]["qps"], r["abl_run"][arm], r["mem"][arm]["wall_s"]
        pruned = run["rounds"][-1]["pruned_cum"]
        ds = name if i == 0 else ""
        print(f"    {ds} & {lab} & {rec:.4f} & {qps:.0f} & {pruned:,} & {wall/60:.1f} \\\\".replace(",", "{,}"))
    print()

print("% ---- tab:trailvol")
for key, name in DS:
    r = D[key]; t = r["tnsw"]; n = r["n"]
    bt = t["batches"]; ev = t["events"]
    print(f"    {name} & ${ev/1e9:.2f}{{\\times}}10^{{9}}$ & {ev/n:.0f} & {t['events_per_search_final']:.0f} & "
          + " / ".join(f"{b['distinct']/1e6:.1f}" for b in bt) + " & " + " / ".join(f"{b['kept']/1e6:.2f}" for b in bt)
          + " & " + ", ".join(f"[{a/1e3:.0f}k,{c/1e3:.0f}k)" if n <= 1e5 else f"[{a/1e6:.2f},{c/1e6:.2f})" for a, c in t["schedule"]) + " \\\\")

print("% ---- tab:ledger (removed / gateway / bridge), PIGR@8 vs TNSW")
for key, name in DS:
    r = D[key]
    for lab, rl in (("PIGR", r["pigr_rounds"][:8]), ("TNSW", r["tnsw"]["rounds"])):
        x = rl[-1]
        print(f"    {name if lab == 'PIGR' else ''} & {lab} & {x['pruned_cum']:,} & {x['truth_add_cum']:,} & {x['tree_add_cum']:,} \\\\".replace(",", "{,}"))
    print()
print("% PIGR pruned per round:", {k: [x["op_edges"] for x in D[k]["pigr_rounds"][:8] if x["op"] == "prune"] for k in ("gist1m", "sift10m")})
print("% TNSW pruned per round:", {k: [x["op_edges"] for x in D[k]["tnsw"]["rounds"]] for k in ("gist1m", "sift10m")})
print("% PIGR post@4 vs @8 (s):", {k: (D[k]["pigr_rounds"][3]["cum_wall"], D[k]["pigr_rounds"][7]["cum_wall"]) for k, _ in DS})
