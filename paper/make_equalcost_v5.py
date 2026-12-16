import json, os
D = json.load(open("results_redo4.json", encoding="utf-8"))["results"]
NAMES = [("sift1m","SIFT1M   ($d{=}128$)"),("gist1m","GIST1M   ($d{=}960$)"),("deep1m","DEEP1M   ($d{=}256$)"),("dbpedia1m","DBPEDIA  ($d{=}1536$)"),("mnist","MNIST    ($d{=}784$)"),("sift10m","SIFT10M  ($d{=}128$)")]
def itp(x,x0,y0,x1,y1): return y0+(y1-y0)*(x-x0)/(x1-x0)
for ds,nm in NAMES:
    r=D[ds]; b=r["build"]; post=r["tnsw"]["rounds"][-1]["cum_wall"]-b["hnsw_s"]; cw={x["iter"]:x["cum_wall"] for x in r["pigr_rounds"]}
    k=max([i for i in cw if cw[i]<=post]); ps=r["snap"]["pigr"]; ts=r["snap"]["tnsw_main"]; last=max(ts)
    cells=[]
    for ef in ("64","96"):
        a=ps["0"][ef] if k==0 else ps[str(k)][ef]; c=ps[str(k+1)][ef]
        f=itp(post,cw[k],a["recall"],cw[k+1],c["recall"]); t=ts[last][ef]["recall"]
        cells.append((f,t,t-f))
    p4=cw[4]; s4=r["abl"]["tnsw_split4"]; m4=r["mem"]["tnsw_split4"]["wall_s"]
    print(f"    {nm} & {post/60:.1f} & {k} & {cells[0][0]:.4f} / {cells[1][0]:.4f} & {cells[0][1]:.4f} / {cells[1][1]:.4f} & {cells[0][2]:+.4f} / {cells[1][2]:+.4f} \\\\"
          f"  % PIGR@4 wall {p4/60:.1f} = {p4/post:.2f}x TNSW post; R4 {s4['64']['recall']:.4f} vs PIGR@8 {r['eval']['pigr']['64']['recall']:.4f} ({s4['64']['recall']-r['eval']['pigr']['64']['recall']:+.4f}) cost {m4/b['pigr_total_s_at_8']*100:.0f}%")
print("% pruning-stat step ratio (PIGR sweep+prune per step) / (TNSW (harvest+aggr)/2 + prune/2)")
for ds,nm in NAMES:
    b=D[ds]["build"]; t=(b["harvest_s"]+D[ds]["tnsw"]["aggr_s"]+b["tnsw_prune_s"])/2; p=b["pigr_prune_s"]/4
    print(f"   {nm}: TNSW {t/60:.3f} min vs PIGR {p/60:.2f} min -> {p/t:.1f}x   (prune step alone {b['pigr_prune_s']/4/(b['tnsw_prune_s']/2):.0f}x)")
print("% snapshot k is after op; next adding step after the budget: (min, x budget, recall ef64, ef96, diff to TNSW ef64)")
for ds,nm in NAMES:
    r=D[ds]; b=r["build"]; post=r["tnsw"]["rounds"][-1]["cum_wall"]-b["hnsw_s"]
    cw={x["iter"]:(x["cum_wall"],x["op"]) for x in r["pigr_rounds"]}; k=max([i for i in cw if cw[i][0]<=post])
    nxt=min(i for i in cw if cw[i][1]=="add" and cw[i][0]>post); ps=r["snap"]["pigr"]; ts=r["snap"]["tnsw_main"]
    print(f"   {nm}: k={k} ({cw[k][1]}) next add iter {nxt}: {cw[nxt][0]/60:.1f} min = {cw[nxt][0]/post:.2f}x, recall {ps[str(nxt)]['64']['recall']:.4f}/{ps[str(nxt)]['96']['recall']:.4f}; TNSW {ts['2']['64']['recall']:.4f}/{ts['2']['96']['recall']:.4f}; diff {ts['2']['64']['recall']-ps[str(nxt)]['64']['recall']:+.4f}/{ts['2']['96']['recall']-ps[str(nxt)]['96']['recall']:+.4f}")
print("% TNSW-PIGR@8 diffs per cell")
for ds,nm in NAMES:
    ev=D[ds]["eval"]; d=[(f,ev["tnsw_main"][f]["recall"]-ev["pigr"][f]["recall"]) for f in ("64","96","192")]
    print("  ",nm.split()[0]," ".join(f"ef{f}:{v:+.4f}" for f,v in d))
