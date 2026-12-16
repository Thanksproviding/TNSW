# From raw logs to the paper

`results_redo4.json` is the single source of every number, table, and figure
in Section 4 of the paper. It is produced from the raw experiment logs in
`../reproduce/results/e36/` and consumed by the table and figure scripts:

```bash
python consolidate_redo4.py   # ../reproduce/results/e36 -> results_redo4.json (+ .md); E36_RESULTS=<dir> overrides
python make_tables_v5.py      # LaTeX rows: tab:build, tab:phases, tab:recall, tab:ablation, ...
python make_equalcost_v5.py   # LaTeX rows: tab:equalcost
python make_figs_v5.py        # figures/ (pdf + png): fig:build, fig:memory, fig:rq, fig:gap, fig:iters, fig:method
```

`make_tables_v5.py` and `make_equalcost_v5.py` print rows to paste into the
LaTeX source; `make_figs_v5.py` writes `figures/` (method figure from
`fig_method_v5.py`). Requires Python 3 with `matplotlib` and `numpy`.

Running `consolidate_redo4.py` on the included logs reproduces the committed
`results_redo4.json` exactly, apart from the `source` path recorded in its
`meta`.
