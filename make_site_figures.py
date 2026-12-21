"""Extra figures for the project website, computed from results/ (read only).
kNN over the budget, probe comparison, learning-rate trials, short 10 % runs, seen vs unseen on 10 %."""
import glob, pathlib, re
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parents[2]; RES = ROOT / "results"; OUT = pathlib.Path(__file__).resolve().parent / "figures"
B, O, G, TXT = "#2F5BA8", "#E07020", "#2A9D8F", "#191919"
M = [("MoCo v3", "moco_x4", B, "o"), ("VICReg", "vicreg_x4", B, "s"), ("BYOL", "byol_x2", B, "^"), ("DINO", "dino_x0.5", B, "D"),
     ("LeJEPA", "lejepa_x0.5", O, "s"), ("SALT", "salt_mae1of6", O, "^"), ("I-JEPA", "ijepa_x0.25", O, "o"),
     ("dBOT", "dbot_x8", G, "s"), ("MAE", "mae_x8", G, "o")]
plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#999999",
                     "xtick.color": "#555555", "ytick.color": "#555555"})


def prim(f):
    d = pd.read_csv(f); return d[d.primary.astype(str) == "True"]


def spread(vals, gap):
    order = np.argsort(vals); y = np.array(vals, float); out = y.copy(); last = -1e9
    for i in order: out[i] = max(y[i], last + gap); last = out[i]
    return out


def mean_curve(key, col):
    cs = []
    for f in sorted(glob.glob(str(RES / f"fin_{key}_vits_img224_s?_leo/eval.csv"))):
        d = prim(f).drop_duplicates("milestone_h", keep="last").set_index("milestone_h")[col].dropna(); cs.append(d)
    return pd.concat(cs, axis=1).mean(axis=1) * 100


# 1. kNN over the budget
fig, ax = plt.subplots(figsize=(8, 5)); ends = []
for n, k, c, m in M:
    s = mean_curve(k, "knn_acc"); x = s.index + (10 - s.index.max() if n == "SALT" else 0)
    ax.plot(x, s.values, color=c, lw=1.8, marker=m, ms=5, markeredgecolor="white"); ends.append((s.values[-1], n, x[-1]))
for (v, n, x), yy in zip(ends, spread([e[0] for e in ends], 2.2)):
    ax.annotate(f"{n} {v:.1f}", (x, v), xytext=(10.5, yy), textcoords="data", va="center", fontsize=11, color=TXT,
                arrowprops=dict(arrowstyle="-", color="#bbbbbb", lw=.6))
ax.set_xlim(0, 13.2); ax.set_xlabel("A100 GPU-hours"); ax.set_ylabel("kNN accuracy (%)"); ax.grid(axis="y", color="#eee")
fig.tight_layout(); fig.savefig(OUT / "site_knn_curves.png", dpi=180); plt.close(fig)

# 2. linear vs attentive at the end (mean of seeds)
rows = []
for n, k, c, m in M:
    lin = mean_curve(k, "linear_acc").iloc[-1]; att = mean_curve(k, "attn_acc").iloc[-1]; rows.append((n, lin, att, c))
rows.sort(key=lambda r: r[2])
fig, ax = plt.subplots(figsize=(8, 4.6))
for i, (n, lin, att, c) in enumerate(rows):
    ax.plot([lin, att], [i, i], color="#cccccc", lw=3, zorder=1)
    ax.scatter([lin], [i], color="white", edgecolor=c, s=70, lw=2, zorder=2); ax.scatter([att], [i], color=c, s=70, zorder=3)
    ax.text(att + 0.6, i, f"+{att - lin:.1f}", va="center", fontsize=11, color="#555555")
ax.set_yticks(range(len(rows)), [r[0] for r in rows]); ax.set_xlabel("accuracy (%) at 10 GPU-hours: open = linear, filled = attentive")
ax.grid(axis="x", color="#eee"); fig.tight_layout(); fig.savefig(OUT / "site_probes.png", dpi=180); plt.close(fig)

# 3. learning-rate trials (1 GPU-hour, held-out training images)
fig, axs = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
fam = {"invariance": ["moco", "vicreg", "byol", "dino"], "JEPA": ["ijepa", "lejepa", "salt"], "reconstruction": ["mae", "dbot"]}
names = {"moco": "MoCo v3", "vicreg": "VICReg", "byol": "BYOL", "dino": "DINO", "ijepa": "I-JEPA", "lejepa": "LeJEPA", "salt": "SALT", "mae": "MAE", "dbot": "dBOT"}
for ax, (fname, ms) in zip(axs, fam.items()):
    for j, meth in enumerate(ms):
        pts = []
        for f in glob.glob(str(RES / f"lr_{meth}_x*_vits_img224_leo/eval.csv")):
            mult = float(re.search(r"_x([0-9.]+)_", f).group(1)); d = prim(f)
            if not len(d): continue
            v = max(float(x.split(":")[1]) for x in d.linear_val_accs.iloc[-1].split(";")) * 100; pts.append((mult, v))
        pts.sort()
        if pts: ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", lw=1.8, ms=5, label=names[meth])
    ax.set_xscale("log", base=2); ax.set_title(fname, fontsize=13); ax.set_xlabel("multiple of the official learning rate")
    ax.grid(color="#eee"); ax.legend(fontsize=10, frameon=False)
axs[0].set_ylabel("held-out linear accuracy (%)"); fig.tight_layout(); fig.savefig(OUT / "site_lr_trials.png", dpi=180); plt.close(fig)

# 4. short 10 % runs
fig, ax = plt.subplots(figsize=(7.5, 4.4))
for name, run, c, m in [("MoCo v3, ViT-S", "fin_moco_x4_d10_e800_vits_img224_s0_cmpe", B, "o"), ("I-JEPA, ViT-S", "fin_ijepa_x0.25_d10_e800_vits_img224_s0_cmpe", O, "o"),
                        ("I-JEPA, ViT-T", "fin_ijepa_d10_e800_vitt_img224_s0_cmpe", O, "^")]:
    d = prim(RES / run / "eval.csv").drop_duplicates("milestone_ep", keep="last")
    ax.plot(d.milestone_ep, d.linear_acc * 100, color=c, marker=m, lw=2, ms=6, markeredgecolor="white", ls="--" if "ViT-T" in name else "-")
    ax.annotate(name, (d.milestone_ep.iloc[-1], d.linear_acc.iloc[-1] * 100), xytext=(8, 0), textcoords="offset points", va="center", fontsize=11)
ax.set_xscale("log"); ax.set_xticks([50, 100, 200, 400, 800], ["50", "100", "200", "400", "800"]); ax.set_xlim(40, 2200)
ax.set_xlabel("epoch (800-epoch runs, 12.7k images)"); ax.set_ylabel("linear accuracy (%)"); ax.grid(axis="y", color="#eee")
fig.tight_layout(); fig.savefig(OUT / "site_d10_short.png", dpi=180); plt.close(fig)

# 5. seen vs unseen on 10 %
fig, axs = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
for ax, (title, run) in zip(axs, [("I-JEPA (moving target)", "fin_ijepa_x0.25_d10_vits_img224_s0_cmpe"), ("I-JEPA, frozen MAE target", "fin_salt_mae_d10_x0.25_vits_img224_s0_cmpe"),
                                  ("MoCo v3", "fin_moco_x4_d10_vits_img224_s0_cmpe")]):
    d = pd.read_csv(RES / run / "seen_unseen.csv")
    if "readout" in d and (d.readout == "cls").any(): d = d[d.readout == "cls"]
    d = d[d.null_check.astype(str) == "False"].drop_duplicates("milestone_ep", keep="last")
    x = d.milestone_ep / d.milestone_ep.max()
    ax.plot(x, d.linear_seen, color="#444444", marker="o", lw=2, label="seen in pretraining")
    ax.plot(x, d.linear_unseen, color="#444444", marker="o", lw=2, ls="--", mfc="white", label="never seen")
    ax.set_title(title, fontsize=13); ax.set_xticks([1/8, 1/4, 1/2, 3/4, 1], ["1/8", "1/4", "1/2", "3/4", "end"]); ax.grid(axis="y", color="#eee")
axs[0].set_ylabel("linear accuracy (%)"); axs[0].legend(frameon=False, fontsize=10); fig.supxlabel("fraction of the run (10 % of ImageNet-100)", fontsize=12)
fig.tight_layout(); fig.savefig(OUT / "site_seen_unseen.png", dpi=180); plt.close(fig)
print("done")
