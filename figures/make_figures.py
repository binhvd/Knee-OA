"""Regenerates the paper's figures from the experiment logs in results_used/.
Usage: python make_figures.py   (needs matplotlib, numpy)"""
import json, pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

H = pathlib.Path(__file__).resolve().parent
R = {}
for f in (H / "results_used").glob("*.jsonl"):
    for line in open(f):
        d = json.loads(line); R[d["model"]] = d
BLUE, ORANGE, AQUA, INK, MUTE = "#257de0", "#f47230", "#00b894", "#191919", "#666666"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#bbbbbb", "text.color": INK,
    "axes.labelcolor": INK, "xtick.color": MUTE, "ytick.color": INK, "pdf.fonttype": 42,
    "axes.spines.top": False, "axes.spines.right": False})
N = 1656
Z = np.load(H / "results_used" / "retrained_probabilities.npz")   # retrained networks, one array per family
Y = Z["test_y"]; PID = np.array([i[:7] for i in Z["test_id"]])
T = np.load(H / "results_used" / "two_architecture_model.npz")      # ConvNeXt-Large and EfficientNetV2-L, five folds each
_ix = {str(i): j for j, i in enumerate(T["test_id"])}; _o = [_ix[str(i)] for i in Z["test_id"]]; assert (T["test_y"][_o] == Y).all()
NEWP = {"NC": T["convnext_large_test"].mean(0)[_o], "NE": T["efficientnetv2_l_test"].mean(0)[_o]}
def pred(*fams):
    if fams[0] in NEWP: return np.mean([NEWP[k] for k in fams], 0).argmax(1)
    return np.mean([Z["test_" + k].mean(0) for k in fams], 0).argmax(1)
def scores(p, y=Y):
    c = np.zeros((5, 5)); np.add.at(c, (y, p), 1)
    w = (np.arange(5)[:, None] - np.arange(5)) ** 2; e = np.outer(c.sum(1), c.sum(0)) / c.sum()
    return np.trace(c) / c.sum(), 1 - (w * c).sum() / (w * e).sum()
_u, _inv = np.unique(PID, return_inverse=True); _g = [np.where(_inv == i)[0] for i in range(len(_u))]
_rng = np.random.default_rng(0); BOOT = [np.concatenate([_g[i] for i in _rng.integers(0, len(_g), len(_g))]) for _ in range(1000)]

# ---- Figure: families vs ensembles
F = ["F1", "F2", "F3", "F4", "F5", "F6", "F7"]
rows = [("F1  DenseNet201, 5-fold CV", F[:1], 0), ("F2  DenseNet201, train+val", F[1:2], 0),
        ("F3  DenseNet201, no class weights", F[2:3], 0), ("F4  DenseNet201, two-head", F[3:4], 0),
        ("F5  ConvNeXt-Tiny", F[4:5], 0), ("F6  EfficientNet-B3", F[5:6], 0),
        ("F7  DenseNet201, Gornale-pretrained", F[6:], 0), ("F1–F7  Seven-family ensemble", F, 1),
        ("ConvNeXt-Large, 5-fold", ["NC"], 0), ("EfficientNetV2-L, 5-fold", ["NE"], 0), ("Final model (both)", ["NC", "NE"], 1)]
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.6), sharey=True)
y = np.arange(len(rows))[::-1].astype(float); y[8:] -= 0.6
for a, k, lab in ((ax[0], 0, "Test accuracy"), (ax[1], 1, "Test QWK")):
    for e, c, n in ((0, BLUE, "Networks of one configuration"), (1, ORANGE, "Combination of configurations")):
        i = [j for j, r in enumerate(rows) if r[2] == e]
        q = [pred(*rows[j][1]) for j in i]; v = np.array([scores(p)[k] for p in q])
        se = [np.std([scores(p[b], Y[b])[k] for b in BOOT]) for p in q]
        a.errorbar(v, y[i], xerr=se, fmt="none", ecolor=c, elinewidth=1, alpha=.55)
        a.plot(v, y[i], "o", ms=6.5, color=c, mec="white", mew=1, label=n)
        for vv, yy in zip(v, y[i]): a.text(vv, yy + .27, f"{vv:.3f}", ha="center", va="bottom", fontsize=7, color=MUTE)
    a.set_xlabel(lab); a.grid(axis="x", color="#ececec", lw=.7); a.set_axisbelow(True); a.tick_params(length=0)
ax[0].set_yticks(y); ax[0].set_yticklabels([r[0] for r in rows]); ax[0].set_ylim(-1.2, 11)
h, l = ax[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=2, frameon=False); fig.tight_layout(rect=(0, 0, 1, .94))
fig.savefig(H / "fig_ensemble.pdf"); plt.close(fig)

# ---- Figure: confusion matrix of the final model
C = np.zeros((5, 5), int); np.add.at(C, (Y, pred("NC", "NE")), 1)
P = C / C.sum(1, keepdims=True)
fig, a = plt.subplots(figsize=(3.7, 3.4))
a.imshow(P, cmap=LinearSegmentedColormap.from_list("b", ["#ffffff", "#cce3fd", "#6aabf1", "#257de0", "#0e3d7e"]), vmin=0, vmax=1)
for i in range(5):
    for j in range(5):
        a.text(j, i, f"{C[i, j]}\n{P[i, j]:.0%}", ha="center", va="center", fontsize=8, color="white" if P[i, j] > .45 else INK)
a.set_xticks(range(5)); a.set_yticks(range(5)); a.set_xlabel("Predicted KL grade"); a.set_ylabel("Reference KL grade")
a.tick_params(length=0); [s.set_visible(False) for s in a.spines.values()]
fig.tight_layout(); fig.savefig(H / "fig_confusion.pdf"); plt.close(fig)

# ---- Figure: accuracy vs grade-1 recall
g = lambda m: (R[m]["test_grade1_recall"], R[m]["test_tta"]["accuracy"])
groups = [("Decision rule only (selected ensemble $S$)", BLUE, "o", [
            (87 / 296, .71437, "argmax", (-7, -3), "right"), (28 / 296, .70350, "prior correction", (0, 7), "center"),
            (.1858, .6999, "specialist, $t$=0.50", (0, -13), "center"), (.4561, .6407, "specialist, $t$=0.30", (-8, -3), "right")]),
          ("Balanced sampling (train+val)", AQUA, "s", [
            (*g("densenet201_v27_balanced_only_3seed_bag"), "balanced sampler", (8, -4), "left"),
            (*g("densenet201_v27_balanced_plus_weights_3seed_bag"), "sampler + class weights", (0, 9), "center")]),
          ("Models trained with validation data", ORANGE, "D", [
            *[((q[Y == 1] == 1).mean(), (q == Y).mean(), t, (7, 0), "left") for q, t in ((pred("F1", "F2"), "F1+F2"), (pred(*F), "F1–F7"), (pred("NC", "NE"), "final model"))]])]
fig, a = plt.subplots(figsize=(5.6, 3.3))
for n, c, m, pts in groups:
    a.plot([p[0] for p in pts], [p[1] for p in pts], m, color=c, ms=7.5, mec="white", mew=1, label=n)
    for x, yy, t, o, ha in pts: a.annotate(t, (x, yy), xytext=o, textcoords="offset points", fontsize=7.5, ha=ha, color=INK)
a.set_xlabel("Grade-1 recall (test)"); a.set_ylabel("Accuracy (test)"); a.set_xlim(0, .85); a.set_ylim(.6, .775)
a.grid(color="#ececec", lw=.7); a.set_axisbelow(True); a.tick_params(length=0); a.legend(frameon=False, fontsize=7.5, loc="lower left")
fig.tight_layout(); fig.savefig(H / "fig_grade1.pdf"); plt.close(fig)

# ---- Figure: class activation maps of the final model
from PIL import Image
cy = T["test_y"]; cp = (T["convnext_large_test"].mean(0) + T["efficientnetv2_l_test"].mean(0)) / 2; ch = cp.argmax(1)
cam = (T["convnext_large_cam"] + T["efficientnetv2_l_cam"]) / 2
IMG = H.parent / "data/KneeXrayData/ClsKLData/kneeKL299/test"; PATH = np.array([f"{k}/{i}" for k, i in zip(cy, T["test_id"])])
up = lambda m: np.asarray(Image.fromarray((m / m.max()).astype("float32")).resize((299, 299), Image.BICUBIC)).clip(0, 1)
fig, ax = plt.subplots(3, 5, figsize=(7.2, 4.55))
for k in range(5):
    i = np.where((cy == k) & (ch == k))[0]; i = i[np.argsort(cp[i, k])][len(i) // 2]   # correct image of median confidence
    im = np.asarray(Image.open(IMG / str(PATH[i])).convert("L"))
    n = cam[cy == k]; n = n / np.maximum(n.max((1, 2), keepdims=True), 1e-9)
    mean = np.mean([np.asarray(Image.open(IMG / str(q)).convert("L"), float) for q in PATH[cy == k]], 0)
    for r, (bg, m) in enumerate(((im, None), (im, up(cam[i])), (mean, up(n.mean(0))))):
        a = ax[r, k]; a.imshow(bg, cmap="gray")
        if m is not None: h = a.imshow(m, cmap="inferno", alpha=.5, vmin=0, vmax=1)
        a.set_xticks([]); a.set_yticks([]); [z.set_visible(False) for z in a.spines.values()]
    ax[0, k].set_title(f"KL {k}", fontsize=9)
for r, t in enumerate(("Radiograph", "Activation", "Mean of grade")): ax[r, 0].set_ylabel(t)
fig.subplots_adjust(left=.04, right=.91, top=.94, bottom=.01, wspace=.04, hspace=.04)
cb = fig.colorbar(h, cax=fig.add_axes([.925, .01, .014, .61])); cb.outline.set_visible(False); cb.set_label("Relative activation"); cb.ax.tick_params(length=0)
fig.savefig(H / "fig_cam_ensemble.pdf", dpi=200); plt.close(fig)
