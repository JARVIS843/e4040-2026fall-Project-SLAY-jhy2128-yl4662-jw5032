"""Render C0 study figures from archived CSVs only."""
import json
from csv import DictReader
from compare_history import HERE, OUT, REFERENCE, read, smooth, plt, PercentFormatter, Line2D

SCREEN = HERE / "seed-screen"
ROOT = HERE.parents[1]
COLORS = ["#00785e", "#ad6300", "#8750ae", "#125faa", "#bb442c"]
LABELS = ["Fixed 0.50", "Fixed 0.45", "0.90 → 0.40 reference", "C0 · Seed 7", "Paused C0 · Seed 1"]
LINES = ["--", "-.", "-", "-", "--"]
FILES = [ROOT / "results/cifar110/cifar10-d110-linear-p050/seed-1/metrics.csv",
         ROOT / "results/cifar10-p045/cifar10-d110-linear-p045/seed-1/metrics.csv",
         REFERENCE, SCREEN / "results/metrics.csv", SCREEN / "paused-seed-1.csv"]
RUNS = [read(p) for p in FILES]
assert [len(rows) for rows in RUNS] == [500]*4 + [405]
for rows in RUNS:
    for r in rows:
        r.setdefault("val_accuracy", 100 - float(r["val_error"]))


def style(ax):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=5)
    ax.grid(axis="y", color="#dee6ea")
    ax.set_axisbelow(True)


def history(indices, metrics, end, path):
    fig, axes = plt.subplots(len(metrics), 2, figsize=(12, 3*len(metrics)+.85), sharex="col")
    fig.subplots_adjust(left=.07, right=.98, top=.86, bottom=.11, wspace=.2, hspace=.4)
    fig.legend(handles=[Line2D([], [], color=COLORS[i], lw=2.6, ls=LINES[i], label=LABELS[i])
                        for i in indices], ncol=len(indices), frameon=False, loc="upper center", borderaxespad=1)
    for row, (key, label) in enumerate(metrics):
        for col, start in enumerate((1, 251)):
            ax = axes[row, col]
            style(ax)
            log = key.endswith("loss") and not col
            if log:
                ax.set_yscale("log")
                ax.minorticks_off()
            if key.endswith("accuracy"):
                ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=1 if col else 0))
            ax.set_title(f"{label}   ·   {start}–{end}" + ("   (log)" if log else ""), loc="left")
            for t in (251, 300, 376):
                ax.axvline(t, ls="--" if t == 300 else ":", color="#657688", lw=1)
            for i in indices:
                ys = [float(r[key]) for r in RUNS[i][:end]]
                x = range(start, end+1)
                if len(indices) == 2:
                    ax.plot(x, ys[start-1:], color=COLORS[i], alpha=.18, lw=.9)
                ax.plot(x, list(smooth(ys))[start-1:], color=COLORS[i], ls=LINES[i], lw=2 if i==3 else 1.6)
            ax.set_xlim(start-1, end+1)
            ax.set_xticks([t for t in (1, 100, 200, 251, 300, 350, 376, 450) if start<=t<end
                           and (col or t != 350)] + [end])
            if row==len(metrics)-1:
                ax.set_xlabel("Epoch")
    fig.savefig(path, dpi=155)
    plt.close(fig)


def comparison():
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    fig.subplots_adjust(left=.21, right=.95, bottom=.23, top=.82, wspace=.24)
    with REFERENCE.with_name("comparison.csv").open() as f:
        ref = {r["selection"]: float(r["test_error"]) for r in DictReader(f) if r["budget"]=="500"}
    winner = json.loads((SCREEN / "results/summary.json").read_text())["checkpoints"]
    for j, (ax, title, key) in enumerate(zip(axes, ["Validation-selected test error", "Epoch-500 test error"],
                                            ["accuracy", "last"])):
        style(ax)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color="#e4e9ef")
        ax.set_title(title, loc="left")
        ax.set_xlim(5.1, 6.08)
        ax.set_ylim(3.6, -.6)
        ax.xaxis.set_major_formatter(PercentFormatter(100, 1))
        ax.set_yticks(range(4), LABELS[:4] if j==0 else [""]*4)
        for i, rows in enumerate(RUNS[:4]):
            best = max(rows, key=lambda r:float(r["val_accuracy"]))
            r = rows[-1] if j else best
            value = float(r["test_error"]) if i<2 else ref[key] if i==2 else winner[key]["test"]["error"]
            ax.scatter(value,i,s=85,color=COLORS[i])
            ax.text(value+.04,i,f"{value:.2f}%",va="center",weight="bold",color=COLORS[i])
            print(LABELS[i],key,r["epoch"],value,round(float(r["val_accuracy"]),3),
                  sum(round(float(v["active_blocks"])*352) for v in rows))
    fig.savefig(OUT / "baseline-test.png",dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    plt.rcParams.update({"font.size":11, "axes.titleweight":"bold", "axes.titlesize":12,
                         "text.color":"#19334a", "xtick.color":"#445a6a", "ytick.color":"#445a6a"})
    history(range(4), [("val_accuracy","Validation accuracy"), ("train_loss","Training loss"),
                       ("active_blocks","Active branches per batch")], 500, OUT / "baseline-four.png")
    history([2,3], [("val_loss","Validation loss"), ("train_accuracy","Training accuracy")],
            500, OUT / "baseline-detail.png")
    history([4,3], [("val_accuracy","Validation accuracy"), ("val_loss","Validation loss"),
                    ("train_loss","Training loss")], 405, SCREEN / "matched-seeds.png")
    comparison()
