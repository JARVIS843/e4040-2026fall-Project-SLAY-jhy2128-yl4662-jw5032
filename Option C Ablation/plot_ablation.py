"""Regenerate the post-300 charts and measurements from the published run archives."""
import csv
import json
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter

HERE = Path(__file__).resolve().parent
OUT = HERE / "analysis"
COLORS = ["#364d64", "#c55818", "#057b70", "#7455ae", "#116db7", "#b63869"]
LABELS = ["C0   Baseline", "C1   Plateau", "C2   Cosine", "C3   Plateau + cosine",
          "C4   Distillation", "C5   All three"]
METRICS = {"val_accuracy":"Validation accuracy", "val_loss":"Validation cross-entropy",
           "train_loss":"Training cross-entropy", "val_ece_pct":"Validation calibration error"}


def load(i):
    root = next(HERE.glob(f"C{i} - *"))
    folder = (root / "seed-screen" if i == 0 else root) / "results"
    with (folder / "metrics.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert [int(r["epoch"]) for r in rows] == list(range(1,501))
    return rows, json.loads((folder / "summary.json").read_text())["checkpoints"]


def style(ax):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=6)
    ax.grid(axis="y", color="#dbe3ea")
    ax.set_axisbelow(True)


def overview(runs):
    fig, axes = plt.subplots(1, 3, figsize=(12,4.6))
    fig.subplots_adjust(left=.19, right=.955, bottom=.15, top=.77, wspace=.32)
    for j,(ax,title) in enumerate(zip(axes, ["Selected test error", "Epoch-500 test error","Training minutes"])):
        style(ax)
        ax.set_title(title, loc="left", pad=14)
        ax.set_yticks(range(6), LABELS if j==0 else [""]*6)
        ax.set_ylim(5.5,-.5)
        ax.set_xlim([(5.24,5.56),(5.15,5.47),(45,92)][j])
        if j!=2:
            ax.xaxis.set_major_formatter(PercentFormatter(100,1))
        for i,(rows,ck) in enumerate(runs):
            if j==2:
                val = sum(float(r["training_seconds"]) for r in rows[300:])/60
                label = f"{val:.1f}"
            else:
                val = ck[("accuracy","last")[j]]["test"]["error"]
                label = f"{val:.2f}%"
            if i==0:
                ax.axvline(val, color="#7d8c9b", ls=":", lw=1.25)
            ax.scatter(val, i, s=80, c=COLORS[i])
            ax.annotate(label, (val,i), xytext=(9,0), textcoords="offset points",
                        va="center", color=COLORS[i], weight="bold")
    fig.text(.028,.923,"Seed 7    /    Test errors and training cost after the shared checkpoint",weight="bold",size=15)
    fig.savefig(OUT / "overview.png",dpi=160)
    plt.close(fig)


def curves(runs, ids):
    fig, axes = plt.subplots(2,2,figsize=(12,6.3),sharex=True)
    fig.subplots_adjust(left=.08, right=.97, bottom=.12, top=.835, hspace=.38, wspace=.20)
    for ax,(key,title) in zip(axes.flat,METRICS.items()):
        style(ax)
        ax.set_title(title,loc="left",pad=10)
        ax.axvspan(351,400,color="#ecf1f6",zorder=-1)
        ax.axvline(376,ls=":",color="#65798d")
        ax.set_xlim(300,501)
        ax.set_xticks([301,350,376,400,450,500])
        if key in ("val_accuracy","val_ece_pct"):
            ax.yaxis.set_major_formatter(PercentFormatter(100,1))
        for j,i in enumerate(ids):
            values = [float(r[key]) for r in runs[i][0][300:]]
            line = [mean(values[t-10:t]) for t in range(10,201)]
            ax.plot(range(310,501),line,label=LABELS[i],color=COLORS[i],
                    lw=2.3 if i==ids[-1] else 1.7,ls=["--","-.",":","-"][j] if i!=ids[-1] else "-")
    for ax in axes[1]:
        ax.set_xlabel("Epoch")
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="upper center",ncol=len(ids),
               frameon=False, borderaxespad=1.25)
    fig.savefig(OUT / f"C{ids[-1]}-comparison.png",dpi=150)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size":11,"axes.titlesize":12,"axes.titleweight":"bold",
                         "text.color":"#18344a","xtick.color":"#375367","ytick.color":"#375367"})
    runs = [load(i) for i in range(6)]
    overview(runs)
    for ids in [[0,1],[0,2],[0,1,2,3],[0,4],[0,3,4,5]]:
        curves(runs,ids)
    with (OUT/"windows.csv").open("w", newline="") as f:
        writer = csv.writer(f,lineterminator="\n")
        writer.writerow(["case","first_epoch","last_epoch",*METRICS,"train_minutes","student_branches"])
        for i,(rows,_) in enumerate(runs):
            for a,b in [(301,350),(351,375),(376,400),(401,450),(461,500),(301,500)]:
                w=rows[a-1:b]
                writer.writerow([f"C{i}",a,b,*[round(mean(float(r[k]) for r in w),7) for k in METRICS],
                                 round(sum(float(r["training_seconds"]) for r in w)/60,4),
                                 sum(int(r["block_executions"]) for r in w)])


if __name__ == "__main__":
    main()
