"""Compare the selected C0 seed's completed epochs with the two archived references."""
import argparse
import json
import time
from statistics import mean
from matplotlib.ticker import MaxNLocator
from compare_history import HERE, REFERENCE, COLORS, read, smooth, plt, Line2D, PercentFormatter


def render():
    out = HERE / "seed-screen"
    seed = json.loads((out / "winner.json").read_text())["seed"]
    live = HERE / f"runs/seed-{seed}/metrics.csv"
    current = read(live if live.exists() else out / f"seed-{seed}.csv")
    end = len(current)
    reference = read(REFERENCE)[:end]
    fixed = read(HERE.parents[1] / "results/cifar110/cifar10-d110-linear-p050/seed-1/metrics.csv")[:end]
    for row in fixed:
        row["val_accuracy"] = 100 - float(row["val_error"])
    if not 251 < end <= min(len(reference), len(fixed)):
        raise ValueError("Expected matching histories beyond epoch 251")
    fig, axes = plt.subplots(4, 2, figsize=(12, 12.4), sharex="col")
    fig.subplots_adjust(left=.08, right=.97, bottom=.107, top=.853, hspace=.42, wspace=.2)
    ink = "#19334a"
    fig.text(.08, .96, "CIFAR-10   /   ResNet-110", fontsize=18, weight="bold", color=ink)
    fig.text(.08, .931, f"Matched histories through epoch {end} of 500", fontsize=12, color=ink)
    labels = (f"C0 seed {seed}", "0.90 → 0.40 reference", "Fixed 0.50")
    colors = (*COLORS, "#00806a")
    styles = ("-", "-", "--")
    fig.legend(handles=[Line2D([], [], color=c, lw=3, ls=style, label=l)
                        for c, l, style in zip(colors, labels, styles)],
               ncol=3, frameon=False, bbox_to_anchor=(.98,.983), loc="upper right", fontsize=11, columnspacing=1.3)
    metrics = [("val_accuracy","Validation accuracy"), ("val_loss","Validation cross-entropy"),
               ("train_accuracy","Training accuracy"), ("train_loss","Training cross-entropy")]
    for j, start in enumerate((1,251)):
        fig.text((.08,.565)[j], .893, f"Epochs {start}–{end}", color=ink, fontsize=13, weight="bold")
        for i,(key,title) in enumerate(metrics):
            ax = axes[i,j]
            values = [[float(row[key]) for row in rows] for rows in (current, reference, fixed) if key in rows[0]]
            acc = key.endswith("accuracy")
            fmt = ".2f" if acc else ".4f"
            ax.set_title(title, loc="left", color=ink, fontsize=11, weight="bold", pad=9)
            for k,(ys,color) in enumerate(zip(values,colors)):
                xs = range(start,end+1)
                avg = list(smooth(ys))[start-1:]
                ax.plot(xs, ys[start-1:], color=color, alpha=.17, lw=1)
                ax.plot(xs, avg, color=color, lw=2, ls=styles[k])
                ax.scatter(end, avg[-1], color=color, s=30, edgecolors="white", zorder=4)
                if j:
                    value = format(mean(ys[-20:]),fmt) + ("%" if acc else "")
                    ax.text(1 - .18*(len(values)-1-k),1.045,value,ha="right",transform=ax.transAxes,
                            color=color,weight="bold",fontsize=10)
                    print(labels[k],key,end-19,end,value)
            if acc:
                ax.yaxis.set_major_formatter(PercentFormatter(100,decimals=1 if j else 0))
            if not acc and j==0:
                ax.set_yscale("log")
                ticks = [.2,.3,.5,1,2] if i==1 else [.01,.03,.1,.3,1,2]
                ax.set_yticks(ticks,[str(t) for t in ticks])
                ax.minorticks_off()
            else:
                ax.yaxis.set_major_locator(MaxNLocator(5))
            for edge in (251,376):
                if start < edge <= end:
                    ax.axvline(edge, color="#778799",ls=":",lw=1.2)
            ax.set_xlim(start-.01*(end-start),end+.015*(end-start))
            ax.set_xticks([x for x in ([1,100,200,251,300,376] if j==0 else [251,300,350,376,425]) if x < end-24] + [end])
            ax.grid(axis="y",color="#dbe4ec",lw=.8)
            ax.spines[["left","right","top"]].set_visible(False)
            ax.spines["bottom"].set_color("#c7d3db")
            ax.tick_params(length=0, pad=5,colors="#465c70")
    fig.text(.08,.041,f"Colored figures show means for epochs {end-19}–{end}.   Faint lines show raw epochs.   Bold lines show trailing 10-epoch means.",color=ink,fontsize=10.5)
    fig.text(.08,.019,"Dotted lines mark learning-rate drops, where smoothing restarts.   Loss uses a log scale on the left and a linear scale on the right.",color=ink,fontsize=10.5)
    fig.text(.08,.061,"Fixed 0.50 recorded training loss and validation error only among these metrics. Validation accuracy equals 100% minus error.",color=ink,fontsize=10.5)
    path = out / "winner-vs-reference.png"
    tmp = path.with_suffix(".tmp")
    fig.savefig(tmp, format="png",dpi=150)
    plt.close(fig)
    tmp.replace(path)
    return end


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--follow", action="store_true", help="Refresh on completed epochs until 500 or ten minutes idle.")
    args = parser.parse_args()
    end = render()
    if not args.follow:
        return
    status = HERE / "runs/screen/status.json"
    last_update = time.monotonic()
    while end < 500 and time.monotonic() - last_update < 600:
        time.sleep(15)
        info = json.loads(status.read_text())
        if (info.get("completed_epoch") or 0) > end:
            end = render()
            last_update = time.monotonic()
        if info["status"] != "training":
            break


if __name__ == "__main__":
    main()
