"""Draw the data figures from the outputs of reproduce_paper.py.

    python scripts/reproduce_paper.py && python scripts/make_figures.py

figures/transition_types.pdf   main paper, Figure 2 (selected LM score vs surface classifier by target)
figures/kl_scaling.pdf         supplement, Figure S1 (broad KL nAUPRC against parameter count)
The overview figure (Figure 1) is a drawn diagram; its numbers come from Tables 3 and 5.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.lines as mlines  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import NullFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES, OUT = ROOT / "results", ROOT / "figures"

PARAMS_M = {  # parameter counts in millions
    "gpt2": 124, "EleutherAI/pythia-410m": 410, "Qwen/Qwen2.5-0.5B": 500, "Qwen/Qwen2.5-0.5B-Instruct": 500,
    "Qwen/Qwen2.5-1.5B": 1500, "Qwen/Qwen2.5-1.5B-Instruct": 1500, "meta-llama/Llama-3.2-1B": 1000,
    "meta-llama/Llama-3.2-1B-Instruct": 1000, "meta-llama/Llama-3.2-3B": 3000,
    "meta-llama/Llama-3.2-3B-Instruct": 3000, "meta-llama/Llama-3.1-8B": 8000,
    "meta-llama/Llama-3.1-8B-Instruct": 8000, "mistralai/Mistral-7B-v0.3": 7000,
    "mistralai/Mistral-7B-Instruct-v0.3": 7000, "allenai/OLMo-2-1124-7B": 7000,
    "allenai/OLMo-2-1124-7B-Instruct": 7000, "google/gemma-3-1b-it": 1000, "google/gemma-3-1b-pt": 1000,
    "Qwen/Qwen3-0.6B-Base": 600, "Qwen/Qwen3-0.6B": 600, "Qwen/Qwen3-1.7B-Base": 1700, "Qwen/Qwen3-1.7B": 1700,
    "Qwen/Qwen3-4B-Base": 4000, "Qwen/Qwen3-4B": 4000, "Qwen/Qwen3-8B-Base": 8000, "Qwen/Qwen3-8B": 8000,
    "Qwen/Qwen3-14B-Base": 14000, "Qwen/Qwen3-14B": 14000, "Qwen/Qwen3-32B": 32000,
}
FAMILIES = {"Qwen3": ("#174a7e", "o"), "Qwen2.5": ("#2c6537", "s"), "Llama3.2": ("#713477", "^"),
            "Llama3.1": ("#b5651d", "h"), "Mistral": ("#8b3f18", "D"), "OLMo-2": ("#555555", "P"),
            "Gemma3": ("#7a2048", "X"), "GPT/Py": ("#202020", "v")}
INSTRUCT = ("Instruct", "-it", "Qwen3-0.6B", "Qwen3-1.7B", "Qwen3-4B", "Qwen3-8B", "Qwen3-14B", "Qwen3-32B")

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Nimbus Sans", "Liberation Sans", "DejaVu Sans"],
                     "font.size": 9.1, "axes.linewidth": 0.7, "pdf.fonttype": 42, "svg.fonttype": "path",
                     "svg.hashsalt": "eventbound",
                     "axes.spines.top": False, "axes.spines.right": False})


def family(name: str) -> str:
    for key, fam in [("Qwen3", "Qwen3"), ("Qwen2.5", "Qwen2.5"), ("Llama-3.2", "Llama3.2"), ("Llama-3.1", "Llama3.1"),
                     ("Mistral", "Mistral"), ("OLMo", "OLMo-2"), ("gemma", "Gemma3")]:
        if key in name:
            return fam
    return "GPT/Py"


def is_instruct(name: str) -> bool:
    short = name.split("/")[-1]
    return any(short.endswith(s) or s in short for s in INSTRUCT) and not short.endswith("Base")


def transition_types():
    t = pd.read_csv(RES / "table5_types_and_controls.csv").set_index("target")
    order = ["expert_transition", "entity_shift", "character_shift", "location_shift", "event_onset"]
    names = ["Broad union", "Entity shift", "Character shift", "Location shift", "Event onset"]
    lm, sf = t.loc[order, "lm"].to_numpy(), t.loc[order, "surface"].to_numpy()
    fig, ax = plt.subplots(figsize=(3.21, 2.35))
    y = range(len(order))
    for vals, off, col, hatch, lab in [(lm, -0.175, "#1B6CA8", "///", "Selected LM"),
                                       (sf, 0.175, "#7B4EA3", "...", "Surface clf.")]:
        bars = ax.barh([i + off for i in y], vals, height=0.35, color=col, edgecolor="#222222", linewidth=0.6,
                       hatch=hatch, label=lab)
        for b in bars:
            if b.get_width() > 0.005:
                ax.text(b.get_width() + 0.003, b.get_y() + b.get_height() / 2, f"{b.get_width():.3f}", va="center")
    ax.axvline(0, color="#555555", linewidth=0.9, linestyle="--")
    ax.set_yticks(list(y), names)
    ax.invert_yaxis()
    ax.set_xlabel("Normalized AUPRC (nAUPRC)")
    ax.set_xlim(-0.01, max(sf.max(), lm.max()) + 0.08)
    ax.xaxis.grid(True, linewidth=0.5, alpha=0.5)
    ax.legend(loc="upper center", bbox_to_anchor=(0.25, 1.18), ncol=2, frameon=False, columnspacing=0.7,
              handlelength=1.5)
    fig.subplots_adjust(left=0.38, right=0.97, top=0.84, bottom=0.19)
    fig.savefig(OUT / "transition_types.pdf")
    fig.savefig(OUT / "transition_types.png", dpi=200)
    fig.savefig(OUT / "transition_types.svg")
    plt.close(fig)


def kl_scaling():
    k = pd.read_csv(RES / "kl_by_model.csv")
    surface = pd.read_csv(RES / "table5_types_and_controls.csv").set_index("target").loc["expert_transition", "surface"]
    k = k[k.model_name.isin(PARAMS_M)]
    fig, ax = plt.subplots(figsize=(3.21, 2.65))
    for name, score in zip(k.model_name, k.expert_transition):
        color, marker = FAMILIES[family(name)]
        ax.scatter(PARAMS_M[name], score, marker=marker, s=42, linewidths=0.8, zorder=3, edgecolors=color,
                   facecolors=color if is_instruct(name) else "white")
    for inst, ls in ((False, "--"), (True, "-")):
        q = sorted((PARAMS_M[n], s) for n, s in zip(k.model_name, k.expert_transition)
                   if family(n) == "Qwen3" and is_instruct(n) == inst)
        ax.plot(*zip(*q), color=FAMILIES["Qwen3"][0], linewidth=0.7, linestyle=ls, zorder=1)
    ax.axhline(surface, color="#444444", linewidth=0.8, linestyle="--", zorder=0)
    ax.set_xscale("log")
    ax.set_xticks([124, 500, 1000, 3000, 8000, 32000], ["124M", "500M", "1B", "3B", "8B", "32B"])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(80, 45000)
    ax.set_ylim(0.10, 0.48)
    ax.set_xlabel("Model parameters")
    ax.set_ylabel("Broad KL nAUPRC")
    ax.yaxis.grid(True, color="#b8b8b8", linestyle=":", linewidth=0.6)
    handles = [mlines.Line2D([], [], marker=m, markersize=5.5, markerfacecolor=c, markeredgecolor=c,
                             linestyle="None", label=f) for f, (c, m) in FAMILIES.items()]
    handles += [mlines.Line2D([], [], marker="o", markersize=5.5, markerfacecolor=fc, markeredgecolor="#222222",
                              linestyle="None", label=lab) for fc, lab in (("white", "Base"), ("#222222", "Instruct"))]
    fig.legend(handles=handles, ncol=3, loc="lower center", frameon=False, columnspacing=0.55, handletextpad=0.25,
               labelspacing=0.25)
    fig.subplots_adjust(left=0.21, right=0.98, top=0.98, bottom=0.42)
    fig.savefig(OUT / "kl_scaling.pdf")
    fig.savefig(OUT / "kl_scaling.png", dpi=200)
    fig.savefig(OUT / "kl_scaling.svg")
    plt.close(fig)
    return len(k)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    transition_types()
    n = kl_scaling()
    print(f"wrote {OUT}/transition_types.pdf and kl_scaling.pdf ({n} checkpoints)")
