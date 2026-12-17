# --------------------------------------------------------------------------
# Figures for the paper (called by run_analysis.py)
# --------------------------------------------------------------------------

import numpy as np
import networkx as nx
import matplotlib
matplotlib.use("Agg") # no display needed (e.g., on a server)
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.cm import ScalarMappable
from matplotlib.colors import PowerNorm
from matplotlib.ticker import NullLocator, MaxNLocator

# Model that is used in all experiments other than the comparison
MAIN_MODEL = "SHAH"

# Names of all methods in the paper (in the order in which they are listed)
NAMES = {
	"RANDOM": "Random",
	"JORDAN": "Jordan",
	"BETWEENNESS": "Betweenness",
	"SME": "SME",
	"MCS": "MCMF",
	"MLP": "MLP (node)",
	"MLPGLOBAL": "MLP (snapshot)",
	"DONG": "GCN (Dong)",
	"SHAH": "GCN (Shah)",
	"IGCN": "IGCN",
	"HADDAD": "GraphSAGE",
}

# Every method has the same color, marker, and line style in all figures. The colors can be told
# apart by colorblind readers, and the markers and line styles also work in black and white.
STYLES = {
	"SHAH": {"color": "#257de0", "marker": "o", "linestyle": "-"},
	"MCS": {"color": "#f47230", "marker": "s", "linestyle": "--"},
	"SME": {"color": "#00b894", "marker": "^", "linestyle": ":"},
	"MLPGLOBAL": {"color": "#8c2d6b", "marker": "D", "linestyle": "-."},
	"BETWEENNESS": {"color": "#555555", "marker": "v", "linestyle": "-"},
	"JORDAN": {"color": "#555555", "marker": "x", "linestyle": "--"},
	"RANDOM": {"color": "#555555", "marker": ".", "linestyle": ":"},
}

# Colors of the node states (0 = susceptible, 1 = infectious, 2 = recovered). They are different
# from the colors of the methods and can also be told apart by colorblind readers.
STATE_COLORS = {0: "#dcdcdc", 1: "#d64550", 2: "#fbc687"}
STATE_NAMES = {0: "Susceptible", 1: "Infectious", 2: "Recovered"}

# Grouping of outbreak sizes: number of groups and minimum number of outbreaks in a group
N_BINS = 11
MIN_OUTBREAKS = 50

plt.rcParams.update({
	# This font is part of matplotlib, i.e., the figures look the same on every machine.
	"font.family": "DejaVu Sans",
	"mathtext.fontset": "dejavusans",
	"font.size": 9,
	"axes.labelsize": 10,
	"axes.titlesize": 10,
	"legend.fontsize": 8,
	"legend.frameon": False,
	"axes.spines.top": False,
	"axes.spines.right": False,
	"axes.linewidth": 0.6,
	"xtick.major.width": 0.6,
	"ytick.major.width": 0.6,
	"lines.linewidth": 1.3,
	"lines.markersize": 4.5,
	"axes.grid": True,
	"axes.grid.axis": "y",
	"axes.axisbelow": True,
	"grid.color": "#e5e5e5",
	"grid.linewidth": 0.5,
	"savefig.bbox": "tight",
	# Embed the fonts as TrueType, since ACM does not accept Type 3 fonts.
	"pdf.fonttype": 42,
})

def network_name(network):
	return {"highschool2013": "Highschool"}.get(network, network.capitalize())

def save(fig, out, network, name):
	fig.savefig(f"{out}/{network_name(network).upper()}_{name}.pdf")
	plt.close(fig)

def plot_line(ax, x, stats, method, **kwargs):
	# stats: list with (mean, half width of the confidence interval) for every x
	mean, half_width = np.array(stats, dtype=float).T
	ax.errorbar(x, mean, yerr=np.nan_to_num(half_width), label=NAMES[method], capsize=2, elinewidth=0.8, **{**STYLES[method], **kwargs})

# =========================================================
# COMPARISON ----------------------------------------------
# =========================================================

def plot_outbreak_size(network, out, runs, interval):
	# Top-5 accuracy by outbreak size (first averaged per seed) and number of outbreaks
	runs = [r for r in runs if r["experiment"] == "comparison"]
	if not any(r["model"] == MAIN_MODEL for r in runs):
		return
	sizes = {r["seed"]: r["sizes"] for r in runs}
	all_sizes = np.concatenate(list(sizes.values()))
	edges = np.unique(np.linspace(0, all_sizes.max(), N_BINS + 1).round().astype(int))
	labels = [str(b) if b == a + 1 else f"{a + 1}–{b}" for a, b in zip(edges[:-1], edges[1:])]
	counts = np.histogram(all_sizes, bins=edges + 0.5)[0]
	x = np.arange(len(labels))

	fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.5, 4.6), sharex=True, gridspec_kw={"height_ratios": [3.2, 1], "hspace": 0.12})
	for i, method in enumerate(["RANDOM", "JORDAN", "BETWEENNESS", "SME", "MLPGLOBAL", "MCS", "SHAH"]):
		top5 = {r["seed"]: r["top5"][method] for r in runs if method in r["top5"]}
		if not top5:
			continue
		stats = []
		for a, b, count in zip(edges[:-1], edges[1:], counts):
			values = [top5[s][(sizes[s] > a) & (sizes[s] <= b)] for s in top5]
			values = [v.mean() for v in values if len(v) > 0]
			stats.append(interval(values) if count >= MIN_OUTBREAKS and values else (np.nan, np.nan))
		main = method == MAIN_MODEL
		# Small horizontal shifts, so that the confidence intervals do not overlap.
		plot_line(ax1, x + 0.08 * (i - 3), stats, method, linewidth=2 if main else 1.1, zorder=4 if main else 3)
	ax1.set_ylim(0, 1.03)
	ax1.set_ylabel("Top-5 accuracy")
	handles, names = ax1.get_legend_handles_labels()
	ax1.legend(handles[::-1], names[::-1], loc="upper right", ncol=2)
	ax2.bar(x, 100 * counts / counts.sum(), color="#b5b5b5", width=0.8)
	ax2.set_ylabel("Outbreaks (%)")
	ax2.set_xticks(x, labels, rotation=45 if len(labels) > 6 and edges[-1] > 99 else 0)
	ax2.set_xlabel("Number of infected nodes")
	fig.align_ylabels()
	save(fig, out, network, "OS")

def plot_differences(network, out, tests):
	# Paired differences between the models with 95% confidence intervals. The pairs are grouped
	# by model, starting with the main model. Every pair is only shown once. In all panels, values
	# to the right of 0 mean that the model in the title of the group is better.
	metrics = [("top5", "Top-5 accuracy", 1), ("reciprocal_rank", "Reciprocal rank", 1), ("error_distance", "Error distance", -1), ("log_score", "Log score", -1)]
	# (metric, a, b) -> mean difference a - b, confidence limits, and corrected p-value
	pairs = {}
	for metric, a, b, _, mean, low, high, _, p_holm in tests:
		pairs[metric, a, b] = (mean, low, high, p_holm)
		pairs[metric, b, a] = (-mean, -high, -low, p_holm)
	models = [MAIN_MODEL] + [m for m in ("DONG", "IGCN", "HADDAD") if m != MAIN_MODEL]
	rows, headers, y = [], [], 0
	for i, model in enumerate(models):
		others = [o for o in models[i+1:] + ["MLPGLOBAL", "MCS"] if ("top5", model, o) in pairs]
		if others:
			headers.append((y, model))
			rows += [(y + 1 + j, model, o) for j, o in enumerate(others)]
			y += len(others) + 1.6
	if not rows:
		return

	fig, axes = plt.subplots(1, len(metrics), figsize=(10, 0.23 * y + 0.9), sharey=True)
	for ax, (metric, title, direction) in zip(axes, metrics):
		values = [(y, o, *pairs[metric, m, o]) for y, m, o in rows]
		# The differences to MCMF can be so large that all others are no longer visible. In this
		# case, they are shown as arrows with the value of the difference.
		limits = [x for _, _, _, low, high, _ in values for x in (low, high, 0)]
		inner = [x for _, o, _, low, high, _ in values if o != "MCS" for x in (low, high, 0)]
		clip = len(inner) > 0 and np.ptp(inner) < 0.25 * np.ptp(limits)
		limits = inner if clip else limits
		margin = 0.08 * np.ptp(limits)
		left, right = min(limits) - margin, max(limits) + margin
		if clip:
			# Space for the arrows on the side of the better values
			left, right = (left, right + 4 * margin) if direction == 1 else (left - 4 * margin, right)
		for y, _, mean, low, high, p_holm in values:
			significant = p_holm < 0.05
			color = "#222222" if significant else "#9a9a9a"
			if clip and not left < mean < right:
				edge = right if mean > right else left
				inside = -1 if mean > right else 1
				ax.annotate("", xy=(edge, y), xytext=(edge + inside * 1.6 * margin, y), arrowprops={"arrowstyle": "->", "color": color, "linewidth": 1.2, "shrinkA": 0, "shrinkB": 0})
				ax.text(edge + inside * 1.9 * margin, y, f"{mean:.1f}".replace("-", "\u2212"), va="center", ha="right" if inside * direction == -1 else "left", fontsize=8, color=color)
			else:
				ax.plot([low, high], [y, y], color=color, linewidth=1.4, solid_capstyle="butt")
				ax.plot(mean, y, "o", color=color, markerfacecolor=color if significant else "white", markersize=5)
		ax.set_xlim((left, right) if direction == 1 else (right, left))
		ax.axvline(0, color="black", linewidth=0.7, zorder=1)
		ax.set_title(title, pad=8)
		ax.set_xlabel("Difference")
		ax.xaxis.set_major_locator(MaxNLocator(4))
		ax.tick_params(axis="y", length=0)
		ax.spines["left"].set_visible(False)
		ax.grid(True, axis="x")
		ax.grid(False, axis="y")
	axes[0].set_yticks([y for y, _, _ in rows], [f"vs. {NAMES[o]}" for _, _, o in rows])
	axes[0].set_ylim(rows[-1][0] + 0.7, -0.6)
	for y, model in headers:
		axes[0].text(-0.03, y, NAMES[model], transform=axes[0].get_yaxis_transform(), ha="right", va="center", fontweight="bold")
	handles = [Line2D([], [], color="#222222", marker="o", label="Significant (Holm-corrected, 5% level)"),
		Line2D([], [], color="#9a9a9a", marker="o", markerfacecolor="white", label="Not significant")]
	fig.tight_layout()
	fig.legend(handles=handles, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.0))
	fig.text(0.5, 1.0, "Values to the right of 0: the model in bold is better", ha="center", va="bottom", fontsize=9, color="#444444")
	save(fig, out, network, "differences")

# =========================================================
# EXAMPLE -------------------------------------------------
# =========================================================

def plot_example(network, out, example):
	# One test outbreak: the first panel shows the node states and all others the probabilities
	# that the methods assign to the nodes. The true source has a black border in all panels.
	states, source, probs = example["states"], example["source"], example["probs"]
	n_nodes = len(states)
	large = n_nodes > 100
	G = nx.Graph()
	G.add_nodes_from(range(n_nodes))
	G.add_edges_from(example["edges"].tolist())
	pos = nx.kamada_kawai_layout(G) if nx.is_connected(G) else nx.spring_layout(G, seed=1)
	size = 18 if large else 85
	# Dense networks need thinner edges.
	width = float(np.clip(60 / G.number_of_edges(), 0.08, 0.6))

	def draw(ax, nodes, colors, sizes):
		nx.draw_networkx_nodes(G, pos, ax=ax, nodelist=nodes, node_color=colors, node_size=sizes, edgecolors="#7a7a7a", linewidths=0.3)

	# Same colors for all methods. Because of the square root, small probabilities can also be
	# told apart.
	norm = PowerNorm(0.5, vmin=0, vmax=max(p.max() for p in probs.values()))
	cmap = plt.get_cmap("YlGnBu")
	infected = [n for n in range(n_nodes) if states[n] != 0]
	susceptible = [n for n in range(n_nodes) if states[n] == 0]

	fig, axes = plt.subplots(2, 3, figsize=(10, 6.6))
	panels = [axes[0, 1], axes[0, 2], axes[1, 1], axes[1, 2]]
	for ax in [axes[0, 0], *panels[:len(probs)]]:
		nx.draw_networkx_edges(G, pos, ax=ax, edge_color="#b0b0b0", width=width)
	draw(axes[0, 0], list(G), [STATE_COLORS[s] for s in states], size)
	draw(axes[0, 0], [source], [STATE_COLORS[states[source]]], 1.5 * size)
	axes[0, 0].set_title("Observed outbreak", fontweight="bold")
	for ax, (method, p) in zip(panels, probs.items()):
		# Nodes that are not infected cannot be the source.
		draw(ax, susceptible, "white", 0.35 * size)
		# Nodes with high probabilities are drawn on top.
		order = sorted(infected, key=lambda n: p[n])
		draw(ax, order, cmap(norm(p[order])), size)
		draw(ax, [source], [cmap(norm(p[source]))], 1.5 * size)
		ax.set_title(NAMES[method], fontweight="bold")
		rank = 1 + int((p > p[source]).sum())
		value = f"{p[source]:.3f}" if p[source] >= 0.001 else "< 0.001"
		ax.text(0.5, -0.01, f"True source: rank {rank} of {len(infected)} (probability {value})", transform=ax.transAxes, ha="center", va="top", fontsize=8.5)
	for ax in axes.flat:
		ax.axis("off")
		ax.margins(0.04)
		# Black border around the true source
		if ax.collections:
			ax.scatter(*pos[source], s=1.5 * size, facecolor="none", edgecolor="black", linewidth=2, zorder=5)

	# Legend and color scale in the remaining panel
	legend = axes[1, 0]
	handles = [Line2D([], [], marker="o", linestyle="", markersize=8, markerfacecolor=STATE_COLORS[s], markeredgecolor="#7a7a7a", markeredgewidth=0.3, label=STATE_NAMES[s]) for s in STATE_COLORS]
	handles.append(Line2D([], [], marker="o", linestyle="", markersize=9, markerfacecolor="white", markeredgecolor="black", markeredgewidth=2, label="True source"))
	legend.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.98), fontsize=9, labelspacing=0.7)
	fig.tight_layout()
	scale = fig.colorbar(ScalarMappable(norm, cmap), cax=legend.inset_axes([0.12, 0.3, 0.76, 0.055]), orientation="horizontal")
	scale.set_label("Predicted probability of being the source")
	# Round values that are far enough apart on the (square root) scale
	ticks = [0]
	for value in (0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1):
		if value <= norm.vmax and norm(value) - norm(ticks[-1]) > 0.15:
			ticks.append(value)
	scale.set_ticks(ticks, labels=[str(value) for value in ticks])
	scale.ax.minorticks_off()
	scale.outline.set_linewidth(0.5)
	save(fig, out, network, "example")

# =========================================================
# ABLATION ------------------------------------------------
# =========================================================

def plot_ablation(network, out, results, test):
	# Paired differences in top-5 accuracy to the standard setting. All settings were evaluated
	# on the same outbreaks, so differences are more precise than the accuracies themselves.
	reference = results.get(("ablation", "standard"), {}).get(MAIN_MODEL, {})
	if not reference:
		return
	def difference(setting):
		runs = results.get(("ablation", setting), {}).get(MAIN_MODEL, {})
		seeds = sorted(set(runs) & set(reference))
		if not seeds:
			return np.nan, np.nan
		if len(seeds) == 1:
			return runs[seeds[0]]["top5"] - reference[seeds[0]]["top5"], np.nan
		return test([runs[s]["top5"] for s in seeds], [reference[s]["top5"] for s in seeds])[:2]

	# Title, settings (None = standard setting), and labels of every panel
	panels = [
		("Number of layers", ["layers_2", "layers_4", None, "layers_6", "layers_8", "layers_10"], ["2", "4", "5", "6", "8", "10"]),
		("Dropout rate", ["dropout_0.0", None, "dropout_0.2", "dropout_0.3"], ["0.0", "0.1", "0.2", "0.3"]),
		("Hidden units", [None, "hidden_32", "hidden_64", "hidden_128", "hidden_256"], ["16", "32", "64", "128", "256"]),
		("Activation function", ["activation_relu", None, "activation_prelu"], ["ReLU", "LeakyReLU", "PReLU"]),
		("Architecture", ["no_batchnorm", None, "no_skip"], ["No batch\nnorm", "Standard", "No skip\nconnections"]),
	]
	fig, axes = plt.subplots(1, 5, figsize=(12.5, 2.8), width_ratios=[6, 4, 5, 5, 5])
	color = STYLES[MAIN_MODEL]["color"]
	limits = []
	for ax, (title, settings, labels) in zip(axes, panels):
		x = np.arange(len(settings))
		mean, half_width = np.array([(0, 0) if s is None else difference(s) for s in settings], dtype=float).T
		half_width = np.nan_to_num(half_width)
		others = np.array([s is not None for s in settings])
		ax.axhline(0, color="black", linewidth=0.6)
		ax.errorbar(x[others], mean[others], yerr=half_width[others], fmt="o", color=color, capsize=2, elinewidth=0.9)
		ax.plot(x[~others], [0], "o", color="black", markerfacecolor="white")
		ax.set_xticks(x, labels, fontsize=8 if title in ("Activation function", "Architecture") else 9)
		ax.set_xlim(-0.5, len(x) - 0.5)
		ax.set_xlabel(title)
		limits.append((np.nanmin(mean - half_width), np.nanmax(mean + half_width)))
	# Same axis for all panels except the last one, where the differences can be much larger.
	low, high = min(l for l, _ in limits[:4]), max(h for _, h in limits[:4])
	margin = 0.08 * max(high - low, 1e-3)
	for i, ax in enumerate(axes[:4]):
		ax.set_ylim(low - margin, high + margin)
		if i > 0:
			ax.tick_params(labelleft=False)
	axes[0].set_ylabel("Difference in\ntop-5 accuracy")
	fig.tight_layout()
	save(fig, out, network, "ablation_grid")

# =========================================================
# OTHER EXPERIMENTS ---------------------------------------
# =========================================================

def plot_detectability(network, out, runs, interval):
	# Top-5 accuracy and average outbreak composition for different durations T
	runs = [r for r in runs if r["model"] == MAIN_MODEL]
	detectability = [r for r in runs if r["experiment"] == "detectability"]
	if not detectability:
		return
	seeds = {r["seed"] for r in detectability}
	standard = [r for r in runs if r["experiment"] == "comparison" and r["seed"] in seeds]
	groups = {}
	for r in detectability + standard:
		groups.setdefault(r["T"], []).append(r)
	durations = sorted(groups)
	x = np.array(durations)

	fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(4.2, 4.2), sharex=True, gridspec_kw={"height_ratios": [2, 1], "hspace": 0.12})
	for method in ["RANDOM", "SME", "MCS", MAIN_MODEL]:
		points = [(T, interval([r["metrics"][method]["top5"] for r in groups[T]])) for T in durations if method in groups[T][0]["metrics"]]
		if points:
			plot_line(ax1, [T for T, _ in points], [v for _, v in points], method)
	ax1.set_ylim(0, 1.03)
	ax1.set_ylabel("Top-5 accuracy")
	handles, names = ax1.get_legend_handles_labels()
	ax1.legend(handles[::-1], names[::-1], loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, columnspacing=1.0, handlelength=1.8)

	# Average share of infectious and recovered nodes
	width = 0.8 * np.diff(x).min() if len(x) > 1 else 0.1
	infectious = np.array([np.mean([r["infectious"] for r in groups[T]]) for T in durations])
	recovered = np.array([np.mean([r["recovered"] for r in groups[T]]) for T in durations])
	ax2.bar(x, infectious, width=width, color=STATE_COLORS[1], label=STATE_NAMES[1])
	ax2.bar(x, recovered, width=width, bottom=infectious, color=STATE_COLORS[2], label=STATE_NAMES[2])
	ax2.set_ylim(0, 1)
	ax2.set_ylabel("Share of nodes")
	ax2.set_xlabel("Duration $T$")
	ax2.legend(loc="upper left", ncol=2, columnspacing=1.0, handlelength=1.2)
	# The vertical line marks the standard value of T.
	if standard:
		for ax in (ax1, ax2):
			ax.axvline(standard[0]["T"], color="black", linewidth=0.8, linestyle=":", zorder=1)
	fig.align_ylabels()
	save(fig, out, network, "detectability")

def plot_settings(network, out, results, interval, experiment, name, xlabel, positions, labels=None, log=False):
	# Top-5 accuracy of the main model, MCMF, and SME for different settings of an experiment
	# positions: dict with the position on the x-axis for every setting
	if not any(e == experiment and s != "standard" for e, s in results):
		return
	fig, ax = plt.subplots(figsize=(4, 3))
	for method in [MAIN_MODEL, "MCS", "SME"]:
		points = [(x, interval([r["top5"] for r in results[(experiment, s)][method].values()])) for s, x in positions.items() if method in results.get((experiment, s), {})]
		if points:
			plot_line(ax, [x for x, _ in points], [v for _, v in points], method)
	if log:
		ax.set_xscale("log")
	ax.set_xticks(list(positions.values()), labels or [f"{x:,}" if log else str(x) for x in positions.values()])
	ax.xaxis.set_minor_locator(NullLocator())
	if log:
		ax.tick_params(axis="x", rotation=25)
	if labels:
		ax.set_xlim(-0.5, len(labels) - 0.5)
	ax.set_xlabel(xlabel)
	ax.set_ylabel("Top-5 accuracy")
	ax.yaxis.set_major_locator(MaxNLocator(5))
	ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, columnspacing=1.2)
	save(fig, out, network, name)

# =========================================================
# ACROSS NETWORKS -----------------------------------------
# =========================================================

def plot_ranks(out, rows, models):
	# Average rank of every model (1 = best) for every metric. Models whose ranks differ by less
	# than the critical difference (bar at the top) are not significantly different.
	# rows: lists with metric, number of networks, p-value, critical difference, and ranks
	titles = {"top5": "Top-5 accuracy", "top5_nontrivial": "Top-5 accuracy (nontrivial)", "error_distance": "Error distance",
		"reciprocal_rank": "Reciprocal rank", "resistance": "Resistance", "log_score": "Log score"}
	styles = {"DONG": ("#333333", "v"), "SHAH": (STYLES["SHAH"]["color"], "o"), "IGCN": ("#d9a800", "s"), "HADDAD": ("#ee7fac", "^")}
	fig, ax = plt.subplots(figsize=(6, 0.45 * len(rows) + 1.3))
	for i, model in enumerate(models):
		color, marker = styles[model]
		# Small vertical shifts, so that models with the same rank remain visible.
		y = np.arange(len(rows)) + 0.14 * (i - (len(models) - 1) / 2)
		ax.plot([r[4 + i] for r in rows], y, marker, color=color, markersize=6, label=NAMES[model])
	critical_difference = rows[0][3]
	ax.plot([1, 1 + critical_difference], [-0.75, -0.75], color="black", marker="|", linewidth=1)
	ax.text(1 + critical_difference + 0.06, -0.75, f"Critical difference ({critical_difference:.2f})", va="center", fontsize=9)
	ax.set_yticks(range(len(rows)), [f"{titles[r[0]]} ($p$ = {r[2]:.3f})" for r in rows])
	ax.set_ylim(len(rows) - 0.5, -1.1)
	ax.set_xlim(0.85, max(len(models) + 0.15, 1 + critical_difference + 0.15))
	ax.set_xticks(range(1, len(models) + 1))
	ax.set_xlabel(f"Average rank over {rows[0][1]} networks (1 = best)")
	ax.grid(True, axis="x")
	ax.grid(False, axis="y")
	ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(models), columnspacing=1.2, handletextpad=0.2)
	fig.savefig(out + "/ranks.pdf")
	plt.close(fig)

# =========================================================
# ALL FIGURES OF ONE NETWORK ------------------------------
# =========================================================

def plot_all(network, out, runs, results, tests, example, interval, test):
	# Figures for experiments without results are skipped.
	# interval: function for confidence intervals, test: function for paired t-tests
	plot_outbreak_size(network, out, runs, interval)
	plot_differences(network, out, tests)
	if example is not None:
		plot_example(network, out, example)
	plot_ablation(network, out, results, test)
	plot_detectability(network, out, runs, interval)
	plot_settings(network, out, results, interval, "scaling", "scaling", "Number of simulations per node",
		{"sims_50": 50, "standard": 500, "sims_5000": 5000, "sims_10000": 10000}, log=True)
	plot_settings(network, out, results, interval, "sampled_T", "sampled_T", "Duration during training",
		{"standard": 0, "sampled_T": 1}, labels=["Fixed $T$", "Sampled $T$"])
	plot_settings(network, out, results, interval, "sigma", "sigma", r"$\sigma$",
		{"standard": 0.0, "sigma_0.25": 0.25, "sigma_0.5": 0.5, "sigma_0.75": 0.75})
