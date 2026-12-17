# --------------------------------------------------------------------------
# Statistical analysis, tables, and figures for the results of run_all.sh
# --------------------------------------------------------------------------
#
# Usage: python3 -m sourcedet.run_analysis karate
#        python3 -m sourcedet.run_analysis karate iceland dolphin
#
# Writes the following files to data/<NETWORK>/analysis/:
# * summary.csv: mean and 95% confidence interval over seeds for every experiment,
#   setting, method, and metric
# * tests.csv: paired t-tests between the models of the comparison
# * differences.csv: paired differences to the standard setting for the other experiments
# * table_comparison.tex and table_runtimes.tex: tables for the paper
# * figures (PDF), see figures.py
#
# With several networks, it also compares the GNNs across networks (Friedman test) and
# writes the results and a table with all networks to data/across_networks/.
#
# All metrics are first averaged over the test outbreaks of one seed. This gives one value
# per seed, and these values are then used for the confidence intervals and tests.
# All methods with the same seed were trained and tested on the same outbreaks.

import os
import csv
import glob
import yaml
import argparse
import numpy as np
from multiprocessing import Pool
from scipy.stats import t as t_dist, friedmanchisquare, rankdata, studentized_range
from scipy.sparse import csr_array
from scipy.sparse.csgraph import shortest_path
from scipy.special import logsumexp
import torch

from .model import ResistanceLoss
from . import figures
from .figures import NAMES, MAIN_MODEL

# Columns in the result files of the benchmarks that do not give a probability distribution.
FILE_METRICS = ["top1", "top3", "top5", "error_distance", "reciprocal_rank"]
# Outbreaks with at most this many infected nodes are trivial for the top-5 accuracy.
TRIVIAL = 5
# Level of the credible sets.
LEVEL = 0.9

# Models and benchmarks in the comparison
GNNS = ["DONG", "SHAH", "IGCN", "HADDAD"]
REFERENCES = ["MLPGLOBAL", "MCS"]
# Values that describe the training and the run times (no tests for them)
NO_TESTS = ["best_valid_loss", "best_epoch", "training_time", "batch_time", "simulation_time", "inference_time", "setup_time"]
# Columns of the LaTeX table: metric, title, and whether higher (1) or lower (-1) values are
# better. The best value is not highlighted for the size of the credible set (0), since a small
# set is only good if it also contains the true source often enough.
TABLE_METRICS = [("top5", r"Top-5 acc. $\uparrow$", 1), ("top5_nontrivial", r"Top-5 acc. (nontriv.) $\uparrow$", 1), ("error_distance", r"Error dist. $\downarrow$", -1),
	("reciprocal_rank", r"Recipr. rank $\uparrow$", 1), ("credible_set_size", "Cred. set size", 0), ("resistance", r"Resistance $\downarrow$", -1), ("log_score", r"Log score $\downarrow$", -1)]

# =========================================================
# METRICS -------------------------------------------------
# =========================================================

def load_network(dirname, n_nodes):
	# Shortest path lengths and resistance distances between all nodes.
	edges = np.loadtxt(dirname + "/graph.csv", dtype=np.int64, usecols=(0, 1), ndmin=2)
	adj = np.zeros((n_nodes, n_nodes))
	adj[edges[:, 0], edges[:, 1]] = adj[edges[:, 1], edges[:, 0]] = 1
	distances = shortest_path(csr_array(adj), unweighted=True)
	resistance = ResistanceLoss(torch.from_numpy(adj)).resistance.double().numpy()
	return distances, resistance

def compute_metrics(scores, states, labels, distances, resistance, mask=True):
	# scores: (n_outbreaks, n_nodes), log-probabilities (not necessarily normalized)
	# states: (n_outbreaks, n_nodes), node states of the test outbreaks
	# labels: (n_outbreaks,), true sources
	# ======================================================
	rows = np.arange(len(labels))
	infected = states != 0

	# Susceptible nodes cannot be the source. We rule them out for all methods.
	if mask:
		scores = np.where(infected, scores, -np.inf)
	# Normalize so that the probabilities sum up to 1.
	logprobs = scores - logsumexp(scores, axis=1, keepdims=True)
	probs = np.exp(logprobs)

	# Number of nodes with a better score than the true source and number of nodes with
	# the same score (incl. the true source itself).
	true_score = scores[rows, labels][:, None]
	better = (scores > true_score).sum(axis=1)
	tied = (scores == true_score).sum(axis=1)

	# Probability that the true source is among the first k nodes if ties are broken randomly.
	in_top = lambda k: np.clip((k - better) / tied, 0, 1)

	res = {"top1": in_top(1), "top3": in_top(3), "top5": in_top(5)}
	# Average distance between the true source and the node(s) with the best score.
	best = scores == scores.max(axis=1, keepdims=True)
	# (nodes in other components of the graph have an infinite distance)
	res["error_distance"] = np.where(best, distances[labels], 0).sum(axis=1) / best.sum(axis=1)
	# Reciprocal of the average rank of all tied nodes.
	res["reciprocal_rank"] = 1 / (better + (tied + 1) / 2)
	# Size of the smallest set of nodes whose probabilities sum up to at least 90%. The small
	# constant makes sure that rounding errors do not lead to a larger set.
	cumulative = np.cumsum(-np.sort(-probs, axis=1), axis=1)
	res["credible_set_size"] = (cumulative >= LEVEL - 1e-9).argmax(axis=1) + 1
	# Share of outbreaks for which this set contains the true source (should be at least 90%).
	res["coverage"] = in_top(res["credible_set_size"])
	# Scoring rules (lower is better).
	res["brier"] = (probs ** 2).sum(axis=1) - 2 * probs[rows, labels] + 1
	expected = probs @ resistance
	res["resistance"] = expected[rows, labels] - 0.5 * (expected * probs).sum(axis=1)
	res["log_score"] = -logprobs[rows, labels]
	return res

def read_times(path):
	# Returns a dict with all values in a file with run times, e.g., {"Average (GNN)": 0.1}.
	# For the training, the first value is the time per simulation and the second the time per batch.
	times = {}
	with open(path) as f:
		for line in f:
			key, value = line.split(":", 1)
			key = "Batch" if key in times else key
			times[key] = float(value.split(",")[0])
	return times

def load_run(dirname):
	# Returns all results of one directory: average metrics for every method ("metrics"), the
	# top-5 accuracy for every single outbreak ("top5"), and the outbreak sizes ("sizes").
	with open(dirname + "/config.yaml") as f:
		config = yaml.safe_load(f)
	with open(dirname + "/inference/settings.yaml") as f:
		settings = yaml.safe_load(f)
	n_nodes = config["GRAPH_SIZE"]
	network = load_network(dirname, n_nodes)
	states = np.fromfile(dirname + "/inference/states.bin", dtype=np.int8).reshape(-1, n_nodes)
	labels = np.fromfile(dirname + "/inference/labels.bin", dtype=np.int32)
	sizes = (states != 0).sum(axis=1)
	nontrivial = sizes > TRIVIAL
	train_times = read_times(dirname + "/times.txt")
	test_times = read_times(dirname + "/inference/times.txt")

	run = {"dirname": dirname, "model": config["MODEL"], "seed": config["SEED"], "test_seed": settings["TEST_SEED"],
		"T": config["T"], "sizes": sizes, "infectious": float((states == 1).mean()), "recovered": float((states == 2).mean()),
		"metrics": {}, "top5": {}}
	for method in settings["METHODS"]:
		with open(f"{dirname}/inference/results_{method}.txt") as f:
			lines = f.readlines()
		if method in ("GNN", "SME", "MCS"):
			# Every second line contains the scores of all nodes.
			scores = np.array([np.array(line.split(","), dtype=np.float64) for line in lines[::2]])
			res = compute_metrics(scores, states, labels, *network)
		else:
			values = np.array([line.split(",") for line in lines], dtype=np.float64)
			res = dict(zip(FILE_METRICS, values.T))
		if len(res["top5"]) != len(labels):
			raise ValueError(f"Incomplete results for {method} in {dirname}")
		name = config["MODEL"] if method == "GNN" else method
		run["top5"][name] = res["top5"]
		# Top-5 accuracy without trivial outbreaks.
		res["top5_nontrivial"] = res["top5"][nontrivial] if nontrivial.any() else np.array([np.nan])
		run["metrics"][name] = {metric: float(np.mean(values)) for metric, values in res.items()}
		# Run times (they are called MCMF instead of MCS in the file).
		label = "MCMF" if method == "MCS" else method
		if f"Average ({label})" in test_times:
			run["metrics"][name]["inference_time"] = test_times[f"Average ({label})"]
			run["metrics"][name]["setup_time"] = test_times[f"Setup ({label})"]

	# Add information about the training of the model.
	with open(dirname + "/training_summary.yaml") as f:
		summary = yaml.safe_load(f)
	run["metrics"][config["MODEL"]].update({
		"best_valid_loss": float(summary["BEST_VALID_LOSS"]),
		"best_epoch": float(summary["BEST_EPOCH"]),
		"training_time": float(summary["TRAINING_TIME"]),
		"batch_time": train_times["Batch"],
		"simulation_time": train_times["Average"]
	})
	return run

def load_example(runs, index):
	# Normalized probabilities of all methods for one test outbreak of the first seed.
	# runs: results of the comparison for this seed (one for every model)
	main = next(r for r in runs if r["model"] == MAIN_MODEL)
	if index is None:
		# To avoid cherry-picking, we randomly select one of the outbreaks with the median size
		# (among all outbreaks that are not trivial). The seed is fixed, so that we always get the
		# same one. The first one would not be a neutral choice: outbreaks are sorted by source.
		sizes = main["sizes"]
		median = np.sort(sizes[sizes > TRIVIAL])[(sizes > TRIVIAL).sum() // 2]
		index = int(np.random.default_rng(1).choice(np.flatnonzero(sizes == median)))
		print(f"Example figures: test outbreak {index} of seed {main['seed']}")
	states = np.fromfile(main["dirname"] + "/inference/states.bin", dtype=np.int8).reshape(len(main["sizes"]), -1)[index]
	source = int(np.fromfile(main["dirname"] + "/inference/labels.bin", dtype=np.int32)[index])
	edges = np.loadtxt(main["dirname"] + "/graph.csv", dtype=np.int64, usecols=(0, 1), ndmin=2)
	probs = {}
	for run, method, name in [(main, "GNN", MAIN_MODEL), *[(r, "GNN", "MLPGLOBAL") for r in runs if r["model"] == "MLPGLOBAL"], (main, "MCS", "MCS"), (main, "SME", "SME")]:
		with open(f"{run['dirname']}/inference/results_{method}.txt") as f:
			line = next(l for i, l in enumerate(f) if i == 2 * index)
		scores = np.where(states != 0, np.array(line.split(","), dtype=np.float64), -np.inf)
		probs[name] = np.exp(scores - logsumexp(scores))
	return {"index": index, "seed": main["seed"], "states": states, "source": source, "edges": edges, "probs": probs}

# =========================================================
# STATISTICS ----------------------------------------------
# =========================================================

def confidence_interval(values):
	# Mean and half width of the 95% confidence interval (t-distribution with n - 1 df).
	n = len(values)
	if n < 2:
		return np.mean(values), np.nan
	return np.mean(values), t_dist.ppf(0.975, n - 1) * np.std(values, ddof=1) / np.sqrt(n)

def paired_t_test(a, b):
	# a, b: values per seed (in the same order). Returns mean difference, half width of the
	# 95% confidence interval of the difference, and p-value.
	diff = np.asarray(a) - np.asarray(b)
	mean, half_width = confidence_interval(diff)
	se = np.std(diff, ddof=1) / np.sqrt(len(diff))
	if se == 0:
		return mean, half_width, 1.0 if mean == 0 else 0.0
	return mean, half_width, 2 * t_dist.sf(abs(mean / se), len(diff) - 1)

def holm(p_values):
	# Holm correction for multiple testing.
	p_values = np.asarray(p_values)
	m = len(p_values)
	order = np.argsort(p_values)
	adjusted = np.empty(m)
	adjusted[order] = np.minimum(1, np.maximum.accumulate((m - np.arange(m)) * p_values[order]))
	return adjusted

def compare_to_standard(results):
	# Paired differences to the standard setting for all experiments other than the comparison
	# and the detectability (where the test outbreaks are different for every T). The Holm
	# correction is applied to all settings of one experiment (per method and metric).
	groups = {}
	for (experiment, setting), methods in sorted(results.items()):
		if experiment in ("comparison", "detectability") or setting == "standard" or (experiment, "standard") not in results:
			continue
		for method, runs in methods.items():
			reference = results[(experiment, "standard")].get(method, {})
			seeds = sorted(set(runs) & set(reference))
			if len(seeds) < 2:
				continue
			for metric in runs[seeds[0]]:
				if metric not in NO_TESTS:
					test = paired_t_test([runs[s][metric] for s in seeds], [reference[s][metric] for s in seeds])
					groups.setdefault((experiment, method, metric), []).append((setting, len(seeds), *test))
	rows = []
	for (experiment, method, metric), tests in groups.items():
		for (setting, n, mean, half_width, p), p_holm in zip(tests, holm([t[-1] for t in tests])):
			rows.append([experiment, setting, method, metric, n, mean, mean - half_width, mean + half_width, p, p_holm])
	return rows

def compare_models(standard):
	# Paired t-tests: all pairs of GNNs and every GNN against the references. The Holm
	# correction is applied to all tests with the same metric.
	pairs = [(a, b) for i, a in enumerate(GNNS) for b in GNNS[i+1:]] + [(a, b) for a in GNNS for b in REFERENCES]
	pairs = [(a, b) for a, b in pairs if len(set(standard.get(a, {})) & set(standard.get(b, {}))) > 1]
	rows = []
	if not pairs:
		return rows
	for metric in next(iter(standard[pairs[0][0]].values())):
		if metric in NO_TESTS:
			continue
		tests = []
		for a, b in pairs:
			seeds = sorted(set(standard[a]) & set(standard[b]))
			tests.append((a, b, len(seeds), *paired_t_test([standard[a][s][metric] for s in seeds], [standard[b][s][metric] for s in seeds])))
		for (a, b, n, mean, half_width, p), p_holm in zip(tests, holm([t[-1] for t in tests])):
			rows.append([metric, a, b, n, mean, mean - half_width, mean + half_width, p, p_holm])
	return rows

def compare_across_networks(all_results):
	# Friedman test and average ranks of the GNNs (1 = best), using the mean over seeds for every
	# network. Two GNNs differ significantly if their average ranks differ by more than the
	# critical difference (Nemenyi test).
	networks = [n for n, r in all_results.items() if all(g in r.get(("comparison", "standard"), {}) for g in GNNS)]
	if len(networks) < 2:
		return []
	k, n = len(GNNS), len(networks)
	critical_difference = studentized_range.ppf(0.95, k, np.inf) / np.sqrt(2) * np.sqrt(k * (k + 1) / (6 * n))
	rows = []
	for metric, _, direction in TABLE_METRICS:
		if direction == 0:
			continue
		means = np.array([[np.mean([run[metric] for run in all_results[net][("comparison", "standard")][g].values()]) for g in GNNS] for net in networks])
		ranks = rankdata(-direction * means, axis=1).mean(axis=0)
		rows.append([metric, n, friedmanchisquare(*means.T).pvalue, critical_difference, *ranks])
	return rows

# =========================================================
# TABLES --------------------------------------------------
# =========================================================

def write_csv(path, header, rows):
	with open(path, "w", newline="") as f:
		writer = csv.writer(f)
		writer.writerow(header)
		writer.writerows(rows)

def comparison_rows(standard):
	# Rows of the LaTeX table: mean and half width of the 95% confidence interval.
	stats = {m: {metric: confidence_interval([r[metric] for r in standard[m].values()]) for metric, _, _ in TABLE_METRICS
		if metric in next(iter(standard[m].values()))} for m in NAMES if m in standard}
	best = {metric: max((d * s[metric][0] for s in stats.values() if metric in s), default=None) for metric, _, d in TABLE_METRICS if d != 0}
	lines = []
	for method, values in stats.items():
		cells = [NAMES[method]]
		for metric, _, direction in TABLE_METRICS:
			if metric not in values:
				cells.append("--")
				continue
			mean, half_width = values[metric]
			text = rf"\textbf{{{mean:.3f}}}" if direction != 0 and direction * mean == best[metric] else f"{mean:.3f}"
			cells.append(text if np.isnan(half_width) else rf"{text} $\pm$ {half_width:.3f}")
		lines.append(" & ".join(cells) + r" \\")
	return lines

def write_table(path, columns, lines):
	with open(path, "w") as f:
		f.write("\\begin{tabular}{l" + "r" * (len(columns) - 1) + "}\n\\toprule\n")
		f.write(" & ".join(columns) + " \\\\\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")

def runtime_rows(standard):
	# Time per simulation and outbreak in milliseconds, entire training in seconds.
	lines = []
	for method in NAMES:
		values = list(standard.get(method, {}).values())
		if not values or "inference_time" not in values[0]:
			continue
		cells = [NAMES[method]]
		for metric, factor, digits in [("batch_time", 1e3, 2), ("best_epoch", 1, 0), ("training_time", 1, 1), ("setup_time", 1e3, 1), ("inference_time", 1e3, 4)]:
			cells.append(f"{factor * np.mean([v[metric] for v in values]):.{digits}f}" if metric in values[0] else "--")
		lines.append(" & ".join(cells) + r" \\")
	return lines

# =========================================================
# ANALYSIS ------------------------------------------------
# =========================================================

def analyze(network, example, workers):
	base = "data/" + network
	dirs = [os.path.dirname(os.path.dirname(p)) for p in sorted(glob.glob(base + "/*/*/inference/settings.yaml"))]
	# Ignore incomplete runs.
	dirs = [d for d in dirs if d.split("/")[-2] != "failed"]
	if not dirs:
		raise SystemExit(f"No completed runs found in {base}.")
	print(f"{network}: reading the results of {len(dirs)} runs ...", flush=True)
	with Pool(workers) as pool:
		runs = pool.map(load_run, dirs, chunksize=1)

	# Collect results: results[(experiment, setting)][method][seed] = {metric: value}
	results, test_seeds = {}, {}
	for run in runs:
		experiment, run_name = run["dirname"].split("/")[-2:]
		run["experiment"] = experiment
		run["setting"] = "standard" if experiment == "comparison" else run_name.rsplit("_seed", 1)[0]
		# All runs with the same seed must have been tested on the same outbreaks.
		if test_seeds.setdefault(run["seed"], run["test_seed"]) != run["test_seed"]:
			raise ValueError(f"Different test seeds for seed {run['seed']}: {run['dirname']}")
		for method, metrics in run["metrics"].items():
			by_seed = results.setdefault((experiment, run["setting"]), {}).setdefault(method, {})
			if run["seed"] in by_seed:
				raise ValueError(f"Two runs with the same setting and seed: {run['dirname']}")
			by_seed[run["seed"]] = metrics

	# The main model (and the benchmarks) in the comparison are also the standard setting of
	# all other experiments. We only use the seeds that were used in these experiments.
	standard = results.get(("comparison", "standard"), {})
	for experiment in sorted({e for e, _ in results if e != "comparison"}):
		seeds = {}
		for (e, _), methods in results.items():
			if e == experiment:
				for method, by_seed in methods.items():
					seeds.setdefault(method, set()).update(by_seed)
		for method in seeds:
			by_seed = {s: v for s, v in standard.get(method, {}).items() if s in seeds[method]}
			if by_seed:
				results.setdefault((experiment, "standard"), {})[method] = by_seed

	out = base + "/analysis"
	os.makedirs(out, exist_ok=True)

	# Means and confidence intervals
	rows = []
	for (experiment, setting), methods in sorted(results.items()):
		for method, by_seed in sorted(methods.items()):
			seeds = sorted(by_seed)
			for metric in by_seed[seeds[0]]:
				values = [by_seed[s][metric] for s in seeds]
				rows.append([experiment, setting, method, metric, len(seeds), *confidence_interval(values), " ".join(f"{v:.6g}" for v in values)])
	write_csv(out + "/summary.csv", ["experiment", "setting", "method", "metric", "n_seeds", "mean", "ci_half_width", "values"], rows)

	# Tests
	tests = compare_models(standard)
	write_csv(out + "/tests.csv", ["metric", "method_a", "method_b", "n_seeds", "mean_difference", "ci_low", "ci_high", "p_value", "p_holm"], tests)
	differences = compare_to_standard(results)
	write_csv(out + "/differences.csv", ["experiment", "setting", "method", "metric", "n_seeds", "mean_difference", "ci_low", "ci_high", "p_value", "p_holm"], differences)

	# Tables
	if standard:
		write_table(out + "/table_comparison.tex", ["Method"] + [title for _, title, _ in TABLE_METRICS], comparison_rows(standard))
		write_table(out + "/table_runtimes.tex", ["Method", "Training batch (ms)", "Best epoch", "Training (s)", "Setup (ms)", "Inference per outbreak (ms)"], runtime_rows(standard))

	# Figures
	example_data = None
	comparison = [r for r in runs if r["experiment"] == "comparison"]
	if any(r["model"] == MAIN_MODEL for r in comparison):
		first = min(r["seed"] for r in comparison if r["model"] == MAIN_MODEL)
		example_data = load_example([r for r in comparison if r["seed"] == first], example)
	figures.plot_all(network, out, runs, results, tests, example_data, confidence_interval, paired_t_test)

	# Print the most important results of the comparison to console.
	if standard:
		metrics = [m for m, _, _ in TABLE_METRICS]
		print("\nCOMPARISON (mean and 95% confidence interval over seeds)")
		print(f"{'':16}" + "".join(f"{m:>20}" for m in metrics))
		for method in NAMES:
			if method in standard:
				row = f"{NAMES[method]:16}"
				for metric in metrics:
					values = [r[metric] for r in standard[method].values() if metric in r]
					row += f"{'%.3f +/- %.3f' % confidence_interval(values) if values else '-':>20}"
				print(row)
	print(f"\nResults written to {out}/.\n")
	return results

if __name__ == "__main__":

	parser = argparse.ArgumentParser()
	parser.add_argument('networks', type=str, nargs='+', help='Name(s) of the network(s), e.g., karate')
	parser.add_argument('--example', type=int, default=None, help='Index of the test outbreak that is shown in the example figures')
	parser.add_argument('--workers', type=int, default=4, help='Number of runs that are read in parallel')
	args = parser.parse_args()

	all_results = {network: analyze(network, args.example, args.workers) for network in args.networks}

	# Comparison across networks
	if len(args.networks) > 1:
		out = "data/across_networks"
		os.makedirs(out, exist_ok=True)
		rows = compare_across_networks(all_results)
		write_csv(out + "/friedman.csv", ["metric", "n_networks", "p_value", "critical_difference"] + [f"rank_{g}" for g in GNNS], rows)
		lines = []
		for network, results in all_results.items():
			if ("comparison", "standard") in results:
				lines += [r"\midrule"] if lines else []
				lines += [rf"\multicolumn{{{len(TABLE_METRICS) + 1}}}{{l}}{{\textbf{{{figures.network_name(network)}}}}} \\"] + comparison_rows(results[("comparison", "standard")])
		write_table(out + "/table_comparison.tex", ["Method"] + [title for _, title, _ in TABLE_METRICS], lines)
		if rows:
			figures.plot_ranks(out, rows, GNNS)
		print(f"Comparison across networks written to {out}/.")
