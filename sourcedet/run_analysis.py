# --------------------------------------------------------------------------
# Statistical analysis of the results created with run_all.sh
# --------------------------------------------------------------------------
#
# Usage: python3 -m sourcedet.run_analysis karate
#
# Writes two files to data/<NETWORK>/analysis/:
# * summary.csv: mean and 95% confidence interval over seeds for every experiment,
#   setting, method, and metric
# * tests.csv: paired t-tests between the models of the comparison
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
from scipy.stats import t as t_dist
from scipy.sparse import csr_array
from scipy.sparse.csgraph import shortest_path
from scipy.special import logsumexp
import torch

from .model import ResistanceLoss

# Columns in the result files of the benchmarks that do not give a probability distribution.
FILE_METRICS = ["top1", "top3", "top5", "error_distance", "reciprocal_rank"]
# Outbreaks with at most this many infected nodes are trivial for the top-5 accuracy.
TRIVIAL = 5
# Level of the credible sets.
LEVEL = 0.9

# Models and benchmarks in the comparison
GNNS = ["DONG", "SHAH", "IGCN", "HADDAD"]
REFERENCES = ["MLPGLOBAL", "MCS"]
# Model that is used in all experiments other than the comparison
MAIN_MODEL = "SHAH"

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

def load_run(dirname, network):
	# Returns a dict with the average metrics for every method in a directory.
	with open(dirname + "/config.yaml") as f:
		config = yaml.safe_load(f)
	with open(dirname + "/inference/settings.yaml") as f:
		settings = yaml.safe_load(f)
	n_nodes = config["GRAPH_SIZE"]
	states = np.fromfile(dirname + "/inference/states.bin", dtype=np.int8).reshape(-1, n_nodes)
	labels = np.fromfile(dirname + "/inference/labels.bin", dtype=np.int32)
	nontrivial = (states != 0).sum(axis=1) > TRIVIAL

	results = {}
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
		# Top-5 accuracy without trivial outbreaks.
		res["top5_nontrivial"] = res["top5"][nontrivial] if nontrivial.any() else np.array([np.nan])
		name = config["MODEL"] if method == "GNN" else method
		results[name] = {metric: float(np.mean(values)) for metric, values in res.items()}

	# Add information about the training of the model.
	with open(dirname + "/training_summary.yaml") as f:
		summary = yaml.safe_load(f)
	for key in ("BEST_VALID_LOSS", "BEST_EPOCH", "TRAINING_TIME"):
		results[config["MODEL"]][key.lower()] = float(summary[key])
	return config["SEED"], settings["TEST_SEED"], results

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

# =========================================================
# ANALYSIS ------------------------------------------------
# =========================================================

if __name__ == "__main__":

	parser = argparse.ArgumentParser()
	parser.add_argument('network', type=str, help='Name of the network, e.g., karate')
	args = parser.parse_args()

	base = "data/" + args.network

	# Collect results: results[(experiment, setting)][method][seed] = {metric: value}
	results, test_seeds, network = {}, {}, None
	for path in sorted(glob.glob(base + "/*/*/inference/settings.yaml")):
		dirname = os.path.dirname(os.path.dirname(path))
		experiment, run_name = dirname.split("/")[-2:]
		# Ignore incomplete runs.
		if experiment == "failed":
			continue
		print(f"Reading {dirname}")
		# The graph is the same for all runs.
		if network is None:
			with open(dirname + "/config.yaml") as f:
				network = load_network(dirname, yaml.safe_load(f)["GRAPH_SIZE"])
		seed, test_seed, run_results = load_run(dirname, network)
		# All runs with the same seed must have been tested on the same outbreaks.
		if test_seeds.setdefault(seed, test_seed) != test_seed:
			raise ValueError(f"Different test seeds for seed {seed}: {dirname}")
		setting = "standard" if experiment == "comparison" else run_name.rsplit("_seed", 1)[0]
		for method, metrics in run_results.items():
			runs = results.setdefault((experiment, setting), {}).setdefault(method, {})
			if seed in runs:
				raise ValueError(f"Two runs with the same setting and seed: {dirname}")
			runs[seed] = metrics
	if not results:
		raise SystemExit(f"No completed runs found in {base}.")

	# The main model (and the benchmarks) in the comparison are also the standard setting of
	# all other experiments. We only use the seeds that were used in these experiments.
	standard = results.get(("comparison", "standard"), {})
	for experiment in sorted({e for e, _ in results if e != "comparison"}):
		methods = {m: set(runs) for (e, _), r in results.items() if e == experiment for m, runs in r.items()}
		for method, seeds in methods.items():
			runs = {s: v for s, v in standard.get(method, {}).items() if s in seeds}
			if runs:
				results.setdefault((experiment, "standard"), {})[method] = runs

	os.makedirs(base + "/analysis", exist_ok=True)

	# Means and confidence intervals
	with open(base + "/analysis/summary.csv", "w", newline="") as f:
		writer = csv.writer(f)
		writer.writerow(["experiment", "setting", "method", "metric", "n_seeds", "mean", "ci_half_width", "values"])
		for (experiment, setting), methods in sorted(results.items()):
			for method, runs in sorted(methods.items()):
				seeds = sorted(runs)
				for metric in runs[seeds[0]]:
					values = [runs[s][metric] for s in seeds]
					mean, half_width = confidence_interval(values)
					writer.writerow([experiment, setting, method, metric, len(seeds), mean, half_width, " ".join(f"{v:.6g}" for v in values)])

	# Paired t-tests: all pairs of GNNs and every GNN against the references. The Holm
	# correction is applied to all tests with the same metric.
	pairs = [(a, b) for i, a in enumerate(GNNS) for b in GNNS[i+1:]] + [(a, b) for a in GNNS for b in REFERENCES]
	pairs = [(a, b) for a, b in pairs if len(set(standard.get(a, {})) & set(standard.get(b, {}))) > 1]
	with open(base + "/analysis/tests.csv", "w", newline="") as f:
		writer = csv.writer(f)
		writer.writerow(["metric", "method_a", "method_b", "n_seeds", "mean_difference", "ci_low", "ci_high", "p_value", "p_holm"])
		if pairs:
			a, b = pairs[0]
			for metric in next(iter(standard[a].values())):
				if metric in ("best_valid_loss", "best_epoch", "training_time"):
					continue
				tests = []
				for a, b in pairs:
					seeds = sorted(set(standard[a]) & set(standard[b]))
					tests.append((a, b, len(seeds), *paired_t_test([standard[a][s][metric] for s in seeds], [standard[b][s][metric] for s in seeds])))
				for (a, b, n, mean, half_width, p), p_holm in zip(tests, holm([t[-1] for t in tests])):
					writer.writerow([metric, a, b, n, mean, mean - half_width, mean + half_width, p, p_holm])

	# Print the most important results of the comparison to console.
	if standard:
		metrics = ["top5", "top5_nontrivial", "error_distance", "reciprocal_rank", "credible_set_size", "resistance", "log_score"]
		print("\nCOMPARISON (mean and 95% confidence interval over seeds)")
		print(f"{'':12}" + "".join(f"{m:>20}" for m in metrics))
		for method, runs in standard.items():
			row = f"{method:12}"
			for metric in metrics:
				values = [r[metric] for r in runs.values() if metric in r]
				row += f"{'%.3f +/- %.3f' % confidence_interval(values) if values else '-':>20}"
			print(row)
	print(f"\nResults written to {base}/analysis/.")
