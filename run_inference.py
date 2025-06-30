# -------------------------------------------------------------
# Wrapper for GNN-based source detection
# -------------------------------------------------------------

# Import libraries
import os
import sys
import yaml
import time
import torch
import numpy as np
import networkx as nx
from scipy.stats import rankdata
from sklearn.model_selection import train_test_split
from sys import argv
from pathlib import Path
from subprocess import check_output
from random import getrandbits, choice

from nwk import import_nwk, create_nwk
from dataset import EpiDataset
from model import GCN, GCNSkip
from evaluate import update, print_results
from benchmarks import jordan_center, degree_center, betweenness_center, closeness_center, iba, soft_margin, mcs_mean_field
from utils import one_hot, log_sum_exp

from torch_geometric.loader import DataLoader
from torch_geometric.utils.convert import from_networkx
import torch.nn.functional as F

# Number of test simulations per source node.
SIM_PER_SEED = 50
# This makes sure that we always use the same test simulation runs.
# At least for the same BETA and T values.
RANDOM_SEED = 4253219522064423224

# =========================================================

if __name__ == "__main__":

    # Check that number of arguments is correct
	if len(argv) != 2:
		print('usage: python3 run_inference.py [data directory]')
		exit()

	# Path to data directory
	dirname = 'data/' + argv[1]

	# Create a subdirectory for inference results
	os.makedirs(dirname + '/inference')

	# Load parameters from YAML file
	with open(dirname + "/config.yaml", "r") as fp:
		p = yaml.safe_load(fp)

	# =========================================================
	# INPUT GRAPH ---------------------------------------------
	# =========================================================

	# Load edgelist into numpy array and then convert the array to list of tuples.
	edges = np.genfromtxt(dirname + '/graph.csv', delimiter=' ', dtype=np.int64)
	edges = list(map(tuple, edges))

	# Find the number of nodes based on edgelist
	n_nodes = max(edges, key = lambda i : i)[0] + 1

	# Create empty graph.
	G = nx.Graph()

	# Add nodes according to n_nodes.
	# Why so complicated? If any node is an isolate, it won't be in
	# edgelist that we import below.
	G.add_nodes_from([v for v in range(n_nodes)])

	# Add edges to graph.
	G.add_edges_from(edges)

	# Adjacency info in the format that PyG model expects
	edge_index = from_networkx(G).edge_index

	# =========================================================
	# TEST DATA -----------------------------------------------
	# =========================================================

	# Simulate outbreaks (call to C code in /sir):
	# This simulates a continuous-time SIR model with exponentially distributed
	# times until infection (per link) and exponentially distributed time until
	# recovery. The recovery rate is by default set to 1 and we only need to
	# provide the infection rate beta. For a different recovery rate nu, we can
	# just provide a modified beta (beta = intended beta / nu) and T
	# (T = intended T / nu). For example, with beta=2 and nu=0.5, we provide
	# the C code the value beta = 2/0.5 = 4.
	# IMPORTANT: we purposefully do NOT take the SIM_PER_SEED out of the dict p!
	out = check_output(['sir/sir', dirname + '/graph.csv', str(p["BETA"] / p["NU"]), str(p["T"] / p["NU"]), str(SIM_PER_SEED), str(RANDOM_SEED)])

	# Decode the C output
	a = out.decode().split('\n')

	# Print avg. outbreak size and R0 to console.
	# The average outbreak size is given in the third to last list element.
	# The average R0 is given in the second to last list element.
	# The last list element is always an empty string ('').
	print('============================')
	print(a[len(a)-3])
	print(a[len(a)-2])

	# Store simulation results in numpy format
	# For the sources, we only want every other element starting with the first one ([::2])
	# For the states, we only want every other element starting with the second ([1::2])
	# Truth values (sources)
	y = torch.tensor(list(map(int, a[:len(a)-3][::2])), dtype=torch.int64)

	# Node feature tensor
	X = torch.tensor([[one_hot(3, q) for q in list(map(int, s))] for s in a[:len(a)-3][1::2]], dtype=torch.float32)

	# Count number of simulation runs with only one infected node
	print(f'#Sim. one inf. node: {(X[:,:,0].sum(dim=1) == n_nodes-1).sum()}')

	# Store simulation results in inference directory
	torch.save(y, dirname + "/inference/y.pt")
	torch.save(X, dirname + "/inference/X.pt")

	# =========================================================
	# FEATURE AUGMENTATION ------------------------------------
	# =========================================================

	# Compute centrality measures
	bc = nx.betweenness_centrality(G)
	cc = nx.closeness_centrality(G)

	# Organize new features in nested list
	features = [[G.degree[n] for n in sorted(G.nodes)], [bc[n] for n in sorted(G.nodes)], [cc[n] for n in sorted(G.nodes)]]

	# Count number of features so that we can "soft-code" the
	# number of input features when we initialize the model.
	num_feat = len(features)

	# Reshape new features
	features = list(zip(*features))

	# =========================================================
	# MODEL SETUP ---------------------------------------------
	# =========================================================

	# Conditionally set the number of input features
	# (depending on whether we do feature augmentation or not).
	num_node_features = (3+num_feat) if p["FEATURE_AUGMENTATION"] else 3

	# Initialize the model architecture.
	# WARNING: number of features is hardcoded for now.
	#model = GCN(num_node_features=3, hidden_channels=64, num_classes=n_nodes)
	model = GCNSkip(num_layers=p["LAYERS"], num_node_features=num_node_features, hidden_channels=p["HIDDEN_CHANNELS"], num_classes=n_nodes)

	# Load trained model weights from file.
	model.load_state_dict(torch.load(dirname + '/model_weights.pth', weights_only=True))

	# Turn-off training mode for all layers where it is relevant.
	model.eval()

	# =========================================================
	# INFERENCE -----------------------------------------------
	# =========================================================

	# Number of test examples
	# IMPORTANT: we purposefully do NOT take the SIM_PER_SEED out of the dict p!
	n = n_nodes * SIM_PER_SEED

	# Tensor of zeros to which we will add probabilities of ensemble.
	ensemble = torch.zeros(n, n_nodes)

	# =========================================================
	# GNN -----------------------------------------------------

	# Dictionary to store results in.
	res_gnn = dict.fromkeys(["top-1","top-3","top-5","aed","arr","css"], 0.0)

	# Open txt file for results
	with open(dirname + '/inference/results_GNN.txt', 'w') as resfile:
		# Iterate over data in test dataset to compute model predictions.
		for idx in range(n):
			# Get the one-hot encoded states for the current test data point.
			states_current = X[idx,:,:]
			# Augment with additional features if setup is like that.
			if p["FEATURE_AUGMENTATION"]:
				states_current = torch.cat((states_current, torch.tensor(features)), dim=1)
			# We need to get indices of susceptible nodes.
			susceptible = (states_current[:,0] == 1.0)
			# Forward pass to compute model predictions.
			out = model(states_current, edge_index, torch.zeros(n_nodes, dtype=torch.int64))
			# Add output to ensemble predictions.
			ensemble[idx,:] += log_sum_exp(out.detach().clone())[0]
			# Output the (log-softmax) probability distribution
			resfile.write(', '.join(map(str, (i for i in out.flatten().tolist()))) + '\n')
			# Set susceptible nodes to neg. infinity such that they
			# are not considered as sources.
			out[:,susceptible] = -float('inf')
			# Update evaluation measures in dict.
			update(y[idx], G, out, res_gnn, resfile)

	# Divide all values in results dict by size of test dataset (= averaging).
	res_gnn = {key: value/n for key, value in res_gnn.items()}

	# Print results to console.
	print('============================')
	print('GNN RESULTS')
	print_results(res_gnn)

	# =========================================================
	# GNN-UNTRAINED -------------------------------------------

	# Initialize the model architecture.
	model_untrained = GCNSkip(num_layers=p["LAYERS"], num_node_features=3, hidden_channels=p["HIDDEN_CHANNELS"], num_classes=n_nodes)

	# Turn-off training mode for all layers where it is relevant.
	model_untrained.eval()

	# Dictionary to store results in.
	res_gnnu = dict.fromkeys(["top-1","top-3","top-5","aed","arr","css"], 0.0)

	# Open txt file for results
	with open(dirname + '/inference/results_GNN-UNTRAINED.txt', 'w') as resfile:
		# Iterate over data in test dataset to compute model predictions.
		for idx in range(n):
			# Get the one-hot encoded states for the current test data point.
			states_current = X[idx,:,:]
			# We need to get indices of susceptible nodes.
			susceptible = (states_current[:,0] == 1.0)
			# Forward pass to compute model predictions.
			out = model_untrained(states_current, edge_index, torch.zeros(n_nodes, dtype=torch.int64))
			# Output the (log-softmax) probability distribution
			resfile.write(', '.join(map(str, (i for i in out.flatten().tolist()))) + '\n')
			# Set susceptible nodes to neg. infinity such that they
			# are not considered as sources.
			out[:,susceptible] = -float('inf')
			# Update evaluation measures in dict.
			update(y[idx], G, out, res_gnnu, resfile)

	# Divide all values in results dict by size of test dataset (= averaging).
	res_gnnu = {key: value/n for key, value in res_gnnu.items()}

	# Print results to console.
	print('============================')
	print('GNN-UNTRAINED RESULTS')
	print_results(res_gnnu)

	# =========================================================
	# RANDOM --------------------------------------------------

	# Dictionary to store results in.
	res_random = dict.fromkeys(["top-1","top-3","top-5","aed","arr"], 0.0)

	# Open txt file for results
	with open(dirname + '/inference/results_RANDOM.txt', 'w') as resfile:
		# Iterate over data in test dataset and apply random baseline.
		for idx in range(n):
			# Get the one-hot encoded states for the current test data point.
			states_current = X[idx,:,:]
			# We need to get indices of infection subgraph, such that we can randomly sample from it.
			inf_rec = (states_current[:,0] == 0.0).argwhere().flatten().tolist()
			# Initialize tensor of zeros.
			out = torch.zeros(1, n_nodes)
			# Set probability of a randomly chosen node of the inf. subgraph to 1.
			out[:,choice(inf_rec)] = 1.0
			# Update evaluation measures in dict.
			update(y[idx], G, out, res_random, resfile, css=False)

	# Divide all values in results dict by size of test dataset (= averaging).
	res_random = {key: value/n for key, value in res_random.items()}

	# Print results to console.
	print('============================')
	print('RANDOM RESULTS')
	print_results(res_random, css=False)

	# =========================================================
	# JORDAN CENTER -------------------------------------------

	# Dictionary to store results in.
	res_jordan = dict.fromkeys(["top-1","top-3","top-5","aed","arr"], 0.0)

	# Open txt file for results
	with open(dirname + '/inference/results_JORDAN.txt', 'w') as resfile:
		# Iterate over data in test dataset and apply Jordan center method.
		for idx in range(n):
			# Get the one-hot encoded states for the current test data point.
			states_current = X[idx,:,:]
			# We need to get indices of infection subgraph for Jordan center method.
			inf_rec = (states_current[:,0] == 0.0).argwhere().flatten().tolist()
			# Apply Jordan center method (Zhu & Ying).
			# With 'inf_rec.argwhere().flatten()' we provide the infected subgraph.
			out = jordan_center(G, inf_rec)
			# Update evaluation measures in dict.
			update(y[idx], G, out, res_jordan, resfile, css=False)

	# Divide all values in results dict by size of test dataset (= averaging).
	res_jordan = {key: value/n for key, value in res_jordan.items()}

	# Print results to console.
	print('============================')
	print('JORDAN CENTER RESULTS')
	print_results(res_jordan, css=False)

	# =========================================================
	# DEGREE CENTRALITY ---------------------------------------

	# Dictionary to store results in.
	res_degree = dict.fromkeys(["top-1","top-3","top-5","aed","arr"], 0.0)

	# Open txt file for results
	with open(dirname + '/inference/results_DEGREE.txt', 'w') as resfile:
		# Iterate over data in test dataset and apply Jordan center method.
		for idx in range(n):
			# Get the one-hot encoded states for the current test data point.
			states_current = X[idx,:,:]
			# We need to get indices of infection subgraph for this method.
			inf_rec = (states_current[:,0] == 0.0).argwhere().flatten().tolist()
			# Compute simple degree centrality values.
			out = degree_center(G, inf_rec)
			# Update evaluation measures in dict.
			update(y[idx], G, out, res_degree, resfile, css=False)

	# Divide all values in results dict by size of test dataset (= averaging).
	res_degree = {key: value/n for key, value in res_degree.items()}

	# Print results to console.
	print('============================')
	print('DEGREE CENTRALITY RESULTS')
	print_results(res_degree, css=False)

	# =========================================================
	# BETWEENNESS CENTRALITY ----------------------------------

	# Dictionary to store results in.
	res_btw = dict.fromkeys(["top-1","top-3","top-5","aed","arr"], 0.0)

	# Open txt file for results
	with open(dirname + '/inference/results_BETWEENNESS.txt', 'w') as resfile:
		# Iterate over data in test dataset and apply Jordan center method.
		for idx in range(n):
			# Get the one-hot encoded states for the current test data point.
			states_current = X[idx,:,:]
			# We need to get indices of infection subgraph for this method.
			inf_rec = (states_current[:,0] == 0.0).argwhere().flatten().tolist()
			# Compute simple degree centrality values.
			out = betweenness_center(G, inf_rec)
			# Update evaluation measures in dict.
			update(y[idx], G, out, res_btw, resfile, css=False)

	# Divide all values in results dict by size of test dataset (= averaging).
	res_btw = {key: value/n for key, value in res_btw.items()}

	# Print results to console.
	print('============================')
	print('BETWEENNESS CENTRALITY RESULTS')
	print_results(res_btw, css=False)

	# =========================================================
	# CLOSENESS CENTRALITY ------------------------------------

	# Dictionary to store results in.
	res_cln = dict.fromkeys(["top-1","top-3","top-5","aed","arr"], 0.0)

	# Open txt file for results
	with open(dirname + '/inference/results_CLOSENESS.txt', 'w') as resfile:
		# Iterate over data in test dataset and apply Jordan center method.
		for idx in range(n):
			# Get the one-hot encoded states for the current test data point.
			states_current = X[idx,:,:]
			# We need to get indices of infection subgraph for this method.
			inf_rec = (states_current[:,0] == 0.0).argwhere().flatten().tolist()
			# Compute simple degree centrality values.
			out = closeness_center(G, inf_rec)
			# Update evaluation measures in dict.
			update(y[idx], G, out, res_cln, resfile, css=False)

	# Divide all values in results dict by size of test dataset (= averaging).
	res_cln = {key: value/n for key, value in res_cln.items()}

	# Print results to console.
	print('============================')
	print('CLOSENESS CENTRALITY RESULTS')
	print_results(res_cln, css=False)

	# =========================================================
	# INDIVIDUAL-BASED APPROXIMATION --------------------------
	'''
	# Dictionary to store results in.
	res_iba = dict.fromkeys(["top-1","top-3","top-5","aed","arr","css"], 0.0)

	# Open txt file for results
	with open(dirname + '/inference/results_IBA.txt', 'w') as resfile:
		# Iterate over data in test dataset to compute model predictions.
		for idx in range(n):
			# Get the one-hot encoded states for the current test data point.
			states_current = X[idx,:,:]
			# We need to get indices of infection subgraph.
			inf_rec = (states_current[:,0] == 0.0).argwhere().flatten().tolist()
			# Run IBA for all possible sources.
			out = iba(G, inf_rec, p["BETA"], p["NU"], p["T"], states_current)
			#out = jordan_center(G, inf_rec)
			# Update evaluation measures in dict.
			update(y[idx], G, out, res_iba, resfile)

	# Divide all values in results dict by size of test dataset (= averaging).
	res_iba = {key: value/n for key, value in res_iba.items()}

	# Print results to console.
	print('============================')
	print('IBA RESULTS')
	print_results(res_iba)
	'''
	# =========================================================
	# SOFT MARGIN ESTIMATOR (ANTULOV-FANTULIN ET AL.) ---------

	# This is a bit more involved now because we fist tune the
	# hyperparameter 'a' using 1/10 of the simulated data
	# as a validation set.

	# Import the training set used for GNN training.
	# Since this forms the basis for the soft margin estim. too.
	X_sim = torch.load(dirname + "/X.pt")
	y_sim = torch.load(dirname + "/y.pt")

	# Tensor of indices that are used in train_test_split ([0, ..., len(dataset)]).
	indices = torch.arange(X_sim.shape[0])
	# Sample the indices for stratified train-valid split.
	train_indices, valid_indices = train_test_split(indices, test_size=1/10, stratify=y_sim)

	# Possible hyperparamter values a^2.
	a_sq = torch.tensor([(0.5**i)**2 for i in range(1, 16)])

	# Empty tensor for results with same dimensions as a_sq.
	valid_res = torch.zeros_like(a_sq)

	# Loop over validation observations.
	for valid_idx in valid_indices:
		# Run SME for validation observation for all possible a^2 values at once.
		out = soft_margin(X_sim[train_indices,:,:], X_sim[valid_idx,:,:], a_sq)
		# Get the ranks for each of the a^2 values separately (axis=1).
		ranks = rankdata((-1.0) * out, method='average', axis=1)
		# Add the reciprocal rank of true source to the tensor with the results.
		valid_res.add_(torch.tensor(1.0 / ranks[:,y_sim[valid_idx].item()]))

	# Get the a^2 that yields best reciprocal rank of true source.
	a_sq_opt = a_sq[torch.argmax(valid_res)]

	# Dictionary to store results in.
	res_sme = dict.fromkeys(["top-1","top-3","top-5","aed","arr","css"], 0.0)

	# Open txt file for results
	with open(dirname + '/inference/results_SME.txt', 'w') as resfile:
		# Iterate over data in test dataset to compute model predictions.
		for idx in range(n):
			# Get the one-hot encoded states for the current test data point.
			states_current = X[idx,:,:]
			# We need to get indices of susceptible nodes.
			susceptible = (states_current[:,0] == 1.0)
			# Run the soft margin estimator.
			# We need to unsqueeze the optimal hyperparameter because soft_margin() expects a row vector.
			out = soft_margin(X_sim, states_current, a_sq_opt.unsqueeze(0))
			# Add output to ensemble predictions.
			ensemble[idx,:] += log_sum_exp(out)[0]
			# Output the log-likelihoods
			resfile.write(', '.join(map(str, (i for i in out.flatten().tolist()))) + '\n')
			# Set susceptible nodes to neg. infinity such that they
			# are not considered as sources.
			out[:,susceptible] = -float('inf')
			# Update evaluation measures in dict.
			update(y[idx], G, out, res_sme, resfile)

	# Divide all values in results dict by size of test dataset (= averaging).
	res_sme = {key: value/n for key, value in res_sme.items()}

	# Print results to console.
	print('============================')
	print('SOFT MARGIN RESULTS')
	print(f'Optimal convergence parameter: {torch.sqrt(a_sq_opt).item()}')
	print_results(res_sme)

	# =========================================================
	# SIMULATION-BASED NODE PROBABILITIES (STERCHI ET AL.) ----

	# Dictionary to store results in.
	res_mcs = dict.fromkeys(["top-1","top-3","top-5","aed","arr","css"], 0.0)

	# Open txt file for results
	with open(dirname + '/inference/results_MCS.txt', 'w') as resfile:
		# Iterate over data in test dataset to compute model predictions.
		for idx in range(n):
			# Get the one-hot encoded states for the current test data point.
			states_current = X[idx,:,:]
			# We need to get indices of susceptible nodes.
			susceptible = (states_current[:,0] == 1.0)
			# Run the soft margin estimator.
			out = mcs_mean_field(X_sim, states_current)
			# Add output to ensemble predictions.
			ensemble[idx,:] += log_sum_exp(out)[0]
			# Output the log-likelihoods
			resfile.write(', '.join(map(str, (i for i in out.flatten().tolist()))) + '\n')
			# Set susceptible nodes to neg. infinity such that they
			# are not considered as sources.
			out[:,susceptible] = -float('inf')
			# Update evaluation measures in dict.
			update(y[idx], G, out, res_mcs, resfile)

	# Divide all values in results dict by size of test dataset (= averaging).
	res_mcs = {key: value/n for key, value in res_mcs.items()}

	# Print results to console.
	print('============================')
	print('MCS MEAN-FIELD RESULTS')
	print_results(res_mcs)

	# =========================================================
	# ENSEMBLE ------------------------------------------------

	# Dictionary to store results in.
	res_ens = dict.fromkeys(["top-1","top-3","top-5","aed","arr","css"], 0.0)

	# Open txt file for results
	with open(dirname + '/inference/results_ENS.txt', 'w') as resfile:
		# Iterate over data in test dataset to compute model predictions.
		for idx in range(n):
			# Get the one-hot encoded states for the current test data point.
			states_current = X[idx,:,:]
			# We need to get indices of susceptible nodes.
			susceptible = (states_current[:,0] == 1.0)
			# Get ensemble predictions for current scenario.
			out = (ensemble[idx,:] / 3.0).unsqueeze(0)
			# Set susceptible nodes to neg. infinity such that they
			# are not considered as sources.
			out[:,susceptible] = -float('inf')
			# Update evaluation measures in dict.
			update(y[idx], G, out, res_ens, resfile)

	# Divide all values in results dict by size of test dataset (= averaging).
	res_ens = {key: value/n for key, value in res_ens.items()}

	# Print results to console.
	print('============================')
	print('ENSEMBLE RESULTS')
	print_results(res_ens)
