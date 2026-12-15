# Import libraries
import os
from torch_geometric.loader import DataLoader
import yaml
import torch
import argparse
import numpy as np
import networkx as nx
from scipy.sparse import csr_array
from subprocess import check_output

from .model import DONG, SHAH, HADDAD, MLP, MLPGlobal, IGCN, ResistanceLoss
from .evaluate import update, print_results
from .utils import get_time, get_device_name, one_hot_states
from .benchmarks import jordan_center, degree_center, betweenness_center, soft_margin, mcs_mean_field

from torch_geometric.utils.convert import from_networkx

# Number of test simulations per source node.
SIM_PER_SEED = 100

# Define batch size during inference. This is only relevant for GNN, SME, and MCS, other methods are not batched.
batch_size = 128

# This makes sure that we always use the same test simulation runs.
# At least for the same BETA and T values. Can be changed with --test-seed.
RANDOM_SEED = 4253219522064423221

# All available methods (GNN stands for the trained model, no matter which one it is).
ALL_METHODS = ["GNN", "RANDOM", "JORDAN", "DEGREE", "BETWEENNESS", "SME", "MCS"]

# =========================================================
# INFERENCE ROUTINE ---------------------------------------
# =========================================================

if __name__ == "__main__":

	parser = argparse.ArgumentParser()
	parser.add_argument('dirname', type=str, help='Data directory name')
	parser.add_argument('--beta', type=float, default=None, help='Override training beta')
	parser.add_argument('--sigma', type=float, default=0.0, help='Sigma for log-normal beta sampling')
	parser.add_argument('--methods', type=str, default='GNN,RANDOM,JORDAN,BETWEENNESS,SME,MCS', help='Comma-separated list of methods to run')
	parser.add_argument('--test-seed', type=int, default=RANDOM_SEED, help='Seed for the test simulation runs (must differ from the training seed)')
	args = parser.parse_args()

	# Parse methods into a list and stop if there are any unknown methods.
	METHODS = [m.strip() for m in args.methods.split(',')]
	unknown = [m for m in METHODS if m not in ALL_METHODS]
	if unknown:
		parser.error(f"Unknown method(s): {', '.join(unknown)}. Available methods: {', '.join(ALL_METHODS)}")

	# Path to data directory.
	dirname = 'data/' + args.dirname

	# Load parameters from YAML file.
	with open(dirname + "/config.yaml", "r") as fp:
		p = yaml.safe_load(fp)
	
	# The test outbreaks must not be the same as the ones used for training.
	if args.test_seed == p.get("SEED"):
		parser.error("The test seed must be different from the training seed.")

	# Get the model name from the parameters.
	model_name = p["MODEL"]

	# Create a subdirectory for inference results.
	os.makedirs(dirname + '/inference')

	# Set beta
	if args.beta is not None:
		BETA = args.beta
		SIGMA = args.sigma
		print(f"Using command line beta={BETA}, sigma={SIGMA} (overriding training beta={p['BETA']})")
	else:
		BETA = p["BETA"]
		SIGMA = 0.0
		print(f"Using training beta={BETA}")
	
	# Select device.
	device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
	print(f"Using device: {device}")
	# Allows inbuilt cudnn auto-tuner to find best config for hardware.
	torch.backends.cudnn.benchmark = True

	# =========================================================
	# INPUT GRAPH ---------------------------------------------
	# =========================================================

	# Load edgelist into numpy array and then convert the array to list of tuples.
	edges = np.genfromtxt(dirname + '/graph.csv', delimiter=' ', dtype=np.int64)
	edges = list(map(tuple, edges))

	# Get number of nodes.
	n_nodes = p["GRAPH_SIZE"]

	# Create empty graph.
	G = nx.Graph()

	# Add nodes according to n_nodes.
	# Why so complicated? If any node is an isolate, it won't be in
	# edgelist that we import below.
	G.add_nodes_from([v for v in range(n_nodes)])

	# Add edges to graph.
	G.add_edges_from([(e[0], e[1]) for e in edges])

	# Adjacency info in the format that PyG model expects.
	edge_index = from_networkx(G).edge_index

	# Get edge weights (or set them to None).
	# We look them up in the edgelist rather than loading edge_weights.pt, because the
	# latter follows the edge order of the training graph. The graph created above can
	# have a different edge order and the weights must be aligned with edge_index.
	if p["EDGE_WEIGHTS"]:
		weight_lookup = {frozenset((e[0], e[1])): e[2] for e in edges}
		# Same shape as during training: (number of directed edges, 1).
		weights = torch.tensor([[weight_lookup[frozenset(uv)]] for uv in edge_index.T.tolist()], dtype=torch.float)
	else:
		weights = None

	# =========================================================
	# TEST DATA -----------------------------------------------
	# =========================================================

	# Simulate outbreaks (call to C code in /sir):
	# This simulates a continuous-time SIR model with exponentially distributed
	# times until infection (per link) and exponentially distributed time until
	# recovery. The recovery rate is by default set to 1 and we only need to
	# provide the infection rate beta. For a different recovery rate nu, we can
	# just provide a modified beta (beta = intended beta / nu) and T
	# (T = intended T * nu, since time is measured in units of 1/nu). For example,
	# with beta=2, nu=0.5, and T=3, we provide the C code the values
	# beta = 2/0.5 = 4 and T = 3*0.5 = 1.5.
	# IMPORTANT: we purposefully do NOT take the SIM_PER_SEED out of the dict p!
	out = check_output(['sir/sir', dirname + '/graph.csv', str(BETA / p["NU"]), str(SIGMA), str(p["T"] * p["NU"]), str(0), str(SIM_PER_SEED), str(args.test_seed), dirname + '/inference'])

	# Decode the C output (it's now only the avg. outbreaks size and R0).
	a = out.decode().split('\n')

	# Print avg. outbreak size and R0 and avg. beta to console.
	# The average outbreak size is given in the first list element.
	# The average R0 is given in the second list element.
	# The average beta is given in the third list element.
	# The last list element is always an empty string ('').
	print('============================')
	print(a[0])
	print(a[1])
	print(a[2])

	# Load the binary files with states and labels.
	X = np.fromfile(dirname + "/inference/states.bin", dtype=np.int8).reshape(SIM_PER_SEED * n_nodes, n_nodes)
	y = np.fromfile(dirname + "/inference/labels.bin", dtype=np.int32)

	# Convert states to a torch tensor (1 byte per node state to save memory).
	# The states are one-hot encoded later on for each batch separately.
	X = torch.from_numpy(X)

	# Truth values (sources) in torch format.
	y = torch.from_numpy(y).long()

	# Count number of simulation runs with only one infected node.
	# We use NumPy here since PyTorch would need much more memory for this.
	print(f'Number of sim. with only one inf. node: {(np.count_nonzero(X.numpy(), axis=1) == 1).sum()}')

	# Move tensors to GPU (if available), otherwise they are on CPU.
	X = X.to(device)
	y = y.to(device)
	edge_index = edge_index.to(device)
	if weights is not None:
		weights = weights.to(device)

	# =========================================================
	# LOAD TRAINING DATA --------------------------------------
	# =========================================================

	# Load the binary files with states and labels.
	# They are needed for SME and MCMF below (and are only moved to the GPU there, if available).
	Xtrain = np.fromfile(dirname + "/states.bin", dtype=np.int8).reshape(p["SIM_PER_SEED"] * n_nodes, n_nodes)

	# Convert states to a torch tensor (1 byte per node state to save memory).
	# The states are one-hot encoded later on for each batch separately.
	Xtrain = torch.from_numpy(Xtrain)

	# =========================================================
	# FEATURE AUGMENTATION ------------------------------------
	# =========================================================

	# Compute normalized graph Laplacian.
	# L_norm = nx.normalized_laplacian_matrix(G)

	# Get the first k eigenvectors of norm. graph Laplacian.
	# _, eigenvectors = eigsh(L_norm, k=5, which='SM')

	# Compute centrality measures.
	bc = nx.betweenness_centrality(G)
	cc = nx.closeness_centrality(G)

	# Compute local clustering coefficients.
	lc = nx.clustering(G)

	# Organize new features in nested list.
	features = [[G.degree[n] for n in sorted(G.nodes)], [bc[n] for n in sorted(G.nodes)], [cc[n] for n in sorted(G.nodes)], [lc[n] for n in sorted(G.nodes)]]

	# Add eigenvectors to features list.
	# features.extend(eigenvectors.T.tolist())

	# Count number of features so that we can "soft-code" the
	# number of input features when we initialize the model.
	num_feat = len(features)

	# Reshape new features.
	features = list(zip(*features))
	features = torch.tensor(features).to(device)

	# =========================================================
	# MODEL SETUP ---------------------------------------------
	# =========================================================

	# Conditionally set the number of input features
	# (depending on whether we do feature augmentation or not).
	num_node_features = (3 + num_feat) if p["FEATURE_AUGMENTATION"] else 3

	# Initialize the model architecture.
	if model_name == "DONG":
		model = DONG(p["LAYERS"], num_node_features, p["HIDDEN_CHANNELS"], n_nodes, p["DROPOUT_RATE"]).to(device)
	elif model_name == "SHAH":
		model = SHAH(p["LAYERS"], num_node_features, p["HIDDEN_CHANNELS"], n_nodes, p["DROPOUT_RATE"], batch_norm=p["BATCH_NORMALIZATION"], skip=p["SKIP"], activation=p["ACTIVATION"]).to(device)
	elif model_name == "HADDAD":
		model = HADDAD(p["LAYERS"], num_node_features, p["HIDDEN_CHANNELS"], n_nodes, p["DROPOUT_RATE"], p["AGGREGATION"]).to(device)
	elif model_name == "MLP":
		model = MLP(p["LAYERS"], num_node_features, p["HIDDEN_CHANNELS"], n_nodes, p["DROPOUT_RATE"]).to(device)
	elif model_name == "MLPGLOBAL":
		model = MLPGlobal(p["LAYERS"], num_node_features, p["HIDDEN_CHANNELS"], n_nodes, p["DROPOUT_RATE"]).to(device)
	elif model_name == "IGCN":
		model = IGCN(p["LAYERS"], num_node_features, p["HIDDEN_CHANNELS"], n_nodes, p["DROPOUT_RATE"]).to(device)
	else:
		raise ValueError(f"Unknown model: {model_name}")

	# Load trained model weights from file.
	model.load_state_dict(torch.load(dirname + '/model_weights.pth', weights_only=True))

	# Turn-off training mode for all layers where it is relevant.
	model.eval()

	# =========================================================
	# INFERENCE -----------------------------------------------
	# =========================================================

	# Number of test examples.
	# NOTE: we purposefully do NOT take the SIM_PER_SEED out of the dict p.
	n = n_nodes * SIM_PER_SEED

	# Precompute resistance matrix once for the graph.
	# The graph never changes in our setting, so this is ok.
	adj = torch.from_numpy(nx.to_numpy_array(G, weight=None))
	resistance_criterion = ResistanceLoss(adj)

	# Sparse version of the adjacency matrix for the Jordan center and betweenness centrality.
	adj_sparse = csr_array(adj.numpy())

	# NOTE on the timing of GNN, SME, and MCS: the average time per inference run only
	# covers the preparation of the batches and the computation of the scores. It does
	# not cover the evaluation measures and the writing of results to files. One-off
	# preparations of the graph (GNN) or training data (SME and MCS) are reported separately.

	# =========================================================
	# GNN -----------------------------------------------------

	if "GNN" in METHODS:

		# Measure start time of the one-off preparations.
		start_time = get_time()

		# Hand over the graph to the model (it is the same for all snapshots).
		model.set_graph(edge_index, weights)

		# How much time did the one-off preparations take?
		setup_time = get_time() - start_time

		# Initialize the time spent on inference (in seconds).
		elapsed = 0.0

		# Dictionary to store results in.
		res_gnn = dict.fromkeys(["top-1","top-3","top-5","aed","arr","css","sru1","sru2"], 0.0)
		
		# Create a DataLoader for the test indices.
		test_indices = torch.arange(n)
		test_loader = DataLoader(test_indices, batch_size=batch_size, shuffle=False)
		
		# Open txt file for results.
		with open(dirname + '/inference/results_GNN.txt', 'w') as resfile:
			model.eval()
			with torch.no_grad():
				for idx in test_loader:
					# Measure start time.
					start_time = get_time()
					# Get batch size (last batch may be smaller).
					B = idx.size(0)
					# Get node feature matrices: (batch_size, n_nodes, 3).
					x = one_hot_states(X[idx])
					# Augment with additional features if setup is like that.
					if p["FEATURE_AUGMENTATION"]:
						# Replicate the features for each snapshot and add them as new columns.
						x = torch.cat((x, features.expand(B, -1, -1)), dim=2)
					# Forward pass.
					out = model(x)
					# Add time spent on current batch.
					elapsed += get_time() - start_time
					# Write output and update metrics per example.
					# Note: this is not per batch, but per example within the batch, which is necessary for the update function.
					for i in range(B):
						pred = out[i].unsqueeze(0).cpu()
						label = y[idx[i]]
						resfile.write(', '.join(map(str, pred.flatten().tolist())) + '\n')
						update(label, G, pred, res_gnn, resfile, resistance_criterion=resistance_criterion)

		# Write to file.
		with open(f"{dirname}/inference/times.txt", "w") as f:
			f.write(f"Average (GNN): {elapsed / n}\n")
			f.write(f"Setup (GNN): {setup_time}\n")

		# Divide all values in results dict by size of test dataset (= averaging).
		res_gnn = {key: value/n for key, value in res_gnn.items()}

		# Print results to console.
		print('============================')
		print(f'{model_name} RESULTS')
		print_results(res_gnn)
		print(f"Average time per inference run: {elapsed / n:.6f} seconds")
		print(f"One-off setup time: {setup_time:.6f} seconds")

	# =========================================================
	# RANDOM --------------------------------------------------

	if "RANDOM" in METHODS:

		# Dictionary to store results in.
		res_random = dict.fromkeys(["top-1","top-3","top-5","aed","arr"], 0.0)

		# Open txt file for results.
		with open(dirname + '/inference/results_RANDOM.txt', 'w') as resfile:
			# Iterate over data in test dataset and apply random baseline.
			for idx in range(n):
				# Get the node states for the current test data point.
				states_current = X[idx]
				# We need to get indices of infection subgraph, as only these nodes can be the source.
				inf_rec = (states_current != 0).argwhere().flatten().tolist()
				# Initialize tensor with neg. infinity values (susceptible nodes cannot be the source).
				out = torch.full((1, n_nodes), -float('inf'))
				# Assign the same score to all nodes of the inf. subgraph. The evaluation measures
				# break ties randomly (or use the average rank), as for the other baselines.
				out[:,inf_rec] = 0.0
				# Update evaluation measures in dict.
				update(y[idx], G, out, res_random, resfile, distr=False)

		# Divide all values in results dict by size of test dataset (= averaging).
		res_random = {key: value/n for key, value in res_random.items()}

		# Print results to console.
		print('============================')
		print('RANDOM RESULTS')
		print_results(res_random, distr=False)

	# =========================================================
	# JORDAN CENTER -------------------------------------------

	if "JORDAN" in METHODS:

		# Dictionary to store results in.
		res_jordan = dict.fromkeys(["top-1","top-3","top-5","aed","arr"], 0.0)

		# Open txt file for results.
		with open(dirname + '/inference/results_JORDAN.txt', 'w') as resfile:
			# Iterate over data in test dataset and apply Jordan center method.
			for idx in range(n):
				# Get the node states for the current test data point.
				states_current = X[idx]
				# We need to get indices of infection subgraph for Jordan center method.
				inf_rec = (states_current != 0).argwhere().flatten().tolist()
				# Apply Jordan center method (Zhu & Ying).
				# With 'inf_rec' we provide the nodes of the infected subgraph.
				out = jordan_center(adj_sparse, inf_rec)
				# Update evaluation measures in dict.
				update(y[idx], G, out, res_jordan, resfile, distr=False)

		# Divide all values in results dict by size of test dataset (= averaging).
		res_jordan = {key: value/n for key, value in res_jordan.items()}

		# Print results to console.
		print('============================')
		print('JORDAN CENTER RESULTS')
		print_results(res_jordan, distr=False)

	# =========================================================
	# DEGREE CENTRALITY ---------------------------------------

	if "DEGREE" in METHODS:

		# Dictionary to store results in.
		res_degree = dict.fromkeys(["top-1","top-3","top-5","aed","arr"], 0.0)

		# Open txt file for results.
		with open(dirname + '/inference/results_DEGREE.txt', 'w') as resfile:
			# Iterate over data in test dataset and apply degree centrality.
			for idx in range(n):
				# Get the node states for the current test data point.
				states_current = X[idx]
				# We need to get indices of infection subgraph for this method.
				inf_rec = (states_current != 0).argwhere().flatten().tolist()
				# Compute degree centrality values.
				out = degree_center(G, inf_rec)
				# Update evaluation measures in dict.
				update(y[idx], G, out, res_degree, resfile, distr=False)

		# Divide all values in results dict by size of test dataset (= averaging).
		res_degree = {key: value/n for key, value in res_degree.items()}

		# Print results to console.
		print('============================')
		print('DEGREE CENTRALITY RESULTS')
		print_results(res_degree, distr=False)

	# =========================================================
	# BETWEENNESS CENTRALITY ----------------------------------

	if "BETWEENNESS" in METHODS:

		# Dictionary to store results in.
		res_btw = dict.fromkeys(["top-1","top-3","top-5","aed","arr"], 0.0)

		# Open txt file for results.
		with open(dirname + '/inference/results_BETWEENNESS.txt', 'w') as resfile:
			# Iterate over data in test dataset and apply betweenness centrality.
			for idx in range(n):
				# Get the node states for the current test data point.
				states_current = X[idx]
				# We need to get indices of infection subgraph for this method.
				inf_rec = (states_current != 0).argwhere().flatten().tolist()
				# Compute betweenness centrality values.
				out = betweenness_center(adj_sparse, inf_rec)
				# Update evaluation measures in dict.
				update(y[idx], G, out, res_btw, resfile, distr=False)

		# Divide all values in results dict by size of test dataset (= averaging).
		res_btw = {key: value/n for key, value in res_btw.items()}

		# Print results to console.
		print('============================')
		print('BETWEENNESS CENTRALITY RESULTS')
		print_results(res_btw, distr=False)

	# =========================================================
	# SOFT MARGIN ESTIMATOR (ANTULOV-FANTULIN ET AL.) ---------

	if "SME" in METHODS:

		# Measure start time of the one-off preparations.
		start_time = get_time()

		# To speed up computations of SME, we already transform training data
		# into a 2D tensor that encodes with (0/1) which nodes are infected or
		# recovered and which are not (state 0 = susceptible).
		Xtrain_mask = (Xtrain.to(device) != 0).float()

		# Similarly, to speed up the procedure, we compute the rowsums.
		# This returns the number of infected and recovered nodes per training outbreak.
		Xtrain_mask_sum = Xtrain_mask.sum(dim=1)

		# Possible hyperparamter values a^2.
		a_sq = torch.tensor([(0.5**i)**2 for i in range(1, 16)]).to(device)

		# How much time did the one-off preparations take?
		setup_time = get_time() - start_time

		# Initialize the time spent on inference (in seconds).
		elapsed = 0.0

		# Dictionary to store results in.
		res_sme = dict.fromkeys(["top-1","top-3","top-5","aed","arr","css","sru1","sru2"], 0.0)

		# Create a DataLoader for the test indices.
		test_loader = DataLoader(torch.arange(n), batch_size=batch_size, shuffle=False)

		# Open txt file for results.
		with open(dirname + '/inference/results_SME.txt', 'w') as resfile:
			for idx in test_loader:
				# Measure start time.
				start_time = get_time()
				# Get batch size
				B = idx.size(0)
            	# Stack test examples into a batch: (B, n_nodes, 3)
				states_batch = one_hot_states(X[idx])

            	# Single batched call instead of B individual calls
				outs = soft_margin(Xtrain_mask, Xtrain_mask_sum, states_batch, a_sq) # outs: (B, 1, n_nodes)
				# Add time spent on current batch.
				elapsed += get_time() - start_time

				# The evaluation is done on the CPU.
				outs, states_batch = outs.cpu(), states_batch.cpu()

				# Use update function for each example separately.
				for i in range(B):
					out = outs[i]  # (1, n_nodes)
					susceptible = (states_batch[i, :, 0] == 1.0)
					resfile.write(', '.join(map(str, out.flatten().tolist())) + '\n')
					out[:, susceptible] = -float('inf')
					update(y[idx[i]], G, out, res_sme, resfile, resistance_criterion=resistance_criterion)

		# Write to file.
		with open(f"{dirname}/inference/times.txt", "a") as f:
			f.write(f"Average (SME): {elapsed / n}\n")
			f.write(f"Setup (SME): {setup_time}\n")

		# Divide all values in results dict by size of test dataset (= averaging).
		res_sme = {key: value/n for key, value in res_sme.items()}

		# Print results to console.
		print('============================')
		print('SOFT MARGIN RESULTS')
		print_results(res_sme)
		print(f"Average time per inference run: {elapsed / n:.6f} seconds")
		print(f"One-off setup time: {setup_time:.6f} seconds")

	# =========================================================
	# SIMULATION-BASED NODE PROBABILITIES (STERCHI ET AL.) ----

	if "MCS" in METHODS:

		# Measure start time of the one-off preparations.
		start_time = get_time()

		# First store number of training examples and number of nodes.
		n_sim, n_nodes = Xtrain.shape

		# Here we compute the number of training examples per seed node.
		n_per_node = int(n_sim / n_nodes)

		# Sum up counts per source node (one source node at a time to save memory).
		node_state_probs = torch.stack([one_hot_states(runs).sum(dim=0) for runs in Xtrain.to(device).split(n_per_node)])
		# Add-1 smoothing.
		# This is necessary for small samples as some nodes may never be observed in one
		# of the states which would lead to a node state probability of 0.
		node_state_probs += 1
		# Subtract the 1 from diagonal of "susceptible" slice.
		# Why? Cause the source nodes should have zero prob. of being susceptible.
		node_state_probs[:, :, 0] -= torch.eye(n_nodes, device=node_state_probs.device)
		# Normalize along last dimension to get probabilities.
		node_state_probs = node_state_probs / node_state_probs.sum(dim=2, keepdim=True)
		# Log-probabilities. The zero probabilities from above (source node is susceptible) would
		# give -inf, which cannot be used in a matrix product. We set them to 0 here, because
		# mcs_mean_field() rules out susceptible nodes as sources anyway.
		node_state_logprobs = torch.nan_to_num(torch.log(node_state_probs), neginf=0.0)

		# How much time did the one-off preparations take?
		setup_time = get_time() - start_time

		# Initialize the time spent on inference (in seconds).
		elapsed = 0.0

		# Dictionary to store results in.
		res_mcs = dict.fromkeys(["top-1","top-3","top-5","aed","arr","css","sru1","sru2"], 0.0)

		# Create a DataLoader for the test indices.
		test_loader = DataLoader(torch.arange(n), batch_size=batch_size, shuffle=False)

		# Open txt file for results.
		with open(dirname + '/inference/results_MCS.txt', 'w') as resfile:
			for idx in test_loader:
				# Measure start time.
				start_time = get_time()
				B = idx.size(0)
				# Stack test examples into a batch: (B, n_nodes, 3)
				states_batch = one_hot_states(X[idx])
				# Single batched call instead of B individual calls
				outs = mcs_mean_field(node_state_logprobs, states_batch)
				# outs: (B, 1, n_nodes)
				# Add time spent on current batch.
				elapsed += get_time() - start_time

				# The evaluation is done on the CPU.
				outs, states_batch = outs.cpu(), states_batch.cpu()

				for i in range(B):
					out = outs[i]  # (1, n_nodes)
					susceptible = (states_batch[i, :, 0] == 1.0)
					resfile.write(', '.join(map(str, out.flatten().tolist())) + '\n')
					out[:, susceptible] = -float('inf')
					update(y[idx[i]], G, out, res_mcs, resfile, resistance_criterion=resistance_criterion)

		# Write to file.
		with open(f"{dirname}/inference/times.txt", "a") as f:
			f.write(f"Average (MCMF): {elapsed / n}\n")
			f.write(f"Setup (MCMF): {setup_time}\n")

		# Divide all values in results dict by size of test dataset (= averaging).
		res_mcs = {key: value/n for key, value in res_mcs.items()}

		# Print results to console.
		print('============================')
		print('MCS MEAN-FIELD RESULTS')
		print_results(res_mcs)
		print(f"Average time per inference run: {elapsed / n:.6f} seconds")
		print(f"One-off setup time: {setup_time:.6f} seconds")

	# =========================================================
	# SETTINGS ------------------------------------------------

	# Write settings of the inference run to file. This needs to be the last step, since
	# run_all.sh uses this file to check whether an inference run has been completed.
	settings = {
		"BETA": BETA,
		"SIGMA": SIGMA,
		"SIM_PER_SEED": SIM_PER_SEED,
		"TEST_SEED": args.test_seed,
		"METHODS": METHODS,
		"DEVICE": get_device_name()
	}
	with open(dirname + '/inference/settings.yaml', 'w') as outfile:
		yaml.dump(settings, outfile)
