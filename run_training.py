# -------------------------------------------------------------
# Wrapper for GNN-based source detection
# -------------------------------------------------------------

# Import libraries
import os
import sys
import yaml
import time
import argparse
import json
import torch
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from sys import argv
from pathlib import Path
from subprocess import check_output
from random import getrandbits, randint

from nwk import import_nwk, create_nwk
from model import GNN
from evaluate import top_k, scoring_rules
from utils import one_hot, EarlyStopper, plot_train_valid_curves

from scipy.sparse.linalg import eigsh
from sklearn.model_selection import train_test_split
from sklearn.metrics import brier_score_loss
from torch_geometric.loader import DataLoader
from torch_geometric.utils.convert import from_networkx
import torch.nn.functional as F

if __name__ == "__main__":

	# Setup argument parser
	parser = argparse.ArgumentParser()

	# First argument: network config file
	parser.add_argument(
		'--nwk',
		type=str,
		required=True,
		help='config file'
	)

	# Second argument: JSON dict with parameters (both GNN architecture and epidemic)
	parser.add_argument(
		'--params',
		type=json.loads,
		required=True,
		help='input parameters'
	)

	# Third argument: seed to reproduce same training data for given epi. parameters/network
	parser.add_argument(
		'--seed',
		type=str,
		required=True,
		help='seed'
	)

	# Parse the arguments
	args = parser.parse_args()

	# Load graph config info from YAML file
	with open(args.nwk, "r") as fp:
		nwk_args = yaml.safe_load(fp)

	# Create a subdirectory for results and network file based on Linux timestamp
	dirname = 'data/results_' + str(int(time.time())) + str(randint(1000, 9999))
	os.makedirs(dirname)

	# =========================================================
	# INPUT GRAPH ---------------------------------------------
	# =========================================================

	# Create network or load empirical network
	G = create_nwk(nwk_args)

	# Compute graph statistics
	n_nodes = G.number_of_nodes()
	n_edges = G.number_of_edges()
	avg_deg = np.mean([v for k, v in G.degree()])
	g_diame = nx.diameter(G.subgraph(max(nx.connected_components(G), key=len)).copy())

	# Add to dict with parameters
	args.params["GRAPH"] = nwk_args["graph"]
	args.params["GRAPH_SIZE"] = n_nodes

	# Export YAML file with import configuration parameters
	# so that it can be imported during the inference phase.
	with open(dirname + '/config.yaml', 'w') as outfile:
		yaml.dump(args.params, outfile)

	# Print stats to console
	print('============================')
	print(f'Number of nodes: {n_nodes}')
	print(f'Number of edges: {n_edges}')
	print(f'Average degree: {avg_deg}')
	print(f'Diameter (LCC): {g_diame}')

	# Write graph to directory from which it will be loaded to create dataset
	nx.write_edgelist(G, dirname + "/graph.csv", data=False)

	# Adjacency info in the format that PyG model expects
	edge_index = from_networkx(G).edge_index

	# =========================================================
	# TRAINING DATA -------------------------------------------
	# =========================================================

	# Simulate outbreaks (call to C code in /sir):
	# This simulates a continuous-time SIR model with exponentially distributed
	# times until infection (per link) and exponentially distributed time until
	# recovery. The recovery rate is by default set to 1 and we only need to 
	# provide the infection rate beta. For a different recovery rate nu, we can
	# just provide a modified beta (beta = intended beta / nu) and T 
	# (T = intended T / nu). For example, with beta=2 and nu=0.5, we provide 
	# the C code the value beta = 2/0.5 = 4.
	out = check_output(['sir/sir', dirname + "/graph.csv", str(args.params["BETA"] / args.params["NU"]), str(args.params["T"] / args.params["NU"]), str(args.params["SIM_PER_SEED"]), args.seed])

	# Decode the C output
	a = out.decode().split('\n')

	# Print avg. outbreak size and R0 to console.
	# The average outbreak size is given in the third to last list element.
	# The average R0 is given in the second to last list element.
	# The last list element is always an empty string ('').
	print('============================')
	print(a[len(a)-3])
	print(a[len(a)-2])

	# Truth values (sources)
	# For the sources, we only want every other element starting with the first one ([::2])
	y = torch.tensor(list(map(int, a[:len(a)-3][::2])), dtype=torch.int64)

	# Node feature tensor
	# For the states, we only want every other element starting with the second ([1::2])
	X = torch.tensor([[one_hot(3, q) for q in list(map(int, s))] for s in a[:len(a)-3][1::2]], dtype=torch.float32)

	# Count number of simulation runs with only one infected node
	print(f'#Sim. one inf. node: {(X[:,:,0].sum(dim=1) == n_nodes-1).sum()}')

	# Store simulation results in pytorch format
	torch.save(y, dirname + "/y.pt")
	torch.save(X, dirname + "/X.pt")

	# =========================================================
	# FEATURE AUGMENTATION ------------------------------------
	# =========================================================

	# Compute normalized graph Laplacian
	L_norm = nx.normalized_laplacian_matrix(G)

	# Get the first k eigenvectors of norm. graph Laplacian
	_, eigenvectors = eigsh(L_norm, k=5, which='SM')

	# Compute centrality measures
	bc = nx.betweenness_centrality(G)
	cc = nx.closeness_centrality(G)

	# Organize new features in nested list
	features = [[G.degree[n] for n in sorted(G.nodes)], [bc[n] for n in sorted(G.nodes)], [cc[n] for n in sorted(G.nodes)]]

	# Add eigenvectors to features list
	features.extend(eigenvectors.T.tolist())

	# Count number of features so that we can "soft-code" the
	# number of input features when we initialize the model.
	num_feat = len(features)

	# Reshape new features
	features = list(zip(*features))

	# =========================================================
	# TRAIN-VALID SPLIT AND MINI-BATCHES ----------------------
	# =========================================================

	# Tensor of indices that are used in train_test_split ([0, ..., len(dataset)]).
	indices = torch.arange(n_nodes * args.params["SIM_PER_SEED"])
	# Sample the indices for stratified train-valid-test split.
	train_indices, valid_indices = train_test_split(indices, test_size=3/10, stratify=y, random_state=42)
	valid_indices, test_indices = train_test_split(valid_indices, test_size=1/2, stratify=y[valid_indices], random_state=42)

	print('============================')
	print(f'Training examples: {len(train_indices)}')
	print(f'Validation examples: {len(valid_indices)}')
	print(f'Test examples: {len(test_indices)}')

	# Create the mini-batches
	# Why do we create mini-batches for validation set too?
	# Because we can then use the test() function for both the training and the validation set.
	train_loader = DataLoader(train_indices, batch_size=args.params["BATCH_SIZE"], shuffle=True)
	valid_loader = DataLoader(valid_indices, batch_size=args.params["BATCH_SIZE"], shuffle=False)

	# =========================================================
	# TRAINING ------------------------------------------------
	# =========================================================

	# Conditionally set the number of input features
	# (depending on whether we do feature augmentation or not).
	num_node_features = (3 + num_feat) if args.params["FEATURE_AUGMENTATION"] else 3

	# Initialize the model architecture
	model = GNN(
		num_preprocess_layers=args.params["PREPROCESSING_LAYERS"],
		embed_dim_preprocess=args.params["EMBED_DIM_PREPROCESS"],
		num_postprocess_layers=args.params["POSTPROCESSING_LAYERS"],
		num_conv_layers=args.params["LAYERS"],
		aggr=args.params["AGGREGATION"],
		num_node_features=num_node_features,
		hidden_channels=args.params["HIDDEN_CHANNELS"],
		num_classes=n_nodes,
		dropout_rate=args.params["DROPOUT_RATE"],
		batch_norm=args.params["BATCH_NORMALIZATION"],
		skip=args.params["SKIP"]
	)

	# Print model to console
	print('============================')
	print(model)

	# Specify optimizer and learning rate
	optimizer = torch.optim.Adam(model.parameters(), lr=args.params["LEARNING_RATE"], weight_decay=5e-4)

	# Training function
	def train(loader, augment_feat=None):
		# Turn-on training mode
		model.train()
		# Clear gradients
		optimizer.zero_grad()
		# Iterate over the training batches
		for idx in loader:
			# Batched edge_index (in order to mini-batch)
			batched_edge_index = torch.cat([edge_index + n_nodes * i for i in range(len(idx))], dim=1)
			# Stack node feature matrices along the first dimension
			x = X[idx].reshape((len(idx) * n_nodes, 3))
			# Feature augmentation if they have been provided
			if augment_feat is not None:
				# Replicate the features according to batch size (len(idx)).
				new_feat = torch.tensor(augment_feat * len(idx))
				# Add features as new columns
				x = torch.cat((x, new_feat), dim=1)
			# Batch vector assigning each node to specific training example
			batch = torch.repeat_interleave(torch.arange(len(idx)), n_nodes)
			# Perform a single forward pass
			out = model(x, batched_edge_index, batch)
			# Compute the loss
			loss = F.nll_loss(out, y[idx])
			# Backward pass
			loss.backward()
			# Gradient descent step
			optimizer.step()
			# Clear gradients
			optimizer.zero_grad()

	# Test function
	def test(loader, augment_feat=None):
		# Turn-off training mode for all layers where it is relevant
		model.eval()
		# Initialize number of correct predictions and loss to 0
		correct, loss = 0, 0
		# Evaluating the model with torch.no_grad() ensures that
		# no gradients are computed during test mode
		with torch.no_grad():
			# Iterate over batches
			for idx in loader:
				# Batched edge_index (in order to mini-batch)
				batched_edge_index = torch.cat([edge_index + n_nodes * i for i in range(len(idx))], dim=1)
				# Stack node feature matrices along the first dimension
				x = X[idx].reshape((len(idx) * n_nodes, 3))
				# Feature augmentation if they have been provided
				if augment_feat is not None:
					# Replicate the features according to batch size (len(idx)).
					new_feat = torch.tensor(augment_feat * len(idx))
					# Add features as new columns
					x = torch.cat((x, new_feat), dim=1)
				# Batch vector assigning each node to specific training example
				batch = torch.repeat_interleave(torch.arange(len(idx)), n_nodes)
				# Forward pass to compute model predictions
				out = model(x, batched_edge_index, batch)
				# Get the output class with highest probability
				pred = out.argmax(dim=1)
				# Add number of correct predictions in current batch to 'correct'
				correct += int((pred == y[idx]).sum())
				# Add up losses
				loss += F.nll_loss(out, y[idx], reduction='sum')
		# Return accuracy
		return correct / len(loader.dataset), loss / len(loader.dataset)

	# Initialize early stopping
	early_stopper = EarlyStopper(patience=args.params["PATIENCE"], min_delta=0)

	# Emtpy lists for results
	list_train_res = []
	list_valid_res = []

	# Initialize two variables so we can restore model with best validation loss.
	best_valid_loss = float('inf')
	best_model_state = None

	print('============================')

	# Actual training (iteration over epochs)
	for epoch in range(1, args.params["NEPOCHS"] + 1):
		# Train depending on whether features are augmented or not.
		if args.params["FEATURE_AUGMENTATION"]:
			# Train model
			train(train_loader, features)
			# Compute accuracy on train and test
			train_res = test(train_loader, features)
			valid_res = test(valid_loader, features)
		else:
			# Train model
			train(train_loader)
			# Compute accuracy on train and test
			train_res = test(train_loader)
			valid_res = test(valid_loader)
		# Append results to lists for plotting
		list_train_res.append(train_res)
		list_valid_res.append(valid_res)
		# Print results to console
		print(f'Epoch: {epoch:03d}, Train Acc: {train_res[0]:.4f}, Train Loss: {train_res[1]:.4f}, Val. Acc: {valid_res[0]:.4f}, Val. Loss: {valid_res[1]:.4f}')
		# If current validation loss is smaller than previously best loss,
		# then save model weights in best_model_state.
		if valid_res[1] < best_valid_loss:
			best_valid_loss = valid_res[1]
			best_model_state = model.state_dict()
		# Checky if we stop training early
		if early_stopper.early_stop(valid_res[1]):
			break

	# Plot training curves
	plot_train_valid_curves(list_train_res, list_valid_res, dirname)

	# Save model weights
	torch.save(best_model_state, dirname + '/model_weights.pth')

	# =========================================================
	# GENERALIZATION ERROR ------------------------------------
	# =========================================================

	# Initialize the model architecture
	model = GNN(
		num_preprocess_layers=args.params["PREPROCESSING_LAYERS"],
		embed_dim_preprocess=args.params["EMBED_DIM_PREPROCESS"],
		num_postprocess_layers=args.params["POSTPROCESSING_LAYERS"],
		num_conv_layers=args.params["LAYERS"],
		aggr=args.params["AGGREGATION"],
		num_node_features=num_node_features,
		hidden_channels=args.params["HIDDEN_CHANNELS"],
		num_classes=n_nodes,
		dropout_rate=args.params["DROPOUT_RATE"],
		batch_norm=args.params["BATCH_NORMALIZATION"],
		skip=args.params["SKIP"]
	)

	# Load trained model weights from file.
	model.load_state_dict(best_model_state)

	# Turn-off training mode.
	model.eval()

	# Empty list for results.
	test_results = []

	# Iterate over test data.
	for idx in test_indices:
		# Get the one-hot encoded states for the current test data point.
		states_current = X[idx,:,:]
		# Augment with additional features if setup is like that.
		if args.params["FEATURE_AUGMENTATION"]:
			states_current = torch.cat((states_current, torch.tensor(features)), dim=1)
		# Forward pass to compute model predictions.
		out = model(states_current, edge_index, torch.zeros(n_nodes, dtype=torch.int64))
		# Add top-5 accuracy to list.
		test_results.append(scoring_rules(G, out, y[idx], method="brier"))

	# Print generalization error/score to console.
	print(f'GENERALIZATION SCORE: {np.mean(test_results)}')
	print(f'GENERALIZATION SCORE (SEM): {np.std(test_results) / np.sqrt(len(test_results))}')

	# -----------------------------------------------------------------
