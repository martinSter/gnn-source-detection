# -------------------------------------------------------------
# Wrapper for GNN-based source detection
# -------------------------------------------------------------

# Import libraries
import os
import sys
import time
import torch
import numpy as np
import networkx as nx
from sys import argv
from pathlib import Path
from subprocess import check_output
from random import getrandbits

from nwk import import_nwk, create_nwk
from dataset import EpiDataset
from model import GCN
from evaluate import update, print_results
from benchmarks import jordan_center

from torch_geometric.loader import DataLoader
from torch_geometric.utils.convert import from_networkx
import torch.nn.functional as F

# Important parameters
BETA = 1.3
NU = 1.0
T = 2.0
SIM_PER_SEED = 10
GRAPH_SIZE = 100
# GRAPH_TYPE
# HIDDEN_CHANNELS

# =========================================================

if __name__ == "__main__":

    # Check that number of arguments is correct
	if len(argv) != 2:
		print('usage: python3 run_inference.py [data directory]')
		exit()

	# Path to data directory
	dirname = 'data/' + argv[1]

	# =========================================================
	# INPUT GRAPH ---------------------------------------------
	# =========================================================

	# Create empty graph.
	G = nx.Graph()

	# Add nodes according to GRAPH_SIZE.
	# Why so complicated? If any node is an isolate, it won't be in
	# edgelist that we import below.
	G.add_nodes_from([v for v in range(GRAPH_SIZE)])

	# Load edgelist into numpy array and then convert the array to list of tuples.
	edges = np.genfromtxt(dirname + '/raw/graph.csv', delimiter=' ', dtype=np.int64)
	edges = list(map(tuple, edges))

	# Add edges to graph.
	G.add_edges_from(edges)

	# Convert the graph into PyTorch geometric
	pyg_graph = from_networkx(G)

	# Adjacency info in the format that PyG model expects
	edge_index = pyg_graph.edge_index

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
	out = check_output(['sir/sir', dirname + '/raw/graph.csv', str(BETA/NU), str(T/NU), str(SIM_PER_SEED), str(getrandbits(64))])

	# Decode the C output
	a = out.decode().split('\n')

	# Print avg. outbreak size to console
	# The average outbreak size is given in the second to last list element.
	# The last list element is always an empty string ('').
	print(a[len(a)-2])

	# Store simulation results in numpy format
	# For the sources, we only want every other element starting with the first one ([::2])
	# For the states, we only want every other element starting with the second ([1::2])
	sources = np.asarray(a[:len(a)-2][::2], dtype=np.int32)
	states  = np.array([np.array(list(map(int, list(s)))) for s in a[:len(a)-2][1::2]])

	# =========================================================
	# MODEL SETUP ---------------------------------------------
	# =========================================================

	# Initialize the model architecture.
	# WARNING: number of features is hardcoded for now.
	model = GCN(num_node_features=3, hidden_channels=64, num_classes=GRAPH_SIZE)

	# Load trained model weights from file.
	model.load_state_dict(torch.load(dirname + '/model_weights.pth', weights_only=True))

	# Turn-off training mode for all layers where it is relevant.
	model.eval()

	# =========================================================
	# INFERENCE -----------------------------------------------
	# =========================================================

	# Number of test data points.
	n = sources.size

	# Initialize array for one-hot encoded node states.
	states_onehot = np.zeros((n, GRAPH_SIZE, 3))

	# One-hot encoding of node states.
	for idx in range(n):
		states_current = states[idx]
		states_onehot[idx, np.arange(GRAPH_SIZE), states_current] = 1

	# Transform one-hot encoded states to torch tensor.
	states_onehot = torch.tensor(states_onehot, dtype=torch.float32)

	# =========================================================
	# GNN -----------------------------------------------------

	# Dictionary to store results in.
	res_gnn = dict.fromkeys(["top-1","top-3","top-5","aed","arr"], 0.0)

	# Iterate over data in test dataset to compute model predictions.
	for idx in range(n):
        # Get the one-hot encoded states for the current test data point.
		states_current = states_onehot[idx,:,:]
		# We need to get indices of susceptible nodes.
		susceptible = (states_current[:,0] == 1.0)
		# Forward pass to compute model predictions.
		out = model(states_current, edge_index, None)
		# Set susceptible nodes to neg. infinity such that they
		# are not considered as sources.
		out[:,susceptible] = -float('inf')
		# Update evaluation measures in dict.
		update(sources[idx], G, out, res_gnn)

	# Divide all values in results dict by size of test dataset (= averaging).
	res_gnn = {key: value/n for key, value in res_gnn.items()}

	# Print results to console.
	print('============================')
	print('GNN RESULTS')
	print_results(res_gnn)

	# =========================================================
	# JORDAN CENTER -------------------------------------------

	# Dictionary to store results in.
	res_jordan = dict.fromkeys(["top-1","top-3","top-5","aed","arr"], 0.0)

	# Iterate over data in test dataset and apply Jordan center method.
	for idx in range(n):
		# Get the one-hot encoded states for the current test data point.
		states_current = states_onehot[idx,:,:]
		# We need to get indices of infection subgraph for Jordan center method.
		inf_rec = (states_current[:,0] == 0.0)
		# Apply Jordan center method (Zhu & Ying).
		# With 'inf_rec.argwhere().flatten()' we provide the infected subgraph.
		out = jordan_center(G, inf_rec.argwhere().flatten().tolist())
		# Update evaluation measures in dict.
		update(sources[idx], G, out, res_jordan)

	# Divide all values in results dict by size of test dataset (= averaging).
	res_jordan = {key: value/n for key, value in res_jordan.items()}

	# Print results to console.
	print('============================')
	print('JORDAN CENTER RESULTS')
	print_results(res_jordan)

	# =========================================================
	# LOKHOV ET AL. -------------------------------------------



	# =========================================================
	# ANTULOV-FANTULIN ET AL. ---------------------------------
