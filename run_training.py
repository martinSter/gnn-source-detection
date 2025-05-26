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
import matplotlib.pyplot as plt
from sys import argv
from pathlib import Path
from subprocess import check_output
from random import getrandbits

from nwk import import_nwk, create_nwk
from dataset import EpiDataset
from model import GCN, GCNSkip
from evaluate import update, print_results
from benchmarks import jordan_center
from utils import one_hot, EarlyStopper, plot_train_valid_curves

from sklearn.model_selection import train_test_split
from torch_geometric.loader import DataLoader
from torch_geometric.utils.convert import from_networkx
import torch.nn.functional as F

# Important parameters
p = {
	"BETA": 8.0,
	"NU": 1.0,
	"T": 0.10,
	"SIM_PER_SEED": 500,
	"NEPOCHS": 500,
	"LEARNING_RATE": 0.005,
	"BATCH_SIZE": 128,
	# Since I have not implemented callbacks, it's slightly risky to use too large of a patience.
    "PATIENCE": 5,
	"LAYERS": 4,
	"HIDDEN_CHANNELS": 75
}

if __name__ == "__main__":

	# Check that number of arguments is correct
	if len(argv) != 2:
		print('usage: python3 run_training.py [config file]')
		exit()

	# Load graph config info from YAML file
	with open(sys.argv[1], "r") as fp:
		args = yaml.safe_load(fp)

	# Create a subdirectory for results and network file based on Linux timestamp
	dirname = 'data/results_' + str(int(time.time()))
	os.makedirs(dirname)

	# =========================================================
	# INPUT GRAPH ---------------------------------------------
	# =========================================================

	# Create network or load empirical network
	G = create_nwk(args)

	# Compute graph statistics
	n_nodes = G.number_of_nodes()
	n_edges = G.number_of_edges()
	avg_deg = np.mean([v for k, v in G.degree()])
	g_diame = nx.diameter(G.subgraph(max(nx.connected_components(G), key=len)).copy())

	# Add to dict with parameters
	p["GRAPH"] = args["graph"]
	p["GRAPH_SIZE"] = n_nodes

	# Export YAML file with import configuration parameters
	# so that it can be imported during the inference phase.
	with open(dirname + '/config.yaml', 'w') as outfile:
		yaml.dump(p, outfile)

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
	out = check_output(['sir/sir', dirname + "/graph.csv", str(p["BETA"] / p["NU"]), str(p["T"] / p["NU"]), str(p["SIM_PER_SEED"]), str(getrandbits(64))])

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
	y = torch.tensor(list(map(int, a[:len(a)-3][::2])), dtype=torch.int64)

	# Node feature tensor
	X = torch.tensor([[one_hot(3, q) for q in list(map(int, s))] for s in a[:len(a)-3][1::2]], dtype=torch.float32)

	# Count number of simulation runs with only one infected node
	print(f'#Sim. one inf. node: {(X[:,:,0].sum(dim=1) == n_nodes-1).sum()}')

	# Store simulation results in numpy format
	# For the sources, we only want every other element starting with the first one ([::2])
	# For the states, we only want every other element starting with the second ([1::2])
	torch.save(y, dirname + "/y.pt")
	torch.save(X, dirname + "/X.pt")

	# =========================================================
	# TRAIN-VALID SPLIT AND MINI-BATCHES ----------------------
	# =========================================================

	# Tensor of indices that are used in train_test_split ([0, ..., len(dataset)]).
	indices = torch.arange(n_nodes * p["SIM_PER_SEED"])
	# Sample the indices for stratified train-valid split.
	train_indices, valid_indices = train_test_split(indices, test_size=1/10, stratify=y)

	print('============================')
	print(f'Training examples: {len(train_indices)}')
	print(f'Validation examples: {len(valid_indices)}')

	# Create the mini-batches
	# Why do we create mini-batches for validation set too?
	# Because we can then use the test() function for both the training and the validation set.
	train_loader = DataLoader(train_indices, batch_size=p["BATCH_SIZE"], shuffle=True)
	valid_loader = DataLoader(valid_indices, batch_size=p["BATCH_SIZE"], shuffle=False)

	# =========================================================
	# TRAINING ------------------------------------------------
	# =========================================================

	# Initialize the model architecture
	#model = GCN(num_node_features=3, hidden_channels=64, num_classes=n_nodes)
	model = GCNSkip(num_layers=p["LAYERS"], num_node_features=3, hidden_channels=p["HIDDEN_CHANNELS"], num_classes=n_nodes)

	# Print model to console
	print('============================')
	print(model)

	# Specify optimizer and learning rate
	optimizer = torch.optim.Adam(model.parameters(), lr=p["LEARNING_RATE"])

	#X_fa = torch.zeros(int(n_nodes * p["SIM_PER_SEED"]), n_nodes, 1)

	#for idx in range(int(n_nodes * p["SIM_PER_SEED"])):
	#	states_current = X[idx,:,:]
	#	inf_rec = (states_current[:,0] == 0.0).argwhere().flatten().tolist()
	#	X_fa[idx,:,:] = torch.transpose(jordan_center(G, inf_rec), 0, 1)

	#X = torch.cat((X, X_fa), dim=2)
	#X[X == -float('inf')] = 0
	#print(X.shape)
	#print(X[0,:,:])

	# Weights for loss function
	#new = n_nodes - X[:,:,0].sum(dim=1)
	#weights = np.add.reduceat(new, np.arange(0, int(n_nodes * p["SIM_PER_SEED"]), p["SIM_PER_SEED"])) / p["SIM_PER_SEED"]

	# Training function
	def train(loader):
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
	def test(loader):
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
	early_stopper = EarlyStopper(patience=p["PATIENCE"], min_delta=0)

	# Emtpy lists for results
	list_train_res = []
	list_valid_res = []

	print('============================')

	# Actual training (iteration over epochs)
	for epoch in range(1, p["NEPOCHS"] + 1):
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
		# Checky if we stop training early
		if early_stopper.early_stop(valid_res[1]):
			break

	# Plot training curves
	plot_train_valid_curves(list_train_res, list_valid_res, dirname)

	# Save model weights
	torch.save(model.state_dict(), dirname + '/model_weights.pth')

	# -----------------------------------------------------------------
	'''
	# Dictionary to store results in.
	res_gnn = dict.fromkeys(["top-1","top-3","top-5","aed","arr"], 0.0)

	# Open txt file for results
	with open(dirname + '/GNN1.txt', 'w') as resfile:
		# Iterate over data in test dataset to compute model predictions.
		for idx in range(n_nodes * p["SIM_PER_SEED"]):
			# Get the one-hot encoded states for the current test data point.
			states_current = X[idx,:,:]
			# We need to get indices of susceptible nodes.
			susceptible = (states_current[:,0] == 1.0)
			# Forward pass to compute model predictions.
			out = model(states_current, edge_index, torch.zeros(n_nodes, dtype=torch.int64))
			# Set susceptible nodes to neg. infinity such that they
			# are not considered as sources.
			out[:,susceptible] = -float('inf')
			# Update evaluation measures in dict.
			update(y[idx], G, out, res_gnn, resfile)

	# Divide all values in results dict by size of test dataset (= averaging).
	res_gnn = {key: value/(n_nodes * p["SIM_PER_SEED"]) for key, value in res_gnn.items()}

	# Print results to console.
	print('============================')
	print('GNN RESULTS')
	print_results(res_gnn)

	# Dictionary to store results in.
	res_gnn = dict.fromkeys(["top-1","top-3","top-5","aed","arr"], 0.0)

	# Open txt file for results
	with open(dirname + '/GNN2.txt', 'w') as resfile:
		# Iterate over data in test dataset to compute model predictions.
		for idx in range(n_nodes * p["SIM_PER_SEED"]):
			# Get the one-hot encoded states for the current test data point.
			states_current = X[idx,:,:]
			# Forward pass to compute model predictions.
			out = model(states_current, edge_index, torch.zeros(n_nodes, dtype=torch.int64))
			# Update evaluation measures in dict.
			update(y[idx], G, out, res_gnn, resfile)

	# Divide all values in results dict by size of test dataset (= averaging).
	res_gnn = {key: value/(n_nodes * p["SIM_PER_SEED"]) for key, value in res_gnn.items()}

	# Print results to console.
	print('============================')
	print('GNN RESULTS (without making susceptible impossible)')
	print_results(res_gnn)
	'''
