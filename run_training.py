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

from sklearn.model_selection import train_test_split
from torch_geometric.loader import DataLoader
import torch.nn.functional as F

# Important parameters
BETA = 1.4
NU = 1.0
T = 2.0
SIM_PER_SEED = 20
GRAPH_SIZE = 1000
# GRAPH_TYPE
# HIDDEN_CHANNELS
NEPOCHS = 10
LEARNING_RATE = 0.005

if __name__ == "__main__":

    # Check that number of arguments is correct
	if len(argv) != 2:
		print('usage: python3 run_training.py [nwk file]')
		exit()

	# Create a subdirectory for results and network file based on Linux timestamp
	dirname = 'data/dataset_' + str(int(time.time())) + '/raw'
	os.makedirs(dirname)

	# =========================================================
	# INPUT GRAPH ---------------------------------------------
	# =========================================================

	# Create network or load empirical network
	# TODO: option to load an empirical network
	G = create_nwk("ER", [GRAPH_SIZE, 0.02])

	# Compute diameter of (largest connected component) of network
	diam = nx.diameter(G.subgraph(max(nx.connected_components(G), key=len)).copy())
	print(f'Diameter of largest connected component of graph: {diam}')

	 # Write graph to raw directory from which it will be loaded to create dataset
	nx.write_edgelist(G, dirname + "/graph.csv", data=False)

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
	out = check_output(['sir/sir', dirname + "/graph.csv", str(BETA/NU), str(T/NU), str(SIM_PER_SEED), str(getrandbits(64))])

	# Decode the C output
	a = out.decode().split('\n')

	# Print avg. outbreak size to console
	# The average outbreak size is given in the second to last list element.
	# The last list element is always an empty string ('').
	print(a[len(a)-2])

	# Store simulation results in numpy format
	# For the sources, we only want every other element starting with the first one ([::2])
	# For the states, we only want every other element starting with the second ([1::2])
	np.save(dirname + "/sources.npy", np.asarray(a[:len(a)-2][::2], dtype=np.int32))
	np.save(dirname + "/states.npy", np.array([np.array(list(map(int, list(s)))) for s in a[:len(a)-2][1::2]]))    

	# =========================================================
	# DATASET -------------------------------------------------
	# =========================================================

	# Build dataset for PyTorch Geometric framework
	dataset = EpiDataset(root=Path(dirname).parent, nsim=GRAPH_SIZE*SIM_PER_SEED)
	print('======================')
	print(f'Number of graphs: {len(dataset)}')
	print(f'Number of features: {dataset.num_features}')
	#print(f'Number of classes: {dataset.num_classes}') # For some reason, that takes a long time...

	# =========================================================
	# TRAIN-VALID SPLIT AND MINI-BATCHES ----------------------
	# =========================================================

	# Get all the labels so that we can use them for the stratified train-valid split.
	y = torch.cat([data.y for data in dataset])
	# List of indices that are used in train_test_split ([0, ..., len(dataset)]).
	indices = list(range(len(dataset)))
	# Sample the indices for stratified train-valid split.
	train_indices, valid_indices = train_test_split(indices, test_size=1/10, stratify=y)
	# Split the dataset into train and test set.
	train_dataset = dataset[train_indices]
	valid_dataset = dataset[valid_indices]

	print(f'Number of training graphs: {len(train_dataset)}')
	print(f'Number of validation graphs: {len(valid_dataset)}')

	# Create the mini-batches
	# Why do we create mini-batches for validation set too?
	# Because we can then use the test() function for both the training and the validation set.
	train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
	valid_loader = DataLoader(valid_dataset, batch_size=32, shuffle=False)

	# =========================================================
	# TRAINING ------------------------------------------------
	# =========================================================

	# Initialize the model architecture
	model = GCN(num_node_features=dataset.num_features, hidden_channels=64, num_classes=dataset.num_classes)
	print(model)

	# Specify optimizer and learning rate
	optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

	# Training function
	def train():
		model.train()
		# Iterate in batches over the training dataset
		for data in train_loader:
			# Perform a single forward pass
			out = model(data.x, data.edge_index, data.batch)
			# Compute the loss
			loss = F.nll_loss(out, data.y)
			# Backward pass
			loss.backward()
			# Gradient descent step
			optimizer.step()
			# Clear gradients
			optimizer.zero_grad()

	# Test function
	def test(dataset):
        # Turn-off training mode for all layers where it is relevant
		model.eval()
		# Initialize number of correct predictions and loss to 0
		correct, loss = 0, 0
		# Iterate over batches in dataset
		for data in dataset:
			# Forward pass to compute model predictions
			out = model(data.x, data.edge_index, data.batch)
			# Get the output class with highest probability
			pred = out.argmax(dim=1)
			#print(f'Prediction: {pred}')
			# Add number of correct predictions in current batch to 'correct'
			correct += int((pred == data.y).sum())
			# Add up losses
			loss += F.nll_loss(out, data.y)
		# Return accuracy
		return correct / len(dataset), loss / len(dataset)

	# Actual training (iteration over epochs)
	for epoch in range(1, NEPOCHS + 1):
		train()
		# Compute accuracy on train and test
		train_res = test(train_loader.dataset)
		valid_res = test(valid_dataset)
		# Print results to console
		print(f'Epoch: {epoch:03d}, Train Acc: {train_res[0]:.4f}, Train Loss: {train_res[1]:.4f}, Val. Acc: {valid_res[0]:.4f}, Val. Loss: {valid_res[1]:.4f}')

	# Save model weights
	torch.save(model.state_dict(), str(Path(dirname).parent) + '/model_weights.pth')