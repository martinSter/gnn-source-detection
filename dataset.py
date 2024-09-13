import os.path as osp
import numpy as np
import networkx as nx

import torch
from torch_geometric.data import Dataset, Data, download_url
from torch_geometric.utils.convert import from_networkx

class EpiDataset(Dataset):
	def __init__(self, root, nsim, transform=None, pre_transform=None, pre_filter=None):
		# Assign nsim to self
		self.nsim = nsim
		# Initialize parent class
		super(EpiDataset, self).__init__(root, transform, pre_transform, pre_filter)

	@property
	def raw_file_names(self):
		# What is expected in raw directory
		return ['graph.csv', 'sources.npy', 'states.npy']

	@property
	def processed_file_names(self):
		# What is expected in processed directory
		return ['data_' + str(i) + '.pt' for i in range(self.nsim)]

	def download(self):
		pass

	def process(self):
        	# Load data from raw directory
        	self.G = nx.read_edgelist(self.raw_paths[0])
        	self.sources = np.load(self.raw_paths[1])
        	self.states = np.load(self.raw_paths[2])
        	# Convert the graph into PyTorch geometric
        	pyg_graph = from_networkx(self.G)
        	# Build data objects in dataset
        	for idx in range(self.sources.size):
            		# Get node features (one-hot encoded)
            		node_feats = self._get_node_features(idx)
            		# Get adjacency info
            		edge_index = pyg_graph.edge_index
            		# Get labels (true sources)
            		label = self._get_labels(idx)
            		# Create data based on Data class
            		data = Data(x=node_feats, edge_index=edge_index, y=label)
			# Placeholder for pre_filter function
            		if self.pre_filter is not None and not self.pre_filter(data):
                		continue
			# Placeholder for pre_transform function
            		if self.pre_transform is not None:
                		data = self.pre_transform(data)
			# Save the data to disk (into processed directory)
            		torch.save(data, osp.join(self.processed_dir, f'data_{idx}.pt'))

	def _get_node_features(self, idx):
		# Get the states of current run
        	states = self.states[idx]
		# One-hot encoding
        	# WARNING: number of states is hardcoded for now
        	states_onehot = np.zeros((states.size, 3))
        	states_onehot[np.arange(states.size), states] = 1
        	return torch.tensor(states_onehot, dtype=torch.float32)

	def _get_labels(self, idx):
		label = np.asarray([self.sources[idx]])
		return torch.tensor(label, dtype=torch.int64)

	def len(self):
        	return len(self.processed_file_names)

	def get(self, idx):
        	data = torch.load(osp.join(self.processed_dir, f'data_{idx}.pt'))
        	return data
