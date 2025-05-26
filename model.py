import torch
import torch.nn.functional as F
from torch.nn import Linear
from torch_geometric.nn.norm import BatchNorm
from torch_geometric.nn import GCNConv, GraphConv
from torch_geometric.nn import global_mean_pool, global_max_pool

class GCN(torch.nn.Module):
	def __init__(self, num_node_features, hidden_channels, num_classes):
		super(GCN, self).__init__()
		torch.manual_seed(12345)
		self.conv1 = GCNConv(num_node_features, hidden_channels)
		self.conv2 = GCNConv(hidden_channels, hidden_channels)
		self.conv3 = GCNConv(hidden_channels, hidden_channels)
		self.lin = Linear(hidden_channels, num_classes)

	def forward(self, x, edge_index, batch):
		# 1. Obtain node embeddings
		x = self.conv1(x, edge_index)
		x = x.relu()
		x = self.conv2(x, edge_index)
		x = x.relu()
		x = self.conv3(x, edge_index)

		# 2. Readout layer
		x = global_mean_pool(x, batch)

		# 3. Apply a final classifier
		x = F.dropout(x, p=0.5, training=self.training)
		x = self.lin(x)
		x = F.log_softmax(x, dim=1)
		return x

class GCNSkip(torch.nn.Module):
	def __init__(self, num_layers, num_node_features, hidden_channels, num_classes):
		super(GCNSkip, self).__init__()

		# This code is partially inspired by code by Rodrigo Haddad:
		# https://github.com/rodrigohaddad/multiple-source-detector-gnn/tree/main

		# Initialize lists for layers and activations.
		self.convs = torch.nn.ModuleList()

		# Save num_layers in self.
		self.num_layers = num_layers

		# Save num_classes in self.
		self.num_classes = num_classes

		# Create layers based on num_layers.
		for l in range(num_layers):
			# Input size is different for first layer.
			in_channels = num_node_features if l == 0 else hidden_channels
			# Append layer to list.
			self.convs.append(GraphConv(in_channels, hidden_channels))

		# Define linear layer.
		self.lin = Linear(hidden_channels, 1)
		# self.lin = Linear(hidden_channels, num_classes)

	def forward(self, x, edge_index, batch):

		# Iterate over layers.
		for i, conv in enumerate(self.convs):
			# Set up layer
			x = conv(x, edge_index)
			# If it is not the last conv layer...
			if i != self.num_layers - 1:
				# then add activation
				x = x.relu()
				# and some dropout.
				x = F.dropout(x, p=0.05, training=self.training)

		# Readout layer
		# x = global_mean_pool(x, batch)

		# Dropout
		x = F.dropout(x, p=0.2, training=self.training)

		# Linear layer
		# The x that the linear layer receives as input has
		# dimensions (batch_size * n_nodes, hidden_channels).
		# This tensor is then multiplied with a linear layer
		# that computes a weighted sum of the 32 embeddings for
		# each node separately. What results is a tensor of
		# dimensions (batch_size * n_nodes, 1). We have to
		# reshape this so we get a tensor of dimensions
		# (batch_size, n_nodes). The following log_softmax
		# function then normalizes row-wise.
		x = self.lin(x).reshape((batch.unique().shape[0], self.num_classes))
		# x = self.lin(x)

		# Log-softmax
		x = F.log_softmax(x, dim=1)

		return x
