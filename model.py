import torch
import torch.nn.functional as F
from torch.nn import Linear, Sequential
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
	def __init__(self, num_preprocess_layers, num_postprocess_layers, num_conv_layers, num_node_features, hidden_channels, num_classes, dropout_rate):
		super(GCNSkip, self).__init__()

		# This code is partially inspired by code by Rodrigo Haddad:
		# https://github.com/rodrigohaddad/multiple-source-detector-gnn/tree/main

		# Save number of preprocessing and postprocessing layers in self.
		self.num_preprocess_layers = num_preprocess_layers
		self.num_postprocess_layers = num_postprocess_layers

		# Save num_conv_layers in self.
		self.num_conv_layers = num_conv_layers

		# Save num_classes in self.
		self.num_classes = num_classes

		# Save dropout rate in self.
		self.dropout_rate = dropout_rate

		# Embedding dimensionality of preprocessing layers.
		h = 10

		# Initialize lists for preprocessing, convolution, and postprocessing layers.
		self.preprocess = torch.nn.Sequential()
		self.convs = torch.nn.ModuleList()
		self.postprocess = torch.nn.Sequential()

		# Setup preprocessing if number of preproc. layers is larger than 0.
		if self.num_preprocess_layers > 0:
			# Add layers sequentially.
			for l in range(self.num_preprocess_layers):
				# Input size is different for first layer.
				in_features = num_node_features if l == 0 else h
				# Linear + ReLU combo.
				self.preprocess.append(Linear(in_features, h))
				self.preprocess.append(torch.nn.ReLU())

		# Create layers based on num_conv_layers.
		for l in range(self.num_conv_layers):
			# Input size is different for first layer (and this also depends on whether preprocessing is done or not).
			in_channels = num_node_features if (self.num_preprocess_layers == 0 and l == 0) else h if (self.num_preprocess_layers > 0 and l == 0) else hidden_channels
			# Append layer to list.
			self.convs.append(GraphConv(in_channels, hidden_channels))

		# Setup postprocessing if number of postproc. layers is larger than 0.
		if self.num_postprocess_layers > 0:
			# Add layers sequentially.
			for l in range(self.num_postprocess_layers):
				# Linear + ReLU combo.
				self.postprocess.append(Linear(hidden_channels, hidden_channels))
				self.postprocess.append(torch.nn.ReLU())

		# Add final linear layer (no matter whether we do other postprocessing or not).
		# Output channels must be 1.
		self.postprocess.append(Linear(hidden_channels, 1))
		self.postprocess.append(torch.nn.ReLU())

	def forward(self, x, edge_index, batch):

		# Preprocessing layers
		x = self.preprocess(x)

		# Iterate over graph convolution layers.
		# Note: this is different from preprocessing layers since we also
		# need to pass edge_index here. Thus, we make this a bit more explicite.
		for i, conv in enumerate(self.convs):
			# Graph convolution
			x = conv(x, edge_index)
			# Activation
			x = x.relu()
			# Dropout
			x = F.dropout(x, p=self.dropout_rate, training=self.training)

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
		x = self.postprocess(x).reshape((batch.unique().shape[0], self.num_classes))
		#x = self.lin(x).reshape((batch.unique().shape[0], self.num_classes))

		# Log-softmax
		x = F.log_softmax(x, dim=1)

		return x
