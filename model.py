import torch
import torch.nn.functional as F
from torch.nn import Linear, Sequential
from torch_geometric.nn.norm import BatchNorm
from torch_geometric.nn import GCNConv, GraphConv

class GCNSkip(torch.nn.Module):
	def __init__(self, num_preprocess_layers, embed_dim_preprocess, num_postprocess_layers, num_conv_layers, num_node_features, hidden_channels, num_classes, dropout_rate, batch_norm):
		super(GCNSkip, self).__init__()

		# This code is partially inspired by code by Rodrigo Haddad:
		# https://github.com/rodrigohaddad/multiple-source-detector-gnn/tree/main

		# Save number of preprocessing and postprocessing layers in self.
		self.num_preprocess_layers = num_preprocess_layers
		self.num_postprocess_layers = num_postprocess_layers
		# Save embedding dimensionality of preprocessing layers.
		self.embed_dim_preprocess = embed_dim_preprocess

		# Save num_conv_layers in self.
		self.num_conv_layers = num_conv_layers
		# Save num_classes in self.
		self.num_classes = num_classes
		# Save dropout rate in self.
		self.dropout_rate = dropout_rate
		# Save boolean wrt batch normalization in self.
		self.batch_norm = batch_norm

		# Initialize lists for preprocessing, convolution, and postprocessing layers.
		self.preprocess = torch.nn.Sequential()
		self.convs = torch.nn.ModuleList()
		self.banor = torch.nn.ModuleList() # Batch normalization for graph conv. layers.
		self.activ = torch.nn.ModuleList() # Learnable (PReLU) activations for graph conv. layers.
		self.postprocess = torch.nn.Sequential()

		# -----------------------------------------------------------------------
		# PREPROCESSING LAYERS

		# Setup preprocessing if number of preproc. layers is larger than 0.
		if self.num_preprocess_layers > 0:
			# Add layers sequentially.
			for l in range(self.num_preprocess_layers):
				# Input size is different for first layer.
				in_features = num_node_features if l == 0 else self.embed_dim_preprocess
				# Linear + optional BN + PReLU combo.
				self.preprocess.append(Linear(in_features, self.embed_dim_preprocess))
				if self.batch_norm:
					self.preprocess.append(torch.nn.BatchNorm1d(self.embed_dim_preprocess))
				self.preprocess.append(torch.nn.PReLU())

		# -----------------------------------------------------------------------
		# CONVOLUTION LAYERS

		# Create layers based on num_conv_layers.
		for l in range(self.num_conv_layers):
			# Input size is different for first layer (and this also depends on whether preprocessing is done or not).
			in_channels = num_node_features if (self.num_preprocess_layers == 0 and l == 0) else self.embed_dim_preprocess if (self.num_preprocess_layers > 0 and l == 0) else hidden_channels
			# Append layer, optional BN, and activation function to lists.
			self.convs.append(GraphConv(in_channels, hidden_channels))
			if self.batch_norm:
				self.banor.append(torch.nn.BatchNorm1d(hidden_channels))
			self.activ.append(torch.nn.PReLU())

		# -----------------------------------------------------------------------
		# POSTPROCESSING LAYERS

		# Setup postprocessing if number of postproc. layers is larger than 0.
		# Here, we do not change the dimensionality of the embeddings.
		# That is why in- and out-features are simply 'hidden_channels'.
		if self.num_postprocess_layers > 0:
			# Add layers sequentially.
			for _ in range(self.num_postprocess_layers):
				# Linear + optional BN + PReLU combo.
				self.postprocess.append(Linear(hidden_channels, hidden_channels))
				if self.batch_norm:
					self.postprocess.append(torch.nn.BatchNorm1d(hidden_channels))
				self.postprocess.append(torch.nn.PReLU())

		# Add final linear layer (no matter whether we do other postprocessing before or not).
		# Output channels must be 1. We also add activation as well as optional BN.
		self.postprocess.append(Linear(hidden_channels, 1))
		if self.batch_norm:
			self.postprocess.append(torch.nn.BatchNorm1d(1))
		self.postprocess.append(torch.nn.PReLU())

	def forward(self, x, edge_index, batch):

		# Preprocessing layers
		x = self.preprocess(x)

		# Iterate over graph convolution layers.
		# Note: this is different from preprocessing layers since we also
		# need to pass edge_index here. Thus, we make this a bit more explicite.
		for i, conv in enumerate(self.convs):
			# Graph convolution
			x = conv(x, edge_index)
			# Batch normalization (if it is "on").
			if self.batch_norm:
				x = self.banor[i](x)
			# Activation
			x = self.activ[i](x)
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
