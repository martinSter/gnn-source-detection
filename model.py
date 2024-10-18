import torch
import torch.nn.functional as F
from torch.nn import Linear
from torch_geometric.nn.norm import BatchNorm
from torch_geometric.nn import GCNConv, GraphConv
from torch_geometric.nn import global_mean_pool, global_add_pool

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
	def __init__(self, num_node_features, hidden_channels, num_classes):
		super(GCNSkip, self).__init__()
		torch.manual_seed(12345)
		self.conv1 = GraphConv(num_node_features, hidden_channels)
		self.bn1 = BatchNorm(hidden_channels)
		self.conv2 = GraphConv(hidden_channels, hidden_channels)
		self.bn2 = BatchNorm(hidden_channels)
		self.conv3 = GraphConv(hidden_channels, hidden_channels)
		self.bn3 = BatchNorm(hidden_channels)
		self.lin = Linear(hidden_channels, num_classes)

	def forward(self, x, edge_index, batch):
		# 1. Obtain node embeddings
		x = self.conv1(x, edge_index)
		x = self.bn1(x)
		x = x.relu()
		x = self.conv2(x, edge_index)
		x = self.bn2(x)
		x = x.relu()
		x = self.conv3(x, edge_index)
		x = self.bn3(x)

		# 2. Readout layer
		x = global_mean_pool(x, batch)

		# 3. Apply a final classifier
		x = F.dropout(x, p=0.5, training=self.training)
		x = self.lin(x)
		x = F.log_softmax(x, dim=1)
		return x
