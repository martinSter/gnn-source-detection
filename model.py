import torch
import torch.nn.functional as F
from torch.nn import Linear
from torch_geometric.nn import GCNConv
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
		#x = self.lin1(x)
		x = self.conv1(x, edge_index)
		x = x.relu()
		x = self.conv2(x, edge_index)
		x = x.relu()
		x = self.conv3(x, edge_index)

		# 2. Readout layer
		#x = global_mean_pool(x, batch)  # [batch_size, hidden_channels]

		# 3. Apply a final classifier
		#x = F.dropout(x, p=0.5, training=self.training)
		x = self.lin(x)
		x = F.log_softmax(x, dim=1)
		return x

class Shah(torch.nn.Module):
	def __init__(self, num_node_features, hidden_channels, num_classes):
		super(GCN, self).__init__()
		torch.manual_seed(12345)
		self.lin1 = Linear(num_node_features, hidden_channels, bias=False)
		self.conv1 = GCNConv(hidden_channels, hidden_channels)
		self.conv2 = GCNConv(hidden_channels, hidden_channels)
		self.conv3 = GCNConv(hidden_channels, hidden_channels)
		self.lin2 = Linear(hidden_channels, num_classes)

	def forward(self, x, edge_index):
		# 1. Obtain node embeddings
		x = self.lin1(x)
		x = self.conv1(x, edge_index)
		x = x.relu()
		x = self.conv2(x, edge_index)
		x = x.relu()
		x = self.conv3(x, edge_index)

		# 2. Readout layer
		x = global_mean_pool(x)  # [batch_size, hidden_channels]

		# 3. Apply a final classifier
		#x = F.dropout(x, p=0.5, training=self.training)
		x = self.lin(x)
		x = F.log_softmax(x, dim=1)
		return x
