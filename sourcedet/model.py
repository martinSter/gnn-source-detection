from sympy import deg
import warnings
import torch
import torch.nn.functional as F
from torch.nn import Linear
from torch_geometric.nn import GCNConv, GraphConv, SAGEConv
from torch_geometric.nn.conv.gcn_conv import gcn_norm

# -----------------------------------------------------------
class ResistanceLoss(torch.nn.Module):
    def __init__(self, adjacency_matrix: torch.Tensor):
        super().__init__()
        # Double precision is necessary here. With single precision, the resistance
        # distances are wrong for large graphs (e.g., the power grid).
        self.adjacency_matrix = adjacency_matrix.double()
        self.size = self.adjacency_matrix.shape[0]

        # Degree matrix (diagonal of row sums)
        degree_values = torch.sum(self.adjacency_matrix, dim=1)
        self.degree_matrix = torch.diag(degree_values)

        # Laplacian
        self.laplacian = self.degree_matrix - self.adjacency_matrix

        # Pseudo-inverse of Laplacian (which is symmetric)
        self.laplacian_inv = torch.linalg.pinv(self.laplacian, hermitian=True)

        # Resistance distance matrix (in single precision as the predictions)
        diag = torch.diag(self.laplacian_inv)  # shape (size,)
        self.resistance = (diag[:, None] + diag[None, :] - 2 * self.laplacian_inv).float()

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor, log_softmax=True, reduction='mean'):
        
        # Ensure y_pred is 2D
        if y_pred.dim() == 1:
            y_pred = y_pred.unsqueeze(0)

        # Transform to prob. if log_softmax==True
        if log_softmax:
            y_pred = y_pred.exp()

        # To index
        rows, cols = y_true.tolist(), list(range(y_pred.shape[0]))

        # Expected residual (indexing into resistance @ y_pred^T)
        expected_residual = (self.resistance @ y_pred.T)[rows, cols]
        # Regularisation term
        regularisation = 0.5 * torch.sum((y_pred @ self.resistance) * y_pred, dim=1)
        # Compute loss
        loss = expected_residual - regularisation

        if reduction == 'mean':
            return loss.mean()
        elif reduction == 'sum':
            return loss.sum()
        else:
            return loss

# -----------------------------------------------------------
class GNN(torch.nn.Module):
	def __init__(self, num_preprocess_layers, embed_dim_preprocess, num_postprocess_layers, num_conv_layers, aggr, num_node_features, hidden_channels, num_classes, dropout_rate, batch_norm, skip):
		super(GNN, self).__init__()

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
		# Save boolean wrt skip connections in self.
		self.skip = skip

		# Initialize lists for preprocessing, convolution, postprocessing, and final layers.
		self.preprocess = torch.nn.Sequential()
		self.convs = torch.nn.ModuleList()
		self.banor = torch.nn.ModuleList() # Batch normalization for graph conv. layers.
		self.activ = torch.nn.ModuleList() # Learnable (PReLU) activations for graph conv. layers.
		self.postprocess = torch.nn.Sequential()
		self.final = torch.nn.Sequential() # Final linear layer (which, optionally, skip connection points to).

		# -----------------------------------------------------------------------
		# PREPROCESSING LAYERS

		# Setup preprocessing if number of preproc. layers is larger than 0.
		if self.num_preprocess_layers > 0:
			# Add layers sequentially.
			for l in range(self.num_preprocess_layers):
				# Input size is different for first layer.
				in_features = num_node_features if l == 0 else self.embed_dim_preprocess
				# Linear layer
				self.preprocess.append(Linear(in_features, self.embed_dim_preprocess))
				# Optional batch normalization
				if self.batch_norm:
					self.preprocess.append(torch.nn.BatchNorm1d(self.embed_dim_preprocess))
				# PReLU activation
				self.preprocess.append(torch.nn.PReLU())
				# Dropout
				self.preprocess.append(torch.nn.Dropout(p=self.dropout_rate))

		# -----------------------------------------------------------------------
		# CONVOLUTION LAYERS

		# Create layers based on num_conv_layers.
		for l in range(self.num_conv_layers):
			# Input size is different for first layer (and this also depends on whether preprocessing is done or not).
			in_channels = num_node_features if (self.num_preprocess_layers == 0 and l == 0) else self.embed_dim_preprocess if (self.num_preprocess_layers > 0 and l == 0) else hidden_channels
			# Graph convolution layer
			self.convs.append(GraphConv(in_channels, hidden_channels, aggr=aggr))
			# Optional batch normalization
			if self.batch_norm:
				self.banor.append(torch.nn.BatchNorm1d(hidden_channels))
			# PReLU activation
			self.activ.append(torch.nn.PReLU())

		# -----------------------------------------------------------------------
		# POSTPROCESSING LAYERS

		# Setup postprocessing if number of postproc. layers is larger than 0.
		# Here, we do not change the dimensionality of the embeddings.
		# That is why in- and out-features are simply 'hidden_channels'.
		if self.num_postprocess_layers > 0:
			# Add layers sequentially.
			for _ in range(self.num_postprocess_layers):
				# Linear layer
				self.postprocess.append(Linear(hidden_channels, hidden_channels))
				# Optional batch normalization
				if self.batch_norm:
					self.postprocess.append(torch.nn.BatchNorm1d(hidden_channels))
				# PReLU activation
				self.postprocess.append(torch.nn.PReLU())
				# Dropout
				self.postprocess.append(torch.nn.Dropout(p=self.dropout_rate))

		# -----------------------------------------------------------------------
		# FINAL LAYER

		# Determine number of input channels (depending on skip).
		in_channels = (hidden_channels + num_node_features) if self.skip else hidden_channels
		# Add final linear layer. Output channels must be 1.
		self.final.append(Linear(in_channels, 1))
		# Optional batch normalization
		if self.batch_norm:
			self.final.append(torch.nn.BatchNorm1d(1))
		# PReLU activation
		self.final.append(torch.nn.PReLU())

	def forward(self, x, edge_index, edge_weights, batch):

		# Preprocessing layers
		x1 = self.preprocess(x)

		# Iterate over graph convolution layers.
		# Note: this is different from preprocessing layers since we also
		# need to pass edge_index here. Thus, we make this a bit more explicite.
		for i, conv in enumerate(self.convs):
			# Graph convolution
			x1 = conv(x1, edge_index, edge_weights)
			# Batch normalization (if it is "on").
			if self.batch_norm:
				x1 = self.banor[i](x1)
			# Activation
			x1 = self.activ[i](x1)
			# Dropout
			x1 = F.dropout(x1, p=self.dropout_rate, training=self.training)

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
		x1 = self.postprocess(x1)
		#x = self.lin(x).reshape((batch.unique().shape[0], self.num_classes))

		# Final layer with skip connection.
		if self.skip:
			x1 = self.final(torch.cat([x, x1], dim=-1)).reshape((batch.unique().shape[0], self.num_classes))
		# Final layer without skip connection.
		else:
			x1 = self.final(x1).reshape((batch.unique().shape[0], self.num_classes))

		# Log-softmax
		x1 = F.log_softmax(x1, dim=1)

		return x1

# -----------------------------------------------------------
# FAST MESSAGE PASSING
#
# All snapshots are observed on the same graph. Instead of building one large graph
# with a copy of our graph for every snapshot in the batch, we store the graph as one
# sparse matrix and do the message passing for all snapshots with one matrix product.
# For this, node embeddings have dimensions (n_nodes, batch_size, hidden_channels).

def make_adjacency(edge_index, edge_weights, n_nodes):
	# Sparse matrix with rows = target nodes and columns = source nodes.
	adj = torch.sparse_coo_tensor(edge_index.flip(0), edge_weights, (n_nodes, n_nodes)).coalesce()
	# PyTorch warns that the CSR format is in beta state, which we ignore here.
	with warnings.catch_warnings():
		warnings.simplefilter("ignore")
		return adj.to_sparse_csr()

def make_gcn_adjacency(edge_index, edge_weights, n_nodes, add_self_loops):
	# Same normalization as in GCNConv (the weights are set to 1 if there are none).
	if edge_weights is not None:
		edge_weights = edge_weights.view(-1)
	edge_index, edge_weights = gcn_norm(edge_index, edge_weights, n_nodes, add_self_loops=add_self_loops)
	return make_adjacency(edge_index, edge_weights, n_nodes)

def propagate(adj, x):
	# For every node, compute the weighted sum over the embeddings of its neighbors.
	return (adj @ x.reshape(x.size(0), -1)).reshape(x.shape)

def gcn_layer(conv, adj, x):
	# Same computation as in GCNConv, using the weights stored in conv.
	x = propagate(adj, conv.lin(x))
	return x if conv.bias is None else x + conv.bias

# -----------------------------------------------------------
# Parent class of all models below.
class SourceModel(torch.nn.Module):
	# Needs to be called once before the model is used (the graph never changes).
	# Models that do not use the graph (MLPs) do not need to do anything here.
	def set_graph(self, edge_index, edge_weights):
		pass

# -----------------------------------------------------------
class DONG(SourceModel):
	def __init__(self, num_conv_layers, num_node_features, hidden_channels, num_classes, dropout_rate):
		super(DONG, self).__init__()

		# This code is partially inspired by code by Rodrigo Haddad:
		# https://github.com/rodrigohaddad/multiple-source-detector-gnn/tree/main

		# Save num_conv_layers in self.
		self.num_conv_layers = num_conv_layers
		# Save num_classes in self.
		self.num_classes = num_classes
		# Save dropout rate in self.
		self.dropout_rate = dropout_rate

		# Initialize lists for preprocessing, convolution, postprocessing, and final layers.
		self.convs = torch.nn.ModuleList()
		self.activ = torch.nn.ModuleList() # ReLU activations for graph conv. layers.
		self.final = torch.nn.Sequential() # Final linear layer.

		# -----------------------------------------------------------------------
		# CONVOLUTION LAYERS

		# Create layers based on num_conv_layers.
		for l in range(self.num_conv_layers):
			# Input size is different for first layer (and this also depends on whether preprocessing is done or not).
			in_channels = num_node_features if l == 0 else hidden_channels
			# Graph convolution layer
			self.convs.append(GCNConv(in_channels=in_channels, out_channels=hidden_channels, normalize=True, bias=False))
			# ReLU activation
			self.activ.append(torch.nn.ReLU())

		# -----------------------------------------------------------------------
		# FINAL LAYER

		# Add final linear layer. Output channels must be 1.
		self.final.append(Linear(hidden_channels, 1))

	def set_graph(self, edge_index, edge_weights):
		# Not persistent, i.e., the matrix is not stored together with the model weights.
		self.register_buffer('adj', make_gcn_adjacency(edge_index, edge_weights, self.num_classes, add_self_loops=True), persistent=False)

	def forward(self, x):
		# x: (batch_size, n_nodes, num_node_features)

		# Nodes need to be in first dimension for message passing.
		x = x.transpose(0, 1)

		# Iterate over graph convolution layers.
		for i, conv in enumerate(self.convs):
			# Graph convolution
			x = gcn_layer(conv, self.adj, x)
			# Activation
			x = self.activ[i](x)
			# Dropout
			x = F.dropout(x, p=self.dropout_rate, training=self.training)

		# Final layer: (n_nodes, batch_size, 1) -> (batch_size, n_nodes)
		x = self.final(x).squeeze(-1).T

		# Log-softmax
		x = F.log_softmax(x, dim=1)

		return x

# -----------------------------------------------------------
class SHAH(SourceModel):
	def __init__(self, num_conv_layers, num_node_features, hidden_channels, num_classes, dropout_rate, batch_norm=True, skip=True, activation='leaky_relu'):
		super(SHAH, self).__init__()

		# This code is partially inspired by code by Rodrigo Haddad:
		# https://github.com/rodrigohaddad/multiple-source-detector-gnn/tree/main

		# Save parameters in self.
		self.num_conv_layers = num_conv_layers
		self.num_classes = num_classes
		self.dropout_rate = dropout_rate
		self.batch_norm = batch_norm
		self.skip = skip

		# ACTIVATION FUNCTION
		if activation == 'leaky_relu':
			act_fn = lambda: torch.nn.LeakyReLU(negative_slope=0.01)
		elif activation == 'relu':
			act_fn = lambda: torch.nn.ReLU()
		elif activation == 'prelu':
			act_fn = lambda: torch.nn.PReLU()
		else:
			raise ValueError(f"Unknown activation function: {activation}")

		# Initialize things.
		self.initial = torch.nn.Sequential() # Initial linear projection.
		self.convs = torch.nn.ModuleList()
		self.banor = torch.nn.ModuleList() # Batch normalization for graph conv. layers.
		self.activ = torch.nn.ModuleList() # ReLU activations for graph conv. layers.
		self.final = torch.nn.Sequential() # Final linear layer.

		# -----------------------------------------------------------------------
		# INITIAL LAYER

		# Add initial linear projection.
		self.initial.append(Linear(num_node_features, hidden_channels))

		# -----------------------------------------------------------------------
		# CONVOLUTION LAYERS

		# Create layers based on num_conv_layers.
		for l in range(self.num_conv_layers):
			# Graph convolution layer
			self.convs.append(GCNConv(in_channels=hidden_channels, out_channels=hidden_channels, add_self_loops=False, bias=True))
			# Optional batch normalization
			if self.batch_norm:
				self.banor.append(torch.nn.BatchNorm1d(hidden_channels))
			# Leaky ReLU activation
			self.activ.append(act_fn())

		# -----------------------------------------------------------------------
		# FINAL LAYER

		# Add final linear layer. Output channels must be 1.
		self.final.append(Linear(hidden_channels, 1))

	def set_graph(self, edge_index, edge_weights):
		# Not persistent, i.e., the matrix is not stored together with the model weights.
		self.register_buffer('adj', make_gcn_adjacency(edge_index, edge_weights, self.num_classes, add_self_loops=False), persistent=False)

	def forward(self, x):
		# x: (batch_size, n_nodes, num_node_features)

		# Nodes need to be in first dimension for message passing.
		x = x.transpose(0, 1)

		# Initial layer
		x = self.initial(x)

		# Iterate over graph convolution layers.
		for i, conv in enumerate(self.convs):
			# Store input for skip connection
			x_res = x
			# Graph convolution
			x = gcn_layer(conv, self.adj, x)
			# BatchNorm (over all nodes in all snapshots)
			if self.batch_norm:
				x = self.banor[i](x.flatten(0, 1)).reshape(x.shape)
			# Activation
			x = self.activ[i](x)
			# Dropout
			x = F.dropout(x, p=self.dropout_rate, training=self.training)
			# Skip connection
			if self.skip:
				x = x + x_res

		# Final layer: (n_nodes, batch_size, 1) -> (batch_size, n_nodes)
		x = self.final(x).squeeze(-1).T

		# Log-softmax
		x = F.log_softmax(x, dim=1)

		return x

# -----------------------------------------------------------
class HADDAD(SourceModel):
	def __init__(self, num_conv_layers, num_node_features, hidden_channels, num_classes, dropout_rate, aggr):
		super(HADDAD, self).__init__()

		# This code is inspired by code by Rodrigo Haddad:
		# https://github.com/rodrigohaddad/multiple-source-detector-gnn/tree/main

		# Save num_conv_layers in self.
		self.num_conv_layers = num_conv_layers
		# Save num_classes in self.
		self.num_classes = num_classes
		# Save dropout rate in self.
		self.dropout_rate = dropout_rate

		# Initialize list for convolution layers and activations.
		self.convs = torch.nn.ModuleList()
		self.activ = torch.nn.ModuleList() # ReLU activations for graph conv. layers.

		# -----------------------------------------------------------------------
		# CONVOLUTION LAYERS

		# Create layers based on num_conv_layers.
		for l in range(self.num_conv_layers):
			# Input size is different for first layer.
			in_channels = num_node_features if l == 0 else hidden_channels
			# Output size for last layer.
			out_channels = 1 if l == self.num_conv_layers - 1 else hidden_channels
			# Graph convolution layer
			self.convs.append(SAGEConv(in_channels=in_channels, out_channels=out_channels, aggr=aggr))
			# ReLU activation
			self.activ.append(torch.nn.ReLU())

	def set_graph(self, edge_index, edge_weights):
		# Not persistent, i.e., the edges are not stored together with the model weights.
		self.register_buffer('edge_index', edge_index, persistent=False)

	# Function to efficiently make an edge_index object that represents B x graph.
	def make_batched_edge_index(self, B):
		offsets = torch.arange(B, dtype=torch.long, device=self.edge_index.device) * self.num_classes
		offsets = offsets.repeat_interleave(self.edge_index.size(1))
		return self.edge_index.repeat(1, B) + offsets.unsqueeze(0)

	def forward(self, x):
		# x: (batch_size, n_nodes, num_node_features)
		B = x.size(0)

		# The aggregation (e.g., max) cannot be written as a matrix product. Thus, we use
		# the standard approach with one large graph that contains B copies of our graph.
		edge_index = self.make_batched_edge_index(B)
		x = x.flatten(0, 1)

		# Iterate over graph convolution layers.
		for i, conv in enumerate(self.convs):
			# Graph convolution
			x = conv(x, edge_index)
			# Activation and dropout for all but the last layer.
			if i != self.num_conv_layers - 1:
				# Activation
				x = self.activ[i](x)
				# Dropout
				x = F.dropout(x, p=self.dropout_rate, training=self.training)

		# Reshaping.
		x = x.reshape((B, self.num_classes))

		# Log-softmax
		x = F.log_softmax(x, dim=1)

		return x

# -----------------------------------------------------------
class MLP(SourceModel):
    def __init__(self, num_layers, num_node_features, hidden_channels, num_classes, dropout_rate):
        super(MLP, self).__init__()

        # Save num_layers in self.
        self.num_layers = num_layers
        # Save num_classes in self.
        self.num_classes = num_classes
        # Save dropout rate in self.
        self.dropout_rate = dropout_rate

        # Initialize lists for linear layers and activations.
        self.layers = torch.nn.ModuleList()
        #self.banor = torch.nn.ModuleList() # Batch normalization
        self.activ = torch.nn.ModuleList()

        # -----------------------------------------------------------------------
        # HIDDEN LAYERS
        for l in range(self.num_layers):
            in_channels = num_node_features if l == 0 else hidden_channels
            self.layers.append(Linear(in_channels, hidden_channels))
            #self.banor.append(torch.nn.BatchNorm1d(hidden_channels))
            self.activ.append(torch.nn.ReLU())

        # -----------------------------------------------------------------------
        # FINAL LAYER
        self.final = torch.nn.Linear(hidden_channels, 1)

    def forward(self, x):
        # x: (batch_size, n_nodes, num_node_features)

        # Iterate over hidden layers.
        for i, layer in enumerate(self.layers):
            x = layer(x)
            #x = self.banor[i](x)
            x = self.activ[i](x)
            x = F.dropout(x, p=self.dropout_rate, training=self.training)

        # Final projection.
        x = self.final(x)

        # Remove last dimension and log-softmax (same as GNN models).
        x = x.squeeze(-1)
        x = F.log_softmax(x, dim=1)

        return x

# -----------------------------------------------------------
class MLPGlobal(SourceModel):
    def __init__(self, num_layers, num_node_features, hidden_channels, num_classes, dropout_rate):
        super(MLPGlobal, self).__init__()

        self.num_classes = num_classes
        self.dropout_rate = dropout_rate
        self.layers = torch.nn.ModuleList()
        self.banor = torch.nn.ModuleList()
        self.activ = torch.nn.ModuleList()

        # Input is the entire flattened snapshot: N * num_node_features
        for l in range(num_layers):
            in_channels = num_classes * num_node_features if l == 0 else hidden_channels
            self.layers.append(Linear(in_channels, hidden_channels))
            self.banor.append(torch.nn.BatchNorm1d(hidden_channels))
            self.activ.append(torch.nn.ReLU())

        # Linear projection for the residual connection on the first layer,
        # since input size (N * num_node_features) != hidden_channels.
        self.input_proj = torch.nn.Linear(num_classes * num_node_features, hidden_channels)

        # Output is a score for each node
        self.final = torch.nn.Linear(hidden_channels, num_classes)

    def forward(self, x):
        # Flatten entire snapshot into one vector per graph
        # x shape: (B, N, num_node_features) -> (B, N*num_node_features)
        x = x.flatten(1)

        # Iterate over hidden layers
        for i, layer in enumerate(self.layers):
            x_res = x if i > 0 else self.input_proj(x)
            x = layer(x)
            x = self.banor[i](x)
            x = self.activ[i](x)
            x = F.dropout(x, p=self.dropout_rate, training=self.training)
            x = x + x_res

        # Final projection: (B, hidden_channels) -> (B, N)
        x = self.final(x)

        # Log-softmax over nodes
        x = F.log_softmax(x, dim=1)
        return x

# -----------------------------------------------------------
class IGCNLayer(torch.nn.Module):
    """Single IGCN layer with 9 trainable attention parameters,
    one for each combination of S/I/R node state pairs (Guo et al., 2021)."""
    def __init__(self, hidden_channels):
        super(IGCNLayer, self).__init__()
        # Nine trainable scalar parameters, one per (source_state, target_state) pair:
        # States: 0=Susceptible, 1=Infected, 2=Recovered
        # mu[0]: S->S, mu[1]: S->I, mu[2]: S->R
        # mu[3]: I->S, mu[4]: I->I, mu[5]: I->R
        # mu[6]: R->S, mu[7]: R->I, mu[8]: R->R
        self.mu = torch.nn.Parameter(torch.ones(9) + 0.01 * torch.randn(9))
        self.activation = torch.nn.LeakyReLU(negative_slope=0.01)

    def forward(self, x, adj, deg, states):
        """
        x:      Node embeddings (n_nodes, batch_size, hidden_channels)
        adj:    Sparse adjacency matrix without weights (n_nodes, n_nodes)
        deg:    Node degrees (n_nodes, 1, 1)
        states: One-hot encoded node states (n_nodes, batch_size, 3) with order S, I, R
        """
        # Rows: state of source node, columns: state of target node (see order of mu above).
        mu = self.mu.view(3, 3)

        # Weighted message passing: for each state s, we first sum up the embeddings of all
        # neighbors in state s and then scale this sum by the mu that belongs to s and the
        # state of the target node. 'states @ mu[s]' selects the right mu for each target node.
        out = torch.zeros_like(x)
        for s in range(3):
            messages = propagate(adj, x * states[:, :, s:s+1])
            out = out + (states @ mu[s]).unsqueeze(-1) * messages

        # Normalize by node degree to prevent scale explosion.
        out = out / deg

        # Add self-loop contribution (identity term).
        out = out + x
        # Activation.
        out = self.activation(out)
        return out

# -----------------------------------------------------------
class IGCN(SourceModel):
    def __init__(self, num_igcn_layers, num_node_features, hidden_channels, num_classes, dropout_rate):
        super(IGCN, self).__init__()

        # Save parameters.
        self.num_igcn_layers = num_igcn_layers
        self.num_classes = num_classes
        self.dropout_rate = dropout_rate

        # -----------------------------------------------------------------------
        # INITIAL GCN LAYER (one standard GCN layer, per paper architecture)
        self.initial_gcn = GCNConv(in_channels=num_node_features, out_channels=hidden_channels, add_self_loops=True, bias=True)
        self.initial_activation = torch.nn.LeakyReLU(negative_slope=0.01)

        # -----------------------------------------------------------------------
        # IGCN LAYERS
        self.igcn_layers = torch.nn.ModuleList(
            [IGCNLayer(hidden_channels) for _ in range(num_igcn_layers)]
        )

        # -----------------------------------------------------------------------
        # FINAL LAYER (FC projection to 1 output per node)
        self.final = torch.nn.Linear(hidden_channels, 1)

    def set_graph(self, edge_index, edge_weights):
        # Not persistent, i.e., these tensors are not stored together with the model weights.
        # Initial GCN layer: normalized adjacency matrix (using edge weights if there are any).
        self.register_buffer('gcn_adj', make_gcn_adjacency(edge_index, edge_weights, self.num_classes, add_self_loops=True), persistent=False)
        # IGCN layers: adjacency matrix without weights and node degrees.
        ones = torch.ones(edge_index.size(1), device=edge_index.device)
        self.register_buffer('adj', make_adjacency(edge_index, ones, self.num_classes), persistent=False)
        deg = torch.zeros(self.num_classes, device=edge_index.device).scatter_add_(0, edge_index[1], ones)
        # Prevent division by 0 for isolated nodes.
        self.register_buffer('deg', deg.clamp(min=1).view(-1, 1, 1), persistent=False)

    def forward(self, x):
        # x: (batch_size, n_nodes, num_node_features)

        # Nodes need to be in first dimension for message passing.
        x = x.transpose(0, 1)

        # Extract node states from one-hot encoded features.
        # x[:, :, 0:3] are the one-hot encoded S/I/R states (0=S, 1=I, 2=R).
        states = x[:, :, 0:3]

        # Initial GCN layer.
        x = gcn_layer(self.initial_gcn, self.gcn_adj, x)
        x = self.initial_activation(x)

        # IGCN layers.
        for igcn in self.igcn_layers:
			# They say: "we add a dropout layer after each IGCN layer".
            x = F.dropout(x, p=self.dropout_rate, training=self.training)
            x = igcn(x, self.adj, self.deg, states)

        # Final layer
        x = self.final(x)

        # (n_nodes, batch_size, 1) -> (batch_size, n_nodes) and log-softmax (same as for other models).
        x = x.squeeze(-1).T
        x = F.log_softmax(x, dim=1)
        return x
