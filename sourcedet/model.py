from sympy import deg
import torch
import torch.nn.functional as F
from torch.nn import Linear
from torch_geometric.nn import GCNConv, GraphConv, SAGEConv

# -----------------------------------------------------------
class ResistanceLoss(torch.nn.Module):
    def __init__(self, adjacency_matrix: torch.Tensor):
        super().__init__()
        # Ensure adjacency is float tensor
        self.adjacency_matrix = adjacency_matrix.float()
        self.size = self.adjacency_matrix.shape[0]

        # Degree matrix (diagonal of row sums)
        degree_values = torch.sum(self.adjacency_matrix, dim=1)
        self.degree_matrix = torch.diag(degree_values)

        # Laplacian
        self.laplacian = self.degree_matrix - self.adjacency_matrix

        # Pseudo-inverse of Laplacian
        self.laplacian_inv = torch.linalg.pinv(self.laplacian)

        # Resistance distance matrix
        diag = torch.diag(self.laplacian_inv)  # shape (size,)
        self.resistance = diag[:, None] + diag[None, :] - 2 * self.laplacian_inv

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
class DONG(torch.nn.Module):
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

	def forward(self, x, edge_index, edge_weights, batch):

		# Iterate over graph convolution layers.
		for i, conv in enumerate(self.convs):
			# Graph convolution
			x = conv(x, edge_index, edge_weights)
			# Activation
			x = self.activ[i](x)
			# Dropout
			x = F.dropout(x, p=self.dropout_rate, training=self.training)

		# Final layer
		x = self.final(x).reshape((batch.unique().shape[0], self.num_classes))

		# Log-softmax
		x = F.log_softmax(x, dim=1)

		return x

# -----------------------------------------------------------
class SHAH(torch.nn.Module):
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

	def forward(self, x, edge_index, edge_weights, batch):

		# Initial layer
		x = self.initial(x)

		# Iterate over graph convolution layers.
		# Note: this is different from preprocessing layers since we also
		# need to pass edge_index here. Thus, we make this a bit more explicite.
		for i, conv in enumerate(self.convs):
			# Store input for skip connection
			x_res = x
			# Graph convolution
			x = conv(x, edge_index, edge_weights)
			# BatchNorm
			if self.batch_norm:
				x = self.banor[i](x)
			# Activation
			x = self.activ[i](x)
			# Dropout
			x = F.dropout(x, p=self.dropout_rate, training=self.training)
			# Skip connection
			if self.skip:
				x = x + x_res

		# Final layer.
		x = self.final(x).reshape((batch.unique().shape[0], self.num_classes))

		# Log-softmax
		x = F.log_softmax(x, dim=1)

		return x

# -----------------------------------------------------------
class HADDAD(torch.nn.Module):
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

	def forward(self, x, edge_index, edge_weights, batch):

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
		x = x.reshape((batch.unique().shape[0], self.num_classes))

		# Log-softmax
		x = F.log_softmax(x, dim=1)

		return x

# -----------------------------------------------------------
class MLP(torch.nn.Module):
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

    def forward(self, x, edge_index, edge_weights, batch):

        # Iterate over hidden layers.
        for i, layer in enumerate(self.layers):
            x = layer(x)
            #x = self.banor[i](x)
            x = self.activ[i](x)
            x = F.dropout(x, p=self.dropout_rate, training=self.training)

        # Final projection.
        x = self.final(x)

        # Reshape and log-softmax (same as GNN models).
        x = x.reshape((batch.unique().shape[0], self.num_classes))
        x = F.log_softmax(x, dim=1)

        return x

# -----------------------------------------------------------
class MLPGlobal(torch.nn.Module):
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

    def forward(self, x, edge_index, edge_weights, batch):
        B = batch.unique().shape[0]
        N = self.num_classes

        # Flatten entire snapshot into one vector per graph
        # x shape: (B*N, num_node_features) -> (B, N*num_node_features)
        x = x.reshape(B, N * x.shape[1])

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

    def forward(self, x, edge_index, node_states):
        """
        x:           Node feature matrix (N, hidden_channels)
        edge_index:  Graph connectivity (2, E)
        node_states: Integer vector (N,) where 0=S, 1=I, 2=R
        """
        row, col = edge_index  # row=source, col=target nodes (this simply extracts the two rows of the edge_index tensor).

        # State of source and target nodes per edge.
        state_row = node_states[row]  # state of source node
        state_col = node_states[col]  # state of target node

        # Map (source_state, target_state) pair to mu index.
        # With 3 states: index = source_state * 3 + target_state. If source is I(1) and target is R(2), then we have 3*1 + 2 = 5, so we use mu[5] for I->R edges.
        edge_mu_idx = state_row * 3 + state_col  # values in {0, ..., 8}
        edge_mu = self.mu[edge_mu_idx]

        # Weighted message passing: aggregate neighbor features scaled by the appropriate mu.
        out = torch.zeros_like(x)
        out.scatter_add_(0, col.unsqueeze(1).expand(-1, x.size(1)), edge_mu.unsqueeze(1) * x[row])

        # Normalize by node degree to prevent scale explosion.
        deg = torch.zeros(x.size(0), device=x.device)
        deg.scatter_add_(0, col, torch.ones_like(col, dtype=torch.float))
        out = out / deg.clamp(min=1).unsqueeze(1)

        # Add self-loop contribution (identity term).
        out = out + x
        # Activation.
        out = self.activation(out)
        return out

# -----------------------------------------------------------
class IGCN(torch.nn.Module):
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

    def forward(self, x, edge_index, edge_weights, batch):

        # Extract node states from one-hot encoded features.
        # x[:, 0:3] are the one-hot encoded S/I/R states (0=S, 1=I, 2=R).
        node_states = x[:, 0:3].argmax(dim=1).long()

        # Initial GCN layer.
        x = self.initial_gcn(x, edge_index, edge_weights)
        x = self.initial_activation(x)

        # IGCN layers.
        for igcn in self.igcn_layers:
			# They say: "we add a dropout layer after each IGCN layer".
            x = F.dropout(x, p=self.dropout_rate, training=self.training)
            x = igcn(x, edge_index, node_states)

        # Final layer
        x = self.final(x)

        # Reshape and log-softmax (same as for other models).
        x = x.reshape((batch.unique().shape[0], self.num_classes))
        x = F.log_softmax(x, dim=1)
        return x
