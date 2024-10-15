# --------------------------------------------------------------------------
# Benchmarks (or baselines) for GNNs
# --------------------------------------------------------------------------

import EoN
import torch
import numpy as np
import networkx as nx

def jordan_center(G, infected):
    # G: NetworkX graph
    # infected: list of infected nodes
    # ======================================================
    # Initialize a torch tensor with neg. infinity values.
    # This makes sure the Jordan center method gives the same output as GNN.
    out = torch.ones(1, G.number_of_nodes()) * -float('inf')
    # Get infeted subgraph.
    subg = G.subgraph(infected)
    # Get shortest path lengths (spl) among nodes in infected subgraph.
    spl = dict(nx.all_pairs_shortest_path_length(subg))
    # Get max. shortest path length for each node.
    max_spl = {key: max(value.values()) for key, value in spl.items()}
    # Insert the negative max. shortest path length for all nodes in the
    # infected subgraph. The neg. max. spl will make sure that argmax gives
    # back the node with the smallest max. spl.
    out[:,list(max_spl.keys())] = torch.FloatTensor(list(max_spl.values())) * (-1.0)
    # Return out.
    return out

def iba(G, infected, beta, nu, T, states_onehot):
    # Initialize a torch tensor with neg. infinity values.
    # This makes sure that IBA method gives the same output as GNN.
    out = torch.ones(1, G.number_of_nodes()) * -float('inf')
    # List of nodes (in ascending order)
    nlist = list(range(G.number_of_nodes()))
    # Loop over all nodes (as possible sources)
    for source in infected:
        # Array with initial probabilities
        Y0 = torch.zeros(G.number_of_nodes())
        # Set probability of source to 1
        Y0[source] = 1.0
        # Run IBA
        _, _, _, _, Ss, Is, Rs = EoN.SIR_individual_based(G, beta, nu, Y0=Y0, nodelist=nlist, tmax=T, return_full_data=True)
        # Create probability matrix
        probs = torch.from_numpy(np.stack((Ss[:,-1], Is[:,-1], Rs[:,-1]), axis=1))
        # Compute log-likelihood for source
        out[:,source] = probs[states_onehot > 0].log().sum()
    # Return out
    return out

def soft_margin(X, states_onehot, a):
    # X: tensor with training data
    # infected: list of infected nodes
    # ======================================================
    # First store number of training examples and number of nodes.
    n_sim, n_nodes, _ = X.shape
    # Here we compute the number of training examples per seed node.
    n_per_node = int(n_sim / n_nodes)
    # Reduce tensor so that we only get boolean rows that
    # indicate which nodes are infected. Example: for ICELAND
    # network with 75 nodes and 100 sim. per seed, we get now
    # a tensor of shape (7500, 75).
    X = X[:,:,0] == 0
    # For the ground truth we do the same as the goal is to
    # have a boolean 1D array indicating the infected nodes.
    inf = states_onehot[:,0] == 0
    # Compute the intersections and unions of training
    # examples with ground truth.
    jinter = torch.logical_and(X, inf).sum(dim=1)
    junion = torch.logical_or(X, inf).sum(dim=1)
    # Compute Jaccard similarity. Example: for the ICELAND
    # network 'out' has shape (7500,).
    out = jinter / junion
    # This implements equation (3) in Antulov-Fantulin et al.
    # paper. Parameter 'a' is the convergence parameter.
    out = torch.exp((-(out - 1)**2) / a)
    # Currently, out contains the weighted terms for all source nodes.
    # We now need to sum them up per seed node. The sums then need to
    # be normalized by the number of examples per seed node.
    out = np.add.reduceat(out, np.arange(0, int(n_sim), n_per_node)) / n_per_node
    # Return out but unsqueeze such that it is a row vector.
    return out.unsqueeze(0)

def rozenshtein(G, infected):
    # G: NetworkX graph
    # infected: list of infected nodes
    # ======================================================
    # Return out.
    #return out
    raise NotImplementedError
