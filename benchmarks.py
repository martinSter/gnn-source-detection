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

def rozenshtein(G, infected):
    # G: NetworkX graph
    # infected: list of infected nodes
    # ======================================================
    # Return out.
    #return out
    raise NotImplementedError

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

