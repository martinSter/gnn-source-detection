# --------------------------------------------------------------------------
# Benchmarks (or baselines) for GNNs
# --------------------------------------------------------------------------

import torch
import numpy as np
import networkx as nx

def shortest_paths(adj):
    # adj: sparse adjacency matrix (SciPy CSR format) without weights
    # ======================================================
    # Breadth-first search from all nodes at the same time. Every matrix product moves
    # all starting nodes one step further. Rows = nodes, columns = starting nodes.
    n = adj.shape[0]
    # Distances (-1 = not reached yet) and number of shortest paths.
    dist = np.full((n, n), -1, dtype=np.int32)
    np.fill_diagonal(dist, 0)
    n_paths = np.eye(n)
    # Number of shortest paths to the nodes that were reached in the last step.
    current, step = n_paths.copy(), 0
    while True:
        # Move one step further and only keep nodes that have not been reached before.
        current = (adj @ current) * (dist < 0)
        reached = current > 0
        # Stop if no new nodes have been reached.
        if not reached.any():
            break
        step += 1
        dist[reached] = step
        n_paths += current
    # Return distances, number of shortest paths, and the longest distance.
    return dist, n_paths, step

def jordan_center(adj, infected):
    # adj: sparse adjacency matrix (SciPy CSR format) without weights
    # infected: list of infected nodes
    # ======================================================
    # Initialize a torch tensor with neg. infinity values.
    # This makes sure the Jordan center method gives the same output as GNN.
    out = torch.ones(1, adj.shape[0]) * -float('inf')
    # Get shortest path lengths among nodes in infected subgraph.
    dist, _, _ = shortest_paths(adj[infected][:, infected])
    # Insert the negative max. shortest path length for all nodes in the
    # infected subgraph. The neg. max. spl will make sure that argmax gives
    # back the node with the smallest max. spl.
    out[:,infected] = torch.from_numpy(dist.max(axis=0)).float() * (-1.0)
    # Return out.
    return out

def degree_center(G, infected):
    # G: NetworkX graph
    # infected: list of infected nodes
    # ======================================================
    # Initialize a torch tensor with neg. infinity values.
    # This makes sure the degree centrality method gives the same output as GNN.
    out = torch.ones(1, G.number_of_nodes()) * -float('inf')
    # Get infected subgraph.
    subg = G.subgraph(infected)
    # Get shortest path lengths (spl) among nodes in infected subgraph.
    degrees = dict(subg.degree())
    # Insert the degree values in out.
    out[:,list(degrees.keys())] = torch.FloatTensor(list(degrees.values()))
    # Return out.
    return out

def betweenness_center(adj, infected):
    # adj: sparse adjacency matrix (SciPy CSR format) without weights
    # infected: list of infected nodes
    # ======================================================
    # Initialize a torch tensor with neg. infinity values.
    # This makes sure the betweenness centrality method gives the same output as GNN.
    out = torch.ones(1, adj.shape[0]) * -float('inf')
    # Get infected subgraph and its shortest paths.
    subg = adj[infected][:, infected]
    n = len(infected)
    dist, n_paths, max_dist = shortest_paths(subg)
    # Prevent division by 0 for pairs of nodes that are not connected.
    n_paths_safe = np.where(n_paths > 0, n_paths, 1)
    # Algorithm by Brandes (2001) for all starting nodes at the same time: going back from
    # the most distant nodes, we sum up the share of shortest paths that go through each node.
    share = np.zeros((n, n))
    for step in range(max_dist, 0, -1):
        share += (dist == step - 1) * n_paths * (subg @ ((dist == step) * (1 + share) / n_paths_safe))
    # Paths that start in a node do not count for the node itself.
    np.fill_diagonal(share, 0)
    btw_centralities = share.sum(axis=1)
    # Same normalization as in NetworkX.
    if n > 2:
        btw_centralities /= (n - 1) * (n - 2)
    # Round the values so that tiny numerical differences do not break ties.
    btw_centralities = np.round(btw_centralities, 10)
    # Insert the betweenness values in out.
    out[:,infected] = torch.from_numpy(btw_centralities).float()
    # Return out.
    return out

def closeness_center(G, infected):
    # G: NetworkX graph
    # infected: list of infected nodes
    # ======================================================
    # Initialize a torch tensor with neg. infinity values.
    # This makes sure the closeness centrality method gives the same output as GNN.
    out = torch.ones(1, G.number_of_nodes()) * -float('inf')
    # Get infected subgraph.
    subg = G.subgraph(infected)
    # Get shortest path lengths (spl) among nodes in infected subgraph.
    cln_centralities = dict(nx.closeness_centrality(subg))
    # Insert the degree values in out.
    out[:,list(cln_centralities.keys())] = torch.FloatTensor(list(cln_centralities.values()))
    # Return out.
    return out

def soft_margin(X_mask, X_mask_sum, states_onehot, a_sq):
    # X_mask: tensor with training data that is already transformed as follows: 
    # X.select(2, 0).eq(0).to(torch.int32)
    # As this is the same for every outbreak, taking this out of the function leads to a massive speedup.
    # X_mask_sum: similarly, taking the computation "m1_sum = mask1.sum(dim=1)" out of the function leads to a speedup.
    # states_onehot: (B, n_nodes, 3)
    # a_sq: convergence parameter a-squared (= a^2), it expects a 1d tensor (even if it is just one parameter value)
    # ======================================================
    n_sim, n_nodes = X_mask.shape
    n_per_node = int(n_sim / n_nodes)
    B = states_onehot.shape[0] # Batch size
    # mask2: (B, n_nodes) — one row per test example
    mask2 = states_onehot.select(2, 0).eq(0).to(torch.int32)
    # inter: (n_sim, B) — matrix multiply instead of loop
    inter = X_mask @ mask2.T
    # m2_sum: (B,)
    m2_sum = mask2.sum(dim=1)
    # union: (n_sim, B)
    union = X_mask_sum[:, None] + m2_sum[None, :] - inter
    # Jaccard: (n_sim, B)
    jaccard = inter / union
    # out: (n_a_sq, n_sim, B)
    out = torch.exp(-((jaccard - 1).square())[None, :, :] / a_sq[:, None, None])
    # Reshape to (n_a_sq, n_nodes, n_per_node, B) then sum over n_per_node
    out = out.view(out.shape[0], n_nodes, n_per_node, B)
    # output_n: (n_a_sq, n_nodes, B)
    output_n = out.sum(dim=2) / n_per_node

    # Convergence check: sample 2n scenarios
    indices = torch.randint(0, n_per_node, (2 * n_per_node,), device=out.device)
    output_2n = out[:, :, indices, :].sum(dim=2) / (2 * n_per_node)

    # Process each example in the batch individually for convergence check
    # (convergence may differ per example, so we keep this part per-example)
    results = []
    for b in range(B):
        out_n_b = output_n[:, :, b]   # (n_a_sq, n_nodes)
        out_2n_b = output_2n[:, :, b] # (n_a_sq, n_nodes)

        mask = (out_n_b > 0).all(dim=1)
        out_n_b = out_n_b[mask]
        out_2n_b = out_2n_b[mask]

        row_sums = out_2n_b.sum(dim=1, keepdim=True)
        out_2n_prob = out_2n_b / (row_sums + 1e-8)
        row_sums = out_n_b.sum(dim=1, keepdim=True)
        out_n_prob = out_n_b / (row_sums + 1e-8)

        map_nodes = torch.argmax(out_2n_prob, dim=1)
        a1 = out_n_prob.gather(1, map_nodes.unsqueeze(1)).squeeze(1)
        a2 = out_2n_prob.gather(1, map_nodes.unsqueeze(1)).squeeze(1)

        idxs = torch.nonzero(torch.abs(a1 - a2) <= 0.05, as_tuple=False).squeeze()
        last_idx = idxs[-1].item() if idxs.numel() > 1 else 0

        results.append(torch.log(out_n_b[last_idx, :].unsqueeze(0)))

    # Stack results: (B, 1, n_nodes)
    return torch.stack(results, dim=0)

def mcs_mean_field(node_state_probs, states_onehot):
    # states_onehot_batch: (B, n_nodes, 3)
    # node_state_probs: (n_nodes, n_nodes, 3)
    # ======================================================
    n_nodes, _, _ = node_state_probs.shape
    B = states_onehot.shape[0]

    # mask: (B, n_nodes, n_nodes, 3)
    mask = states_onehot.unsqueeze(1).expand(B, n_nodes, n_nodes, 3)
    node_state_probs_exp = node_state_probs.unsqueeze(0).expand(B, n_nodes, n_nodes, 3)

    # Select and reshape: (B, n_nodes, n_nodes)
    out = torch.masked_select(node_state_probs_exp, (mask == 1)).reshape(B, n_nodes, n_nodes)

    # Sum log-probs: (B, n_nodes)
    out = torch.log(out).sum(dim=2)

    # Return (B, 1, n_nodes)
    return out.unsqueeze(1)

def rozenshtein(G, infected):
    # G: NetworkX graph
    # infected: list of infected nodes
    # ======================================================
    # Return out.
    #return out
    raise NotImplementedError
