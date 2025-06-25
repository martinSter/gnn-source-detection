# --------------------------------------------------------------------------
# Evaluation functions
# --------------------------------------------------------------------------

import torch
import numpy as np
import networkx as nx
from scipy.stats import rankdata

def error_distance(graph, predictions, true_source):
	# Make a copy of the tensor so we can modify it here.
	pred = predictions.detach().clone()
	# This is to find all elements that correspond to the max.
	# If there are multiple nodes having max. value, then
	# we would like to randomly sample the prediction.
	max_elem = torch.nonzero((pred == np.nanmax(pred)).flatten(), as_tuple=True)[0]
	# Sample from max_elem (this gives back sampled index).
	#choice = torch.multinomial(max_elem.float(), 1)
	# Get the prediction.
	#pred = max_elem[choice]
	pred = np.random.choice(max_elem, size=1)
	# Return shortest path length between prediction and true source node.
	# Note that it should always be possible to find a shortest path since
	# we restrict possible sources to nodes in the infected subgraph.
	return nx.shortest_path_length(graph, source=true_source.item(), target=pred.item())

# This function is more complicated than one would expect because
# we want to properly deal with ties. For example, if the top-5 list
# already contains three nodes and now there would be 4 nodes with the
# same probability then we sample two of the 4 nodes uniformely at random
# to fill up the top-5 list.
def top_k(predictions, true_source, k=1):
	# Empty list for top-k node indices.
	indices = []
	# Make a copy of the tensor so we can modify it here.
	pred = predictions.detach().clone()
	# Loop as long as the list has not reached k elements.
	while len(indices) < k:
		# Get the max. value, ignoring missing values.
		m = np.nanmax(pred)
		# Get the indices that correspond to the current max. value.
		idx = torch.nonzero((pred == m).flatten(), as_tuple=True)[0]
		# If all new node indices can be added without surpassing k, then do it.
		if len(idx) <= (k - len(indices)):
			indices.extend(idx.tolist())
		# Otherwise, we randomly sample node indices so as to fill the list up to k.
		else:
			indices.extend(np.random.choice(idx, size=k-len(indices)))
		# Importantly, we now need to set all node indices already chosen to nan.
		pred[:,indices] = float('nan')
	# We return a boolean indicating whether the true source is in top-k or not.
	return True if true_source.item() in indices else False

def reciprocal_rank(predictions, true_source):
	# Make a copy of the tensor so we can apply scipy method on it.
	pred = predictions.detach().clone()
	# OLD: ranks = pred.argsort(descending=True).argsort() + 1
	# Get the ranks for the elements in 'pred'.
	# We need to multiply with (-1.0) because ranks are assigned
	# in ascending order. The 'average' method gives the average rank
	# to all tied elements. Note that if there are e.g. two tied
	# max. elements, they will have rank 1.5, and the next best 
	# will have rank 3.
	ranks = rankdata((-1.0) * pred, method='average')
	# Return the reciprocal rank of true source.
	return float(1.0 / ranks[int(true_source.item())])

def credible_set_size(predictions, level=0.9):
	# Make a copy of the tensor.
	pred = predictions.detach().clone()
	# The predictions (input) are on log-basis. Therefore, we apply
	# the log-sum-exp trick here. For this we first get the max. value of the log-lik.
	B = np.nanmax(pred)
	# This then computes the normalized probability distribution.
	pred_normalized = torch.exp(pred - (B + torch.log(torch.sum(torch.exp(pred - B)))))
	# Sort along the first dimension in descending order for cum. sum.
	v = pred_normalized.sort(dim=1, descending=True).values
	# Get a boolean mask that shows from which element on the cum. prob.
	# is larger than the chosen probability level.
	mask = torch.cumsum(v, dim=1) >= level
	# Return the first index that evaluates to True.
	# Add 1 cause indexing starts at 0.
	return mask.max(1, True).indices.item() + 1

# Function to update all evaluation measures in a dict.
def update(label, graph, predictions, results_dict, resfile, css=True):
	# Compute performance measures
	t1 = int(top_k(predictions, label, 1))
	t3 = int(top_k(predictions, label, 3))
	t5 = int(top_k(predictions, label, 5))
	ed = error_distance(graph, predictions, label)
	rr = reciprocal_rank(predictions, label)
	# Optional evaluation of credible set size.
	if css:
		cs = credible_set_size(predictions, level=0.9)
	# Add results to file
	if css:
		resfile.write("{}, {}, {}, {}, {}, {}\n".format(t1, t3, t5, ed, rr, cs))
	else:
		resfile.write("{}, {}, {}, {}, {}\n".format(t1, t3, t5, ed, rr))
	# Add measures to dict
	results_dict['top-1'] += t1
	results_dict['top-3'] += t3
	results_dict['top-5'] += t5
	results_dict['aed'] += ed
	results_dict['arr'] += rr
	if css:
		results_dict['css'] += cs

# Function to print results to console.
def print_results(results_dict, css=True):
	print(f'Top-1 Acc.: {results_dict["top-1"]:.4f}')
	print(f'Top-3 Acc.: {results_dict["top-3"]:.4f}')
	print(f'Top-5 Acc.: {results_dict["top-5"]:.4f}')
	print(f'Avg. error dist.: {results_dict["aed"]:.4f}')
	print(f'Avg. reciprocal rank: {results_dict["arr"]:.4f}')
	# Optionally, print credible set size to console.
	if css:
		print(f'Avg. credible set size: {results_dict["css"]:.4f}')
