# --------------------------------------------------------------------------
# Functions to import empirical networks or to generate synthetic networks
# --------------------------------------------------------------------------

import networkx as nx
from random import getrandbits
from subprocess import Popen, PIPE, STDOUT

def import_nwk (fname):
    raise NotImplementedError

def create_nwk (model, params):
    match model:
        case "ER":
            # Initialize condition for while condition
            last_node_is_iso = True
            # This is necessary because the simulation code expects the node
            # with the largest node ID NOT to be an isolate.
            while (last_node_is_iso):
                # Create graph
                G = nx.erdos_renyi_graph(*params)
                # Check whether node with largest ID is in list of isolates or not.
                if (G.number_of_nodes() - 1 not in list(nx.isolates(G))):
                    # If it is not, then set condition to False so that the while loop breaks.
                    last_node_is_iso = False
            # Return the graph
            return G
        case "BA":
            # Initialize condition for while condition
            last_node_is_iso = True
            # This is necessary because the simulation code expects the node
            # with the largest node ID NOT to be an isolate.
            while (last_node_is_iso):
                # Create graph
                G = nx.barabasi_albert_graph(*params)
                # Check whether node with largest ID is in list of isolates or not.
                if (G.number_of_nodes() - 1 not in list(nx.isolates(G))):
                    # If it is not, then set condition to False so that the while loop breaks.
                    last_node_is_iso = False
            # Return the graph
            return G
        case _:
            raise ValueError('No matching graph model.')