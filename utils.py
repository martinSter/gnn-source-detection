# --------------------------------------------------------------------------
# Utility functions
# --------------------------------------------------------------------------

def one_hot(size, index):
    # Create a list of zeros with the given size
    one_hot_list = [0] * size
    # Set the value at the specified index to 1
    one_hot_list[index] = 1
    return one_hot_list
    