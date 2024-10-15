# --------------------------------------------------------------------------
# Utility functions
# --------------------------------------------------------------------------

import numpy as np

def one_hot(size, index):
    # Create a list of zeros with the given size
    one_hot_list = [0] * size
    # Set the value at the specified index to 1
    one_hot_list[index] = 1
    return one_hot_list

class EarlyStopper:
    def __init__(self, patience=1, min_delta=0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.min_validation_loss = float('inf')

    def early_stop(self, validation_loss):
        if validation_loss < self.min_validation_loss:
            self.min_validation_loss = validation_loss
            self.counter = 0
        elif validation_loss > (self.min_validation_loss + self.min_delta):
            self.counter += 1
            if self.counter >= self.patience:
                return True
        return False
