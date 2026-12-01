import numpy as np
from .network import Network
    
def example_1() -> None:
    layer_sizes = [2, 3, 3, 2]
    activation_functions = ["ReLU", "Tanh", "ReLU"]

    ann = Network(layer_sizes, activation_functions)

def main() -> None:
    example_1()