import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from .network import Network

np.random.seed(67)


def example_1() -> None:

    # load dataset
    iris = load_iris()

    X = iris.data.astype(np.float64)
    y = iris.target

    target_names = iris.target_names

    # network architecture
    num_input = X.shape[1]
    num_output = len(target_names)
    layer_sizes = [num_input, 4, 5, num_output]
    activation_functions = ["ReLU", "Tanh", "ReLU"]

    ann = Network(layer_sizes, activation_functions)


def main() -> None:
    example_1()
