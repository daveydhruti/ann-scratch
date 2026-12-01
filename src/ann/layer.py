import numpy as np
from .activation import get_activation

class Layer():
    def __init__(self, input_size: int, output_size: int, activation_function: str):
        self.weights = np.random.randn(input_size, output_size)
        self.biases = np.random.randn(1, output_size)
        self.activation = get_activation(activation_function)

    def forward(self, input):
        pass

    def backward(self):
        pass