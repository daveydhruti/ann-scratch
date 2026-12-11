import numpy as np
from .activation import get_activation


class Layer:
    def __init__(self, input_size: int, output_size: int, activation_function: str):
        self.weights = np.random.randn(input_size, output_size)
        self.biases = np.random.randn(1, output_size)
        self.activation = get_activation(activation_function)

        self.inputs = None
        self.z = None
        self.dweights = None
        self.dbiases = None

    def forward(self, inputs):
        self.inputs = inputs
        self.z = inputs @ self.weights + self.biases
        return self.activation.evaluate(self.z)

    def backward(self, dA):
        dZ = self.activation.backward(self.z, dA)

        self.dweights = self.inputs.T @ dZ
        self.dbiases = dZ.sum(axis=0)

        dA_prev = dZ @ self.weights.T
        return dA_prev

    def update_parameters(self, learning_rate):
        self.weights -= learning_rate * self.dweights
        self.biases -= learning_rate * self.dbiases
