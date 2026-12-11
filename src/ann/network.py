import numpy as np
from .layer import Layer


class Network:
    def __init__(self, layer_sizes: list[int], activation_functions: list[str]):
        self.layers = self.intialize_layers(layer_sizes, activation_functions)

    def forward(self, x):
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def backward(self, dA, learning_rate):
        for layer in reversed(self.layers):
            dA = layer.backward(dA)

        for layer in self.layers:
            layer.update_parameters(learning_rate)

    def intialize_layers(
        self, layer_sizes: list[int], activation_function: list[str]
    ) -> list[Layer]:
        if len(layer_sizes) != len(activation_function) + 1:
            raise ValueError(
                f"Expected one fewer activation function than total number of layer."
            )

        layers = []

        prev = layer_sizes[0]
        if prev <= 0:
            raise ValueError(f"Layer size cannot be 0 or negative")

        for i in range(1, len(layer_sizes)):
            curr = layer_sizes[i]
            if curr <= 0:
                raise ValueError(f"Layer size cannot be 0 or negative")

            layers.append(Layer(prev, curr, activation_function[i - 1]))
            prev = curr

        return layers
