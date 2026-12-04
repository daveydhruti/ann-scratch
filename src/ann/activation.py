import numpy as np


class Activation:
    def evaluate(self, x):
        raise NotImplementedError

    def derivative(self, x):
        raise NotImplementedError


class Sigmoid(Activation):
    def evaluate(self, x):
        # Clipping avoids overflow in exp for very negative values.
        x = np.clip(x, -500, 500)
        return 1 / (1 + np.exp(-x))

    def derivative(self, x):
        f = self.evaluate(x)
        return f * (1 - f)


class Tanh(Activation):
    def evaluate(self, x):
        return np.tanh(x)

    def derivative(self, x):
        y = np.tanh(x)
        return 1 - y**2


class ReLU(Activation):
    def evaluate(self, x):
        return np.maximum(0, x)

    def derivative(self, x):
        return (x > 0).astype(float)


ACTIVATIONS = {
    "relu": ReLU,
    "sigmoid": Sigmoid,
    "tanh": Tanh,
}


def get_activation(name):
    name = name.strip().lower()

    try:
        activation_class = ACTIVATIONS[name]
    except KeyError:
        valid = ", ".join(ACTIVATIONS)
        raise ValueError(f"Unknown activation {name!r}. Choose from: {valid}")

    return activation_class()
