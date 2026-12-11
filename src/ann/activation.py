import numpy as np


class Activation:
    def evaluate(self, x):
        raise NotImplementedError

    def derivative(self, x):
        raise NotImplementedError

    def backward(self, x, dA):
        return dA * self.derivative(x)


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


class Softmax(Activation):
    def evaluate(self, x):
        # Apply softmax across the classes (i.e. the last axis).
        shifted = x - np.max(
            x, axis=-1, keepdims=True
        )  # subtract row's maximum to avoid overflow
        exp_x = np.exp(shifted)
        return exp_x / np.sum(exp_x, axis=-1, keepdims=True)

    def derivative(self, x):  # unused
        probabilities = self.evaluate(x)  # (batch_size, num_classes)
        identity = np.eye(x.shape[-1])  # (num_classes, num_classes)

        return probabilities[..., :, None] * (
            identity - probabilities[..., None, :]
        )  # (batch_size, num_classes, num_classes)

    def backward(self, x, dA):
        # Vector-Jacobian product
        p = self.evaluate(x)
        return p * (dA - np.sum(dA * p, axis=-1, keepdims=True))


ACTIVATIONS = {
    "relu": ReLU,
    "sigmoid": Sigmoid,
    "tanh": Tanh,
    "softmax": Softmax,
}


def get_activation(name):
    name = name.strip().lower()

    try:
        activation_class = ACTIVATIONS[name]
    except KeyError:
        valid = ", ".join(ACTIVATIONS)
        raise ValueError(f"Unknown activation {name!r}. Choose from: {valid}")

    return activation_class()
