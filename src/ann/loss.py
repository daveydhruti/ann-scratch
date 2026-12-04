import re
import numpy as np

_EPSILON = 1e-15


class Loss:
    def evaluate(self, y, t):
        raise NotImplementedError

    def derivative(self, y, t):
        raise NotImplementedError


class MeanSquareError(Loss):
    def evaluate(self, y, t):
        return 0.5 * (y - t) ** 2

    def derivative(self, y, t):
        return y - t


class BinaryCrossEntropy(Loss):
    def evaluate(self, y, t):
        y = np.clip(y, _EPSILON, 1.0 - _EPSILON)
        return -t * np.log(y) - (1.0 - t) * np.log(1.0 - y)

    def derivative(self, y, t):
        y = np.clip(y, _EPSILON, 1.0 - _EPSILON)
        return (y - t) / (y * (1.0 - y))


class CategoricalCrossEntropy(Loss):
    def evaluate(self, y, t):
        # y: softmax probabilities; t: one-hot targets
        y = np.clip(y, _EPSILON, 1.0)
        return -t * np.log(y)

    def derivative(self, y, t):
        # Derivative with respect to the probabilities y
        y = np.clip(y, _EPSILON, 1.0)
        return -t / y


LOSS_FUNCTIONS = {
    "mse": MeanSquareError,
    "bce": BinaryCrossEntropy,
    "cce": CategoricalCrossEntropy,
}


def get_loss(name):
    normalized_name = re.sub(r"\s+", "", name).lower()

    try:
        loss_class = LOSS_FUNCTIONS[normalized_name]
    except KeyError:
        valid = ", ".join(LOSS_FUNCTIONS)
        raise ValueError(f"Unknown loss {name!r}. Choose from: {valid}") from None

    return loss_class()
