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
        per_element = 0.5 * (y - t) ** 2
        per_example = per_element.reshape(y.shape[0], -1).sum(axis=1)
        return per_example.mean()

    def derivative(self, y, t):
        batch_size = y.shape[0]
        return (y - t) / batch_size


class BinaryCrossEntropy(Loss):
    def evaluate(self, y, t):
        y = np.clip(y, _EPSILON, 1.0 - _EPSILON)
        per_element = -t * np.log(y) - (1.0 - t) * np.log(1.0 - y)
        per_example = per_element.reshape(y.shape[0], -1).sum(axis=1)
        return per_example.mean()

    def derivative(self, y, t):
        y = np.clip(y, _EPSILON, 1.0 - _EPSILON)
        batch_size = y.shape[0]
        return (y - t) / (y * (1.0 - y) * batch_size)


class CategoricalCrossEntropy(Loss):
    def evaluate(self, y, t):
        # y: softmax probabilities; t: one-hot targets
        # y and t shape: (batch_size, num_classes)
        y = np.clip(y, _EPSILON, 1.0)
        per_example = -np.sum(t * np.log(y), axis=1)
        return per_example.mean()

    def derivative(self, y, t):
        # Derivative with respect to the probabilities y
        y = np.clip(y, _EPSILON, 1.0)
        batch_size = y.shape[0]
        return -t / (y * batch_size)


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
