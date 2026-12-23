"""Compare hand-written backpropagation with numerical gradients."""

import numpy as np
import pytest

from utils import (
    cnn_backward, cnn_forward, compute_cost, conv2d_backward, conv2d_forward,
    initialize_parameters_cnn, maxpool_backward, maxpool_forward,
)

ARCHITECTURE = [
    {"type": "conv", "name": "c1", "filters": 2, "kernel": 3, "stride": 1, "padding": "same"},
    {"type": "relu", "name": "r1"},
    {"type": "pool", "name": "p1", "pool_size": 2, "stride": 2},
    {"type": "flatten", "name": "f"},
    {"type": "dense", "name": "d1", "units": 4, "activation": "relu"},
    {"type": "dense", "name": "d2", "units": 1, "activation": "sigmoid"},
]


def numeric(f, x, eps=1e-6):
    grad = np.zeros_like(x)
    for i in np.ndindex(x.shape):
        old = x[i]
        x[i] = old + eps
        up = f()
        x[i] = old - eps
        down = f()
        x[i] = old
        grad[i] = (up - down) / (2 * eps)
    return grad


def test_whole_network_gradients():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(3, 6, 6, 2))
    Y = np.array([[1, 0, 1]])
    params = initialize_parameters_cnn(ARCHITECTURE, (6, 6, 2))

    def cost():
        return float(compute_cost(cnn_forward(X, params, ARCHITECTURE)[0], Y))

    AL, caches = cnn_forward(X, params, ARCHITECTURE)
    grads = cnn_backward(AL, Y, caches, ARCHITECTURE)
    assert grads.keys() == params.keys()
    for name in params:
        np.testing.assert_allclose(
            grads[name], numeric(cost, params[name]), rtol=1e-4, atol=1e-7, err_msg=name)


@pytest.mark.parametrize("stride,padding", [(1, "same"), (1, 1), (2, 1)])
def test_conv_input_gradient(stride, padding):
    rng = np.random.default_rng(1)
    A, W, b = rng.normal(size=(2, 5, 5, 2)), rng.normal(size=(3, 3, 3, 2)), rng.normal(size=3)
    Z, cache = conv2d_forward(A, W, b, stride, padding)
    dZ = rng.normal(size=Z.shape)
    dA, _, _ = conv2d_backward(dZ, cache)
    expected = numeric(lambda: np.sum(conv2d_forward(A, W, b, stride, padding)[0] * dZ), A)
    np.testing.assert_allclose(dA, expected, rtol=1e-5, atol=1e-7)


def test_maxpool_input_gradient():
    rng = np.random.default_rng(2)
    A = rng.normal(size=(2, 4, 4, 3))
    Z, cache = maxpool_forward(A, 2, 2)
    dZ = rng.normal(size=Z.shape)
    expected = numeric(lambda: np.sum(maxpool_forward(A, 2, 2)[0] * dZ), A)
    np.testing.assert_allclose(maxpool_backward(dZ, cache), expected, rtol=1e-5, atol=1e-7)
