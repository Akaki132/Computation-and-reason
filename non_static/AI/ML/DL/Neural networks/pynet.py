import numpy as np

def sigmoid(x):
    #sigmoid activation function
    return 1 / (1 + np.exp(-x))

class Neuron:
    def __init__(self, weights, bias):
        self.weights = weights
        self.bias = bias

    def feedforward_value(self, inputs):
        total = np.dot(self.weights, inputs) + self.bias
        return sigmoid(total)


test_weights = np.array([1, 2])
bias = 4

m = Neuron(test_weights, bias)
x = np.array([1, 2])
print(m.feedforward_value(x))

