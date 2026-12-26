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

class Neural_network:
    def __init__(self):
        self.weights = np.array([0, 1])
        self.bias = 0

        self.h1 = Neuron(self.weights, self.bias)
        self.h2 = Neuron(self.weights, self.bias)
        self.o1 = Neuron(self.weights, self.bias)

    def feedforward_to_output(self, x):
        self.h1_activation = self.h1.feedforward_value(x)
        self.h2_activation = self.h2.feedforward_value(x)

        #final output layer
        self.output1 = self.o1.feedforward_value(np.array([self.h1_activation, self.h2_activation]))
        return self.output1

network = Neural_network()

x = np.array([1, 2])
print(network.feedforward_to_output(x))