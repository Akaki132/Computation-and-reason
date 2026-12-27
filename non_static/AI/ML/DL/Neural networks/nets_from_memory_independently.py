import numpy as np

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

class Neuron:
    def __init__(self, weights, bias):
        self.weights = weights
        self.bias = bias

    def activation_func(self, inputs):
        activation = np.dot(inputs, self.weights) - self.bias
        return sigmoid(activation)

class Neural_Network:
    def __init__(self, weights, bias):
        self.weights = weights
        self.bias = bias

        self.h1 = Neuron(self.weights, self.bias)
        self.h2 = Neuron(self.weights, self.bias)
        self.o1 = Neuron(self.weights, self.bias)

    def value_final_neuron(self, x):
        self.x1 = self.h1.activation_func(x)
        self.x2= self.h2.activation_func(x)
        self.out = self.o1.activation_func(np.array([self.x1, self.x2]))
        return self.out

input_vector = np.array([0, 0])
artif_net = Neural_Network(np.array([1, 1]), 0)

print(artif_net.value_final_neuron(input_vector))