import numpy as np

def loss_func(goal, predictions):
    #both would be vectors
    return ((goal - predictions) ** 2).mean()

goal = np.array([1, 2, 3, 4])
pred = np.array([0, 0, 0, 0])

print(loss_func(goal, pred))