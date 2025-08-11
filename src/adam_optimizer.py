import numpy as np

class AdamOptimizer:
    def __init__(self, parameters, learning_rate=0.01, beta1=0.9, beta2=0.999, epsilon=1e-8):
        self.learning_rate = learning_rate
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self.t = 0
        self.v = [np.zeros_like(p) for p in parameters]
        self.s = [np.zeros_like(p) for p in parameters]

    def step(self, parameters, grads):
        self.t += 1
        for i in range(len(parameters)):
            # Moving average of the gradients
            self.v[i] = self.beta1 * self.v[i] + (1 - self.beta1) * grads[i]
            # Moving average of the squared gradients
            self.s[i] = self.beta2 * self.s[i] + (1 - self.beta2) * np.square(grads[i])

            # Bias-corrected first moment estimate
            v_corrected = self.v[i] / (1 - self.beta1 ** self.t)
            # Bias-corrected second raw moment estimate
            s_corrected = self.s[i] / (1 - self.beta2 ** self.t)

            # Update parameters
            parameters[i] -= self.learning_rate * v_corrected / (np.sqrt(s_corrected) + self.epsilon)

        return parameters
