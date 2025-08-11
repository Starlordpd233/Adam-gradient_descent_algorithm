import numpy as np
from adam_optimizer import AdamOptimizer

# Define a simple quadratic function to optimize
def quadratic_function(x):
    return x**2

# Define the gradient of the quadratic function
def quadratic_gradient(x):
    return 2*x

# Initial parameter
parameter = np.array([5.0])

# Instantiate the AdamOptimizer
optimizer = AdamOptimizer(parameters=[parameter], learning_rate=0.1)

# Optimization loop
num_iterations = 100
for i in range(num_iterations):
    # Calculate the gradient
    gradient = quadratic_gradient(parameter)

    # Update the parameter using the optimizer
    parameter = optimizer.step(parameters=[parameter], grads=[gradient])[0]

    # Print the progress
    if (i+1) % 10 == 0:
        print(f"Iteration {i+1}: parameter = {parameter}, loss = {quadratic_function(parameter)}")

print("\nOptimization finished.")
print(f"Optimized parameter: {parameter}")
