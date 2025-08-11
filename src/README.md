# Adam Optimizer

This directory contains a Python implementation of the Adam optimization algorithm, refactored into a reusable class.

## `AdamOptimizer` Class

The `AdamOptimizer` class provides a simple and flexible way to use the Adam optimization algorithm in your projects. It is implemented in NumPy and can be used with any model that uses NumPy arrays for its parameters.

### Initialization

To use the optimizer, first create an instance of the `AdamOptimizer` class, passing the model's parameters and any desired hyperparameters:

```python
import numpy as np
from adam_optimizer import AdamOptimizer

# Initial parameters
parameters = [np.array([5.0])]

# Instantiate the AdamOptimizer
optimizer = AdamOptimizer(parameters=parameters, learning_rate=0.1)
```

### Optimization Step

To perform an optimization step, call the `step` method of the optimizer, passing the current parameters and their gradients:

```python
# Calculate gradients
gradients = [np.array([10.0])] # Example gradient

# Update parameters
parameters = optimizer.step(parameters=parameters, grads=gradients)
```

## Example Usage

The `example.py` file provides a simple demonstration of how to use the `AdamOptimizer` to optimize a quadratic function. To run the example, execute the following command:

```bash
python3 example.py
```
