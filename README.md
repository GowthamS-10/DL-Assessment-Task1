# Task 1 — Neural Network Fundamentals

This runnable exercise trains a NumPy 2-4-1 network on XOR with a ReLU hidden layer, sigmoid output, full-batch gradient descent, and binary cross-entropy. A fixed seed makes the output reproducible. The learning-rate comparison uses the same starting weights for each run, so the curves show how step size changes convergence.

## Run

```bash
python -m pip install -r requirements.txt
python neural_network_fundamentals.py
```

The script prints activation/loss examples, all three learning-rate outcomes, XOR predictions, and the hand/PyTorch gradient check. It writes `outputs/xor_loss_curves.svg` and `outputs/xor_predictions.csv`. With the fixed initialization, `lr=0.5` converges; `lr=0.01` learns more slowly; `lr=5` produces a sharp loss spike and an unstable, incorrect fit instead of converging.

## Gradient calculation

For `L = (w*x + b - t)^2`, the residual is `1*2 + 0 - 10 = -8`. Thus `dL/dw = 2*(-8)*2 = -32` and `dL/db = 2*(-8) = -16`; PyTorch autograd confirms both values.

## Concepts

- **Dropout:** Randomly turns off a fraction of activations during training. This discourages co-adaptation and can reduce overfitting.
- **BatchNorm:** Normalizes layer activations using mini-batch statistics, then learns a scale and shift. It often stabilizes and speeds training.
- **Early stopping:** Monitors validation loss and stops when it stops improving. This limits overfitting and avoids unnecessary epochs.
