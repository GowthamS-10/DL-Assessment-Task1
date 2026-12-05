
import numpy as np
import matplotlib.pyplot as plt

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
y = np.array([0, 1, 1, 0], dtype=float).reshape(-1, 1)


def relu(z):
    return np.maximum(0, z)

def relu_grad(z):
    return (z > 0).astype(float)

def sigmoid(z):
    z = np.clip(z, -500, 500)            # avoid overflow in exp
    return 1.0 / (1.0 + np.exp(-z))

def softmax(z):
    z = np.asarray(z, dtype=float)
    e = np.exp(z - np.max(z, axis=-1, keepdims=True))   # numerically stable
    return e / np.sum(e, axis=-1, keepdims=True)

def mse(y_true, y_pred):
    return np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)

def cross_entropy(y_true, y_pred, eps=1e-12):
    """Binary cross-entropy (mean over samples)."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.clip(np.asarray(y_pred, dtype=float), eps, 1 - eps)
    return -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))


def train_xor(lr=0.5, epochs=5000, seed=1, verbose=True):
    rng = np.random.default_rng(seed)
    W1 = rng.normal(0, np.sqrt(2 / 2), size=(2, 4))   # He init for ReLU
    b1 = np.zeros((1, 4))
    W2 = rng.normal(0, np.sqrt(1 / 4), size=(4, 1))   # Xavier-ish for sigmoid
    b2 = np.zeros((1, 1))
    n = X.shape[0]
    losses = []

    for epoch in range(epochs):
        # forward
        z1 = X @ W1 + b1
        a1 = relu(z1)
        z2 = a1 @ W2 + b2
        a2 = sigmoid(z2)

        loss = cross_entropy(y, a2)
        losses.append(loss)

        # backward (sigmoid + BCE simplifies to a2 - y)
        dz2 = (a2 - y) / n
        dW2 = a1.T @ dz2
        db2 = dz2.sum(axis=0, keepdims=True)
        dz1 = (dz2 @ W2.T) * relu_grad(z1)
        dW1 = X.T @ dz1
        db1 = dz1.sum(axis=0, keepdims=True)

        # gradient descent step
        W1 -= lr * dW1; b1 -= lr * db1
        W2 -= lr * dW2; b2 -= lr * db2

        if verbose and epoch % 1000 == 0:
            print(f"  epoch {epoch:4d}  loss {loss:.4f}")

    preds = sigmoid(relu(X @ W1 + b1) @ W2 + b2)
    return losses, preds


if __name__ == "__main__":
    print("=== Activation / loss functions ===")
    print("relu([-2, 0, 3])        =", relu(np.array([-2, 0, 3])))
    print("sigmoid([-2, 0, 2])     =", np.round(sigmoid(np.array([-2., 0., 2.])), 4))
    sm = softmax([2.0, 1.0, 0.1])
    print("softmax([2.0, 1.0, 0.1]) =", np.round(sm, 4), " sum =", sm.sum())
    print("mse([0,1,1,0], [0.1,0.9,0.8,0.2]) =", mse([0, 1, 1, 0], [0.1, 0.9, 0.8, 0.2]))
    print("cross_entropy([0,1,1,0], [0.1,0.9,0.8,0.2]) =",
          round(cross_entropy([0, 1, 1, 0], [0.1, 0.9, 0.8, 0.2]), 4))

    
    print("\n=== Training 2-4-1 on XOR (lr=0.5, 5000 epochs) ===")
    losses, preds = train_xor(lr=0.5)
    print("final loss:", round(losses[-1], 6))
    for xi, p in zip(X, preds.ravel()):
        print(f"  {xi.astype(int)} -> {p:.4f}  (class {int(p > 0.5)})")

    print("\n=== Gradient of (w*x + b - t)^2 ===")
    w, x, b, t = 1.0, 2.0, 0.0, 10.0
    e = w * x + b - t
    print(f"by hand : dL/dw = {2 * e * x},  dL/db = {2 * e}")
    try:
        import torch
        w_t = torch.tensor(1.0, requires_grad=True)
        b_t = torch.tensor(0.0, requires_grad=True)
        L = (w_t * 2.0 + b_t - 10.0) ** 2
        L.backward()
        print(f"autograd: dL/dw = {w_t.grad.item()},  dL/db = {b_t.grad.item()}")
    except ImportError:
        print("PyTorch not installed - run `pip install torch` to see the autograd check.")

   
    print("\n=== Learning-rate comparison ===")
    runs = {}
    for lr in (0.5, 0.01, 5.0):
        l, p = train_xor(lr=lr, verbose=False)
        runs[lr] = l
        print(f"lr={lr:<5}  final loss {l[-1]:.4f}  preds {np.round(p.ravel(), 3)}")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(runs[0.5], color="#2a6fdb")
    axes[0].set_title("XOR training loss (lr = 0.5)")
    axes[0].set_xlabel("epoch"); axes[0].set_ylabel("binary cross-entropy")

    labels = {0.5: "lr = 0.5 (good)", 0.01: "lr = 0.01 (slow)", 5.0: "lr = 5 (diverges / unstable)"}
    colors = {0.5: "#2a6fdb", 0.01: "#e3a21a", 5.0: "#d1495b"}
    for lr, l in runs.items():
        axes[1].plot(l, label=labels[lr], color=colors[lr])
    axes[1].set_yscale("log")
    axes[1].set_title("Effect of learning rate")
    axes[1].set_xlabel("epoch"); axes[1].set_ylabel("BCE (log scale)")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig("loss_curves.png", dpi=150)
    print("saved loss_curves.png")
    plt.show()


    print("""
=== Dropout, BatchNorm, Early stopping ===
Dropout: during training, randomly zeroes a fraction p of neurons on each forward pass,
so the network can't rely on any single unit and learns more robust, less overfit features.

BatchNorm: normalises each layer's inputs to zero mean / unit variance over the mini-batch,
then rescales with learnable gamma/beta; this stabilises and speeds up training and allows higher lr.

Early stopping: monitor validation loss and stop training when it stops improving for
`patience` epochs, keeping the best weights; it prevents overfitting by limiting training time.
""")
