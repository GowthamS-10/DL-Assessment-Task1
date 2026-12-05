
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

import numpy as np


X = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
Y = np.array([[0.0], [1.0], [1.0], [0.0]])


def relu(values: np.ndarray) -> np.ndarray:
    """Rectified linear activation."""
    return np.maximum(0.0, values)


def sigmoid(values: np.ndarray) -> np.ndarray:
    """Numerically stable logistic activation."""
    values = np.asarray(values, dtype=np.float64)
    result = np.empty_like(values)
    positive = values >= 0
    result[positive] = 1.0 / (1.0 + np.exp(-values[positive]))
    exp_values = np.exp(values[~positive])
    result[~positive] = exp_values / (1.0 + exp_values)
    return result


def softmax(values: np.ndarray) -> np.ndarray:
    """Stable softmax over a one-dimensional vector."""
    values = np.asarray(values, dtype=np.float64)
    shifted = values - np.max(values, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)


def mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean squared error."""
    return float(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2))


def cross_entropy(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-12) -> float:
    """Binary cross-entropy averaged over examples and output units."""
    truth = np.asarray(y_true, dtype=np.float64)
    probs = np.clip(np.asarray(y_pred, dtype=np.float64), eps, 1.0 - eps)
    return float(-np.mean(truth * np.log(probs) + (1.0 - truth) * np.log(1.0 - probs)))


def initialize(seed: int = 21) -> dict[str, np.ndarray]:
    """Initialize a 2-4-1 network with a reproducible, asymmetric start."""
    rng = np.random.default_rng(seed)
    return {
        "W1": rng.normal(0.0, np.sqrt(2.0 / 2.0), size=(2, 4)),
        "b1": np.full((1, 4), 0.1),
        "W2": rng.normal(0.0, 0.5, size=(4, 1)),
        "b2": np.zeros((1, 1)),
    }


def forward(x: np.ndarray, params: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    z1 = x @ params["W1"] + params["b1"]
    a1 = relu(z1)
    a2 = sigmoid(a1 @ params["W2"] + params["b2"])
    return a1, a2


def train(learning_rate: float, epochs: int = 5000, seed: int = 21):
    """Full-batch gradient descent with BCE and a ReLU/Sigmoid 2-4-1 net."""
    params = initialize(seed)
    losses = []
    for _ in range(epochs):
        z1 = X @ params["W1"] + params["b1"]
        a1 = relu(z1)
        a2 = sigmoid(a1 @ params["W2"] + params["b2"])
        losses.append(cross_entropy(Y, a2))

        # For sigmoid + BCE, dL/dz2 = (prediction - target) / batch size.
        dz2 = (a2 - Y) / len(X)
        dW2 = a1.T @ dz2
        db2 = np.sum(dz2, axis=0, keepdims=True)
        da1 = dz2 @ params["W2"].T
        dz1 = da1 * (z1 > 0.0)
        dW1 = X.T @ dz1
        db1 = np.sum(dz1, axis=0, keepdims=True)

        for key, grad in (("W1", dW1), ("b1", db1), ("W2", dW2), ("b2", db2)):
            params[key] -= learning_rate * grad

        if not all(np.all(np.isfinite(value)) for value in params.values()):
            losses.extend([float("inf")] * (epochs - len(losses)))
            break

    _, predictions = forward(X, params)
    return params, np.asarray(losses), predictions.ravel()


def hand_gradient_and_autograd() -> tuple[float, float]:
    """Show the scalar derivative by hand and confirm it using PyTorch."""
    w, x, b, target = 1.0, 2.0, 0.0, 10.0
    residual = w * x + b - target
    dw = 2.0 * residual * x
    db = 2.0 * residual

    # The bundled Windows Python runtime keeps python312.dll outside PATH.
    # Keep this handle alive while PyTorch loads its native extension.
    python_dll_dir = os.add_dll_directory(sys.base_prefix) if os.name == "nt" else None
    import torch

    weight = torch.tensor(1.0, requires_grad=True)
    bias = torch.tensor(0.0, requires_grad=True)
    loss = (weight * 2.0 + bias - 10.0) ** 2
    loss.backward()
    print(f"Hand gradient: dw = {dw:.1f}, db = {db:.1f}")
    print(f"Autograd: w.grad = {weight.grad.item():.1f}, b.grad = {bias.grad.item():.1f}")
    return float(weight.grad.item()), float(bias.grad.item())


def save_loss_plot(curves: dict[float, np.ndarray], path: Path) -> None:
    """Write a dependency-free SVG plot so the loss curves are easy to inspect."""
    width, height = 1000, 600
    left, right, top, bottom = 90, 30, 45, 75
    plot_w, plot_h = width - left - right, height - top - bottom
    finite = np.concatenate([v[np.isfinite(v)] for v in curves.values() if np.any(np.isfinite(v))])
    max_y = max(1.0, float(np.max(finite)))
    colors = {0.01: "#f59e0b", 0.5: "#2563eb", 5.0: "#dc2626"}
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="500" y="28" text-anchor="middle" font-family="Arial" font-size="20">XOR training loss by learning rate</text>',
    ]
    for tick in np.linspace(0.0, max_y, 6):
        y = top + plot_h * (1.0 - tick / max_y)
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{width-right}" y2="{y:.1f}" stroke="#dddddd"/>')
        parts.append(f'<text x="{left-12}" y="{y+5:.1f}" text-anchor="end" font-family="Arial" font-size="13">{tick:.2g}</text>')
    parts += [
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{height-bottom}" stroke="#333"/>',
        f'<line x1="{left}" y1="{height-bottom}" x2="{width-right}" y2="{height-bottom}" stroke="#333"/>',
        f'<text x="{width/2}" y="{height-20}" text-anchor="middle" font-family="Arial" font-size="15">Epoch</text>',
        f'<text x="22" y="{height/2}" transform="rotate(-90 22 {height/2})" text-anchor="middle" font-family="Arial" font-size="15">Binary cross-entropy</text>',
    ]
    for lr, loss in curves.items():
        points = []
        for i, val in enumerate(loss):
            if not np.isfinite(val):
                continue
            x = left + plot_w * i / max(1, len(loss) - 1)
            y = top + plot_h * (1.0 - min(float(val), max_y) / max_y)
            points.append(f"{x:.1f},{y:.1f}")
        parts.append(f'<polyline fill="none" stroke="{colors[lr]}" stroke-width="2" points="{" ".join(points)}"/>')
        legend_x = {0.01: 720, 0.5: 810, 5.0: 890}[lr]
        parts.append(f'<line x1="{legend_x}" y1="{height-49}" x2="{legend_x+18}" y2="{height-49}" stroke="{colors[lr]}" stroke-width="3"/>')
        parts.append(f'<text x="{legend_x+24}" y="{height-44}" font-family="Arial" font-size="14" fill="{colors[lr]}">lr={lr}</text>')
    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).parent / "outputs")
    parser.add_argument("--skip-pytorch", action="store_true", help="Skip autograd only when PyTorch is unavailable")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print(f"softmax([2.0, 1.0, 0.1]) = {np.round(softmax(np.array([2.0, 1.0, 0.1])), 3)}")
    print(f"ReLU([-1, 0, 2]) = {relu(np.array([-1.0, 0.0, 2.0]))}")
    print(f"Sigmoid([0]) = {sigmoid(np.array([0.0]))}")
    print(f"MSE([0, 1], [0.1, 0.9]) = {mse(np.array([0, 1]), np.array([0.1, 0.9])):.4f}")

    curves = {}
    results = {}
    for lr in (0.01, 0.5, 5.0):
        _, losses, predictions = train(lr)
        curves[lr] = losses
        results[lr] = predictions
        print(f"lr={lr:>4}: initial loss={losses[0]:.4f}, final loss={losses[-1]:.4f}")
        print(f"         predictions={np.round(predictions, 3)}")
    save_loss_plot(curves, args.output_dir / "xor_loss_curves.svg")
    np.savetxt(args.output_dir / "xor_predictions.csv", np.column_stack((X, Y.ravel(), results[0.5])), delimiter=",", header="x1,x2,target,prediction", comments="")
    print(f"XOR predictions after training: {np.round(results[0.5], 2)}")
    print(f"Saved loss plot: {args.output_dir / 'xor_loss_curves.svg'}")

    if args.skip_pytorch:
        print("PyTorch autograd skipped by request; install requirements and run without --skip-pytorch to verify it.")
    else:
        hand_gradient_and_autograd()


if __name__ == "__main__":
    main()
