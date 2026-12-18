"""
Train and test a Fourier Neural Operator (FNO) on a sine wave dataset.

It includes data generation, model training, evaluation, and visualization.
"""

from typing import Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
from fno1d import FNO1d
from torch import nn, optim


def generate_sine_data(
    batch_size: int = 16, size_x: int = 32
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Generate sine wave data.

    Creates data of size <batch_size> for training and testing the FNO1d model.
    The data consists of a grid of points and their corresponding sine values.
    The task is deliberately trivial: the aim is not to solve a challenging FNO
    problem, but to demonstrate the FTorch pipeline.


    Parameters
    ----------
    batch_size : int
        Number of samples in the batch.
    size_x : int
        Number of spatial points in the input.

    Returns
    -------
    input_tensor : torch.Tensor
        Input tensor of shape (batch, x, 1).
    grid_tensor : torch.Tensor
        Grid tensor of shape (batch, x, 1).
    target_tensor : torch.Tensor
        Target tensor of shape (batch, x, 1).
    """
    x = np.linspace(0, 1, size_x)
    gridx = np.expand_dims(x, axis=(0, 2))  # shape (1, size_x, 1)
    gridx = np.repeat(gridx, batch_size, axis=0)  # (batch, size_x, 1)

    dummy_u = np.zeros_like(gridx)  # dummy values

    input_tensor = torch.tensor(dummy_u, dtype=torch.float32)  # shape (batch, x, 1)
    grid_tensor = torch.tensor(gridx, dtype=torch.float32)
    target_tensor = torch.tensor(np.sin(2 * np.pi * gridx), dtype=torch.float32)

    return input_tensor, grid_tensor, target_tensor


def train(
    model: nn.Module, optimizer: optim.Optimizer, loss_fn: nn.Module
) -> nn.Module:
    """
    Train the FNO1d model on sine wave data.

    This function generates the data, initializes the model, and performs
    training using the Adam optimizer and MSE loss function.
    The model is trained for 100 epochs, and the loss is printed every 10 epochs.

    Parameters
    ----------
    model : torch.nn.Module
        The FNO1d model to be trained.
    optimizer : torch.optim.Optimizer
        The optimizer to use for training.
    loss_fn : torch.nn.Module
        The loss function to use for training.
        In this case, it is the Mean Squared Error (MSE) loss.

    Returns
    -------
    model : torch.nn.Module
       The trained FNO1d model.
    """
    model.train()
    for epoch in range(100):
        x, grid, y = generate_sine_data(batch_size=32, size_x=32)

        input_batch = torch.cat((x, grid), dim=-1)
        pred = model(input_batch)
        loss = loss_fn(pred, y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if epoch % 10 == 0:
            print(f"Epoch {epoch}, Loss: {loss.item():.6f}")

    return model


def validate(model: nn.Module) -> None:
    """
    Validate the FNO1d model by performing a forward pass on fresh data.

    This function generates test data, performs a forward pass, and evaluates
    the accuracy of the prediction. It also plots the true and predicted sine
    waves.

    Parameters
    ----------
    model : torch.nn.Module
        The trained FNO1d model.
    """
    model.eval()

    # Generate fresh test data
    test_input, grid, test_target = generate_sine_data(batch_size=1, size_x=32)

    with torch.no_grad():
        input_batch = torch.cat((test_input, grid), dim=-1)
        test_pred = model(input_batch)

        test_loss = nn.MSELoss()(test_pred, test_target)
        print(f"Test MSE Loss: {test_loss.item():.6f}")

    # Plot to visualize
    plt.plot(
        grid.squeeze().numpy(), test_target.squeeze().numpy(), label="True sin(2πx)"
    )
    plt.scatter(grid.squeeze().numpy(), test_pred.squeeze().numpy(), label="Predicted")
    plt.legend()
    plt.title("Sine Wave Prediction")
    plt.savefig("train_fno1d.png")
    plt.close()

    # Check if prediction is accurate
    threshold = 1e-3
    if test_loss.item() >= threshold:
        accuracy_error = "Test failed: Prediction not accurate."
        raise ValueError(accuracy_error)
    print("Test passed: Predicted sine wave accurately!")


if __name__ == "__main__":
    # Train the FNO1d model on a sine wave dataset and evaluate it.
    torch.manual_seed(0)  # for reproducibility
    model = FNO1d()
    model = model.float()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()

    model = train(model, optimizer, loss_fn)
    validate(model)

    # Save the trained model (state_dict) and an example input for pt2ts
    torch.save(model.state_dict(), "pytorch_fno_model_cpu.pt")
    x, grid, _ = generate_sine_data(batch_size=1, size_x=32)
    torch.save(torch.cat((x, grid), dim=-1), "pytorch_fno_input_tensor_cpu.pt")
