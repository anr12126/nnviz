"""HW12: Handwritten digit recognition with neural networks. Due Monday, December 7, 2026.

Complete build_mlp, build_cnn, and train_model. Then train and save both networks, and test them:
    python hw12.py        # trains both networks and saves mlp.pt and cnn.pt
    python evaluate.py    # public tests
Submit hw12.py, mlp.pt, and cnn.pt.
"""
import torch
from torch import nn

from hw12_support import Standardize, accuracy, load_mnist
from torch.utils.data import DataLoader, TensorDataset
from torchvision.transforms import v2

def build_mlp():
    """A new, untrained MLP as an nn.Sequential.

    Input: images of shape (N, 1, 28, 28) with pixel values in [0, 1]. Output: (N, 10) class scores.
    Rules: 2 to 4 nn.Linear layers, hidden layers of at most 256 neurons, no convolutions.
    """
    hidden1 = 200 # Neurons in first hidden layer
    hidden2 = 200 # Neurons in second hidden layer
    model = nn.Sequential(
        Standardize(),
        nn.Flatten(),
        nn.Linear(28*28,hidden1), 
        nn.BatchNorm1d(hidden1),
        nn.ReLU(),
        nn.Dropout(p=0.2),
        nn.Linear(hidden1,hidden2), 
        nn.BatchNorm1d(hidden2),
        nn.ReLU(),
        nn.Dropout(p=0.2),
        nn.Linear(hidden2,hidden2), 
        nn.BatchNorm1d(hidden2),
        nn.ReLU(),
        nn.Linear(hidden2,10)
        )
    return model


def build_cnn():
    """A new, untrained CNN as an nn.Sequential.

    Input: images of shape (N, 1, 28, 28) with pixel values in [0, 1]. Output: (N, 10) class scores.
    Rules: 1 to 3 nn.Conv2d layers (at most 64 channels, kernels at most 5 x 5), then
    1 to 2 nn.Linear layers (hidden layer of at most 128 neurons); at most 100,000 parameters.
    """

    model = nn.Sequential(
        Standardize(),
        nn.Conv2d(1,32,5,padding=2), # From 1 layer to 16 using 1 layer of zero-padding
        nn.BatchNorm2d(32),
        nn.GELU(),
        nn.MaxPool2d(2), # Cuts size in half to 16x14x14
        nn.Dropout(p=0.2),
        nn.Conv2d(32,32,3,padding=1), # From 1 layer to 16 using 1 layer of zero-padding
        nn.BatchNorm2d(32),
        nn.GELU(),
        nn.MaxPool2d(2), # Cuts size in half to 16x7x7
        nn.Dropout(p=0.2),
        nn.Conv2d(32,2,3,padding=1), # From 16 layers to 2 using 1 layer of zero-padding
        nn.BatchNorm2d(2),
        nn.GELU(),
        nn.Dropout(p=0.2),
        nn.Flatten(), # Flatten to single 1D vector
        nn.Linear(2*7*7,100), # Fully connected hidden layer
        nn.BatchNorm1d(100),
        nn.GELU(),
        # nn.Dropout(p=0.2),
        nn.Linear(100,10) # Fully connected hidden layer
    )

    return model

def train_model(model, X_train, y_train, X_val, y_val, epochs):
    """Train `model` for `epochs` epochs on the training images, and return the trained network.

    X_train, X_val: float32 tensors of shape (N, 1, 28, 28) with values in [0, 1].
    y_train, y_val: int64 tensors of shape (N,) with the digits 0-9.
    Train only on the training images; use the validation images to choose settings and to monitor training.
    """

    train_loader = DataLoader(TensorDataset(X_train,y_train),batch_size=64,shuffle=True)
    loss_fn = nn.CrossEntropyLoss() # Applies softmax to outputs and computes log
    optimizer = torch.optim.Adam(model.parameters(),lr=1e-3) # Pass trainable parameters to optimizer and set initial learning rate
    augment = v2.Compose([
        v2.RandomAffine(
            degrees=10,
            translate=(0.05,0.05),
            fill=0
        )
    ])

    for epoch in range(epochs):
        for images, labels in train_loader:
            images = augment(images) # Rotate and shift a little
            loss = loss_fn(model(images),labels) # Forward pass w/ loss
            optimizer.zero_grad() # Zeroes all previous gradients
            loss.backward() # Compute gradients using autodiff
            optimizer.step() # Update weights and bias
        # print(f"epoch {epoch}: training accuracy {100*accuracy(model, X_train, y_train):.1f}%")
        # print(f"epoch {epoch}: validation accuracy {100*accuracy(model, X_val, y_val):.1f}%")

    return model


if __name__ == "__main__":
    EPOCHS = {"mlp": 10, "cnn": 10}          # choose the number of epochs for each network
    torch.manual_seed(0)
    X_train, y_train, X_val, y_val, _, _ = load_mnist()     # the test images are for evaluate.py only

    for name, build in (("mlp", build_mlp), ("cnn", build_cnn)):
        model = train_model(build(), X_train, y_train, X_val, y_val, EPOCHS[name])
        torch.save(model.state_dict(), f"{name}.pt")
        print(f"{name.upper()}: validation accuracy {100 * accuracy(model, X_val, y_val):.1f}%, saved {name}.pt")
