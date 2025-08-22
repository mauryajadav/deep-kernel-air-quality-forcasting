import math
import torch
import gpytorch
from tqdm import trange
from early_stopping_pytorch.pytorchtools import EarlyStopping
from data import return_data
from model import MixedSingleTaskGP
from sklearn.metrics import mean_squared_error
from time import time
from gpytorch.kernels import Kernel
import sys
from tqdm import tqdm
from torch import nn
import torch.nn.functional as F
import networkx as nx
import matplotlib.pyplot as plt
import torch.nn as nn
import itertools

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class DeepLearningKernel(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, 512)
        self.fc2 = nn.Linear(512, 512)
        self.fc3 = nn.Linear(512, 256)
        self.dropout = nn.Dropout(0.2)
        self.batch_norm1 = nn.BatchNorm1d(512)
        self.batch_norm2 = nn.BatchNorm1d(512)
        self.batch_norm3 = nn.BatchNorm1d(256)

        self.fc_out = nn.Linear(256, output_dim)
        self.matern_kernel = gpytorch.kernels.MaternKernel(nu=2.5)

    def forward(self, x):
        x = F.leaky_relu(self.fc1(x))
        x = self.batch_norm1(x)
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.batch_norm2(x)
        x = self.dropout(x)
        x = F.relu(self.fc3(x))
        x = self.batch_norm3(x)
        x = self.fc_out(x)

        return self.matern_kernel(x)




class NeuralKernelNetwork(nn.Module):
    def __init__(self, kernels):
        super(NeuralKernelNetwork, self).__init__()
        self.kernels = nn.ModuleList(kernels)
        self.compositions = {}
        self.fc = nn.Sequential(
            nn.Linear(1, 512),
            nn.ReLU(),
            nn.Linear(512, len(kernels)),
            nn.Softmax(dim=-1),
        )

    def forward(self, x):
        input_dim = x.size(-1)
        self.fc[0] = nn.Linear(input_dim, 512)
        x = self.fc(x)
        weights = x.unsqueeze(-1)
        composition = self.compose_kernels(weights)

        return composition

    def find_best_composition(
        self,
        train_x,
        train_y,
        valid_x,
        valid_y,
        cat_indices,
        kernel_combinations,
        num_epochs,
        learning_rate,
    ):
        best_loss = float("inf")
        best_composition = None

        for _ in range(num_epochs):
            composition = self.compose_kernels(
                kernel_combinations, train_x, train_y, valid_x, valid_y, cat_indices
            )
            loss = self.evaluate_composition(
                train_x, train_y, valid_x, valid_y, cat_indices, composition
            )

            if loss < best_loss:
                best_loss = loss
                best_composition = composition

        return best_composition

    def compose_kernels(
        self, kernel_combinations, train_x, train_y, valid_x, valid_y, cat_indices
    ):
        operations = ["+", "*"]
        op_combinations = list(
            itertools.product(operations, repeat=len(self.kernels) - 1)
        )

        best_combination = None
        best_loss = float("inf")

        for op_combination in op_combinations:
            composition = self.compute_expression_tree(
                kernel_combinations, op_combination
            )

            loss = self.evaluate_composition(
                train_x, train_y, valid_x, valid_y, cat_indices, composition
            )

            if loss < best_loss:
                best_loss = loss
                best_combination = composition

        return best_combination

    def compute_expression_tree(self, kernels, op_combination):
        stack = []
        for i, kernel in enumerate(kernels):
            stack.append(kernel)
            if i < len(op_combination):
                operation = op_combination[i]
                stack.append(operation)

        while len(stack) > 1:
            operand2 = stack.pop()
            operator = stack.pop()
            operand1 = stack.pop()
            composition = (
                operand1 + operand2 if operator == "+" else operand1 * operand2
            )
            stack.append(composition)

        return stack[0]

    def evaluate_composition(
        self, train_x, train_y, valid_x, valid_y, cat_indices, composition
    ):
        if composition in self.compositions:
            return self.compositions[composition]
        likelihood = gpytorch.likelihoods.GaussianLikelihood()
        print(composition)
        model = MixedSingleTaskGP(
            train_X=train_x,
            train_Y=train_y.unsqueeze(1),
            cat_dims=cat_indices,
            kernel=composition,
            likelihood=likelihood,
        ).to(device)

        loss = train_model(model, train_x, train_y)
        _, valid_rmse = evaluate_model(model, valid_x, valid_y)
        combined_loss = valid_rmse
        self.compositions[composition] = combined_loss
        return combined_loss


def train_model(
    model, train_x, train_y, epochs=1, warm_up=5, lr=0.1, early_stop_patience=10
):
    model.train()
    model.likelihood.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    mll = gpytorch.mlls.ExactMarginalLogLikelihood(model.likelihood, model)
    early_stopping = EarlyStopping(patience=early_stop_patience)

    for epoch in range(epochs):
        with tqdm(
            total=len(train_x), desc=f"Epoch {epoch+1}/{epochs}", unit=" samples"
        ) as progress_bar:
            optimizer.zero_grad()
            output = model(train_x)
            loss = -mll(output, train_y)
            loss.backward()
            optimizer.step()

            if epoch > warm_up:
                early_stopping(loss, model)
                if early_stopping.early_stop:
                    print("Early stopping")
                    break

            progress_bar.set_postfix(loss=loss.item())
            progress_bar.update(len(train_x))

    return loss.item()


def evaluate_model(model, test_x, test_y):
    model.eval()
    model.likelihood.eval()
    with torch.no_grad(), gpytorch.settings.fast_pred_var():
        observed_pred = model(test_x)
    rmse = math.sqrt(mean_squared_error(test_y, observed_pred.mean.cpu()))
    return observed_pred, rmse


def automatic_kernel_search(train_x, train_y, valid_x, valid_y, cat_indices, epochs):
    input_dim = train_x.shape[-1]
    output_dim = train_y.shape[-1]
    kernel_combinations = [
        gpytorch.kernels.RBFKernel(),
        gpytorch.kernels.MaternKernel(
            nu=0.5,
        ),
        gpytorch.kernels.MaternKernel(
            nu=1.5,
        ),
        gpytorch.kernels.CosineKernel(),
        gpytorch.kernels.RQKernel(),
        gpytorch.kernels.PeriodicKernel(active_dims=[7]),
        # DeepLearningKernel(input_dim=input_dim, output_dim=output_dim),
    ]

    best_loss = float("inf")
    best_kernel = None

    nkn = NeuralKernelNetwork(kernel_combinations)
    best_nknkernel = nkn.find_best_composition(
        train_x,
        train_y,
        valid_x,
        valid_y,
        cat_indices,
        kernel_combinations,
        search_epochs,
        learning_rate=0.01,
    )
    print("Best composition:", best_nknkernel)
    likelihood = gpytorch.likelihoods.GaussianLikelihood()
    model = MixedSingleTaskGP(
        train_X=train_x,
        train_Y=train_y.unsqueeze(1),
        cat_dims=cat_indices,
        kernel=best_nknkernel,
        likelihood=likelihood,
    ).to(device)
    kwargs = {"epochs": epochs, "warm_up": 5, "lr": 0.05, "early_stop_patience": 10}
    loss = train_model(model, train_x, train_y, **kwargs)
    observed_pred, valid_rmse = evaluate_model(model, valid_x, valid_y)
    print("Loss=", loss)
    print("RMSE=", valid_rmse)
    if valid_rmse < best_loss:
        best_loss = valid_rmse
        best_kernel = best_nknkernel

    kernel_combinations = [
        gpytorch.kernels.RBFKernel(),
        gpytorch.kernels.MaternKernel(
            nu=0.5,
        ),
        gpytorch.kernels.MaternKernel(
            nu=1.5,
        ),
        gpytorch.kernels.CosineKernel(),
        gpytorch.kernels.RQKernel(),
        gpytorch.kernels.PeriodicKernel(active_dims=[7]),
        DeepLearningKernel(input_dim=input_dim, output_dim=output_dim),
    ]
    for kernel in kernel_combinations:
        likelihood = gpytorch.likelihoods.GaussianLikelihood()
        model = MixedSingleTaskGP(
            train_X=train_x,
            train_Y=train_y.unsqueeze(1),
            cat_dims=cat_indices,
            kernel=kernel,
            likelihood=likelihood,
        ).to(device)
        print(kernel)
        kwargs = {"epochs": epochs, "warm_up": 5, "lr": 0.05, "early_stop_patience": 10}
        loss = train_model(model, train_x, train_y, **kwargs)
        observed_pred, valid_rmse = evaluate_model(model, valid_x, valid_y)
        print("Loss=", loss)
        print("RMSE=", valid_rmse)
        if valid_rmse < best_loss:
            best_loss = valid_rmse
            best_kernel = kernel
    return best_kernel


def main(fold, random_state, data_str, search_epochs, best_kernel_epochs):
    if data_str == "march":
        data_str = "_mar"
    elif data_str == "march_nsgp":
        data_str = "_mar_nsgp"
    else:
        data_str = ""

    train_x, train_y, test_x, test_y, cat_indices, DELTA = return_data(
        fold=fold, type="time_feature", scale=True, data_str=data_str
    )
    train_size = int(0.25 * len(train_x))
    train_x = train_x[:train_size]
    train_y = train_y[:train_size]

    search_kernel = automatic_kernel_search(
        train_x, train_y, test_x, test_y, cat_indices, epochs=search_epochs
    )
    # search_kernel, best_model = automatic_kernel_search(
    #     train_x, train_y, test_x, test_y, cat_indices, epochs=search_epochs
    # )
    # search_kernel=DeepLearningKernel(input_dim=input_dim, output_dim=output_dim)
    # search_kernel=gpytorch.kernels.RBFKernel()
    print("Automatic Kernel Search Complete. Best Kernel:", search_kernel)

    likelihood = gpytorch.likelihoods.GaussianLikelihood()
    # model = best_model
    model = MixedSingleTaskGP(
        train_X=train_x,
        train_Y=train_y.unsqueeze(1),
        cat_dims=cat_indices,
        kernel=search_kernel,
        likelihood=likelihood,
    ).to(device)

    best_kernel_kwargs = {
        "epochs": best_kernel_epochs,
        "warm_up": 5,
        "lr": 0.05,
        "early_stop_patience": 10,
    }
    loss = train_model(model, train_x, train_y, **best_kernel_kwargs)
    observed_pred, rmse = evaluate_model(model, test_x, test_y)

    print("Training with Best Kernel Complete.")
    print("Loss:", loss)
    print("RMSE:", rmse)

    torch.save(
        model.state_dict(),
        f"final_models/{data_str}_data/fold_{fold}_random_state_{random_state}",
    )


if __name__ == "__main__":
    fold = int(sys.argv[1])
    random_state = int(sys.argv[2])
    data_str = str(sys.argv[3])
    search_epochs = int(sys.argv[4])
    best_kernel_epochs = int(sys.argv[5])
    main(fold, random_state, data_str, search_epochs, best_kernel_epochs)
