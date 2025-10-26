
import torch
import torch.nn as nn
import torch.optim as optim
import wandb
from model import VGG6, cfg_vgg6
from data import get_data_loaders
from evaluate import evaluate

def get_optimizer(name, model_params, lr):
    optimizers = {
        "SGD": lambda: optim.SGD(model_params, lr=lr, momentum=0.9),
        "Nesterov-SGD": lambda: optim.SGD(model_params, lr=lr, momentum=0.9, nesterov=True),
        "Adam": lambda: optim.Adam(model_params, lr=lr),
        "Adagrad": lambda: optim.Adagrad(model_params, lr=lr),
        "RMSprop": lambda: optim.RMSprop(model_params, lr=lr),
        "Nadam": lambda: optim.NAdam(model_params, lr=lr)
    }
    return optimizers.get(name, lambda: ValueError(f"Unknown optimizer {name}"))()

def train_model(config=None):
    with wandb.init(project="vgg6_cifar10_colab", config=config):
        config = wandb.config
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        activations = {
            "ReLU": nn.ReLU,
            "Sigmoid": nn.Sigmoid,
            "Tanh": nn.Tanh,
            "SiLU": nn.SiLU,
            "GELU": nn.GELU
        }
        act_fn = activations.get(config.activation, nn.ReLU)

        train_loader, test_loader = get_data_loaders(config.batch_size)
        model = VGG6(cfg_vgg6, batch_norm=True, activation_fn=act_fn).to(device)
        criterion = nn.CrossEntropyLoss()
        optimizer = get_optimizer(config.optimizer, model.parameters(), config.lr)

        for epoch in range(config.epochs):
            model.train()
            running_loss = 0.0
            for data, target in train_loader:
                data, target = data.to(device), target.to(device)
                optimizer.zero_grad()
                outputs = model(data)
                loss = criterion(outputs, target)
                loss.backward()
                optimizer.step()
                running_loss += loss.item()

            train_acc = evaluate(model, train_loader, device)
            test_acc = evaluate(model, test_loader, device)

            wandb.log({
                "epoch": epoch,
                "train_loss": running_loss / len(train_loader),
                "train_acc": train_acc,
                "val_acc": test_acc
            })

            print(f"Epoch [{epoch+1}/{config.epochs}] - Loss: {running_loss/len(train_loader):.4f}, "
                  f"Train Acc: {train_acc:.2f}%, Val Acc: {test_acc:.2f}%")
