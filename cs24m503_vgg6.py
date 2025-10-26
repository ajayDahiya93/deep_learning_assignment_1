# Imports and configs: core PyTorch, torchvision for datasets/transforms,
# and Weights & Biases for experiment tracking
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import wandb

# Define model VGG6:
# VGG-style configuration list:
# integers = number of output channels for Conv layers
# 'M' = MaxPool layer
cfg_vgg6 = [64, 'M', 128, 'M', 256, 256, 'M']

def make_layers(cfg, batch_norm=False, activation_fn=nn.ReLU):
    """
    Build a feature extractor based on a simple VGG-like configuration.
    - cfg: list describing conv channels and pooling
    - batch_norm: whether to add BatchNorm after conv
    - activation_fn: activation class to use (e.g., nn.ReLU)
    """
    layers = []
    in_channels = 3  # CIFAR-10 has 3-channel RGB images
    for v in cfg:
        if v == 'M':
            # Downsample spatial resolution by 2 via MaxPool
            layers += [nn.MaxPool2d(kernel_size=2, stride=2)]
        else:
            # 3x3 convolution with padding=1 keeps spatial size
            conv2d = nn.Conv2d(in_channels, v, kernel_size=3, padding=1)
            if batch_norm:
                # Conv -> BatchNorm -> Activation
                layers += [conv2d, nn.BatchNorm2d(v), activation_fn()]
            else:
                # Conv -> Activation
                layers += [conv2d, activation_fn()]
            in_channels = v  # Update for next layer
    return nn.Sequential(*layers)

class VGG6(nn.Module):
    """
    Compact VGG-style CNN for CIFAR-10.
    Assumes input images are 32x32; after three MaxPools: 32 -> 16 -> 8 -> 4
    Final feature map: 256 channels with 4x4 spatial size => 256*4*4 features.
    """
    def __init__(self, cfg, num_classes=10, batch_norm=True, activation_fn=nn.ReLU):
        super(VGG6, self).__init__()
        # Convolutional feature extractor
        self.features = make_layers(cfg, batch_norm, activation_fn)
        # Fully-connected classifier head
        self.classifier = nn.Sequential(
            nn.Linear(256 * 4 * 4, 512),
            activation_fn(),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        # Forward pass: features -> flatten -> classifier
        x = self.features(x)
        x = torch.flatten(x, 1)  # Flatten all but batch dim
        x = self.classifier(x)
        return x

# Prepare data loaders for CIFAR-10
def get_data_loaders(batch_size=64):
    """
    Returns train and test DataLoaders with standard CIFAR-10 augmentations for train.
    Normalization uses CIFAR-10 dataset mean/std.
    """
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),        # Mild spatial augmentation
        transforms.RandomHorizontalFlip(),           # Flip augmentation
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2023, 0.1994, 0.2010)),
    ])
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2023, 0.1994, 0.2010)),
    ])
    # Download datasets (if not present) and apply transforms
    trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform_train)
    testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform_test)
    # Build data loaders
    trainloader = DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=2)
    testloader = DataLoader(testset, batch_size=batch_size, shuffle=False, num_workers=2)
    return trainloader, testloader

# Evaluation function: computes accuracy over a given DataLoader
def evaluate(model, loader, device):
    model.eval()  # Set to eval mode (affects BatchNorm/Dropout)
    correct, total = 0, 0
    with torch.no_grad():  # Disable gradients for speed/memory
        for data, target in loader:
            data, target = data.to(device), target.to(device)
            outputs = model(data)
            _, predicted = outputs.max(1)  # Class with highest logit
            total += target.size(0)
            correct += predicted.eq(target).sum().item()
    return 100. * correct / total  # Return accuracy percentage

# Optimizer Factory: create optimizer by name with given lr
def get_optimizer(name, model_params, lr):
    if name == "SGD":
        return optim.SGD(model_params, lr=lr, momentum=0.9)
    elif name == "Nesterov-SGD":
        return optim.SGD(model_params, lr=lr, momentum=0.9, nesterov=True)
    elif name == "Adam":
        return optim.Adam(model_params, lr=lr)
    elif name == "Adagrad":
        return optim.Adagrad(model_params, lr=lr)
    elif name == "RMSprop":
        return optim.RMSprop(model_params, lr=lr)
    elif name == "Nadam":
        return optim.NAdam(model_params, lr=lr)
    else:
        raise ValueError(f"Unknown optimizer {name}")

# Training function: runs one training job with provided W&B config
def train_model(config=None):
    # Initialize a W&B run; config may come from a sweep agent
    with wandb.init(project="vgg6_cifar10_colab", config=config):
        config = wandb.config
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Map activation names to PyTorch activation classes
        activations = {
            "ReLU": nn.ReLU,
            "Sigmoid": nn.Sigmoid,
            "Tanh": nn.Tanh,
            "SiLU": nn.SiLU,
            "GELU": nn.GELU
        }
        # Default to ReLU if not found
        act_fn = activations.get(config.activation, nn.ReLU)

        # Build data loaders per config
        train_loader, test_loader = get_data_loaders(config.batch_size)

        # Create model, loss, and optimizer
        model = VGG6(cfg_vgg6, batch_norm=True, activation_fn=act_fn).to(device)
        criterion = nn.CrossEntropyLoss()
        optimizer = get_optimizer(config.optimizer, model.parameters(), config.lr)

        # Training loop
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

            # Evaluate on train and test after each epoch
            train_acc = evaluate(model, train_loader, device)
            test_acc = evaluate(model, test_loader, device)

            # Log metrics to W&B
            wandb.log({
                "epoch": epoch,
                "train_loss": running_loss / len(train_loader),
                "train_acc": train_acc,
                "val_acc": test_acc
            })

            print(f"Epoch [{epoch+1}/{config.epochs}] - Loss: {running_loss/len(train_loader):.4f}, "
                  f"Train Acc: {train_acc:.2f}%, Val Acc: {test_acc:.2f}%")
            
        # #Uncomment the below lines to save the best model    
        # NOTE: This block checks only the final epoch's test_acc against 0.0,
        # so it will save the model if final test_acc > 0.0.
        # If you want "best across epochs", track best_test_acc inside the epoch loop.
        # best_test_acc = 0.0
        # if test_acc > best_test_acc:
            # best_test_acc = test_acc
            # print(f"New best model found! Accuracy: {best_test_acc:.2f}%. Saving model...")
            # # Save the model's parameters into the current W&B run directory
            # model_save_path = f"{wandb.run.dir}/best_model.pth"
            # torch.save(model.state_dict(), model_save_path)

# Run W&B sweep:
# - method: grid => exhaustively tries all combinations
# - parameters: activation/optimizer/lr/batch_size combos with fixed epochs
sweep_config = {
    'method': 'grid',
    'parameters': {
        'activation': {'values': ['ReLU', 'Sigmoid', 'Tanh', 'SiLU', 'GELU']},
        'optimizer': {'values': ['SGD', 'Adam', 'RMSprop', 'Adagrad', 'Nadam']},
        'lr': {'values': [0.001, 0.01, 0.1]},
        'batch_size': {'values': [32, 64]},
        'epochs': {'value': 20}
    }
}

# Authenticate, create the sweep, and start an agent that runs train_model for each combo
wandb.login()
sweep_id = wandb.sweep(sweep_config, project="vgg6_cifar10")
wandb.agent(sweep_id, function=train_model)