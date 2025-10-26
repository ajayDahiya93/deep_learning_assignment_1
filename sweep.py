
import wandb
from train import train_model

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

wandb.login()
sweep_id = wandb.sweep(sweep_config, project="vgg6_cifar10")
wandb.agent(sweep_id, function=train_model)
