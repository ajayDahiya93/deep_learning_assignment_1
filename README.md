# README

## Below tools used with it's versions

- Name: pip
  - Version: 24.1.2
- Name: torch
  - Version: 2.6.0+cu124
- Name: torchvision
  - Version: 0.21.0+cu124
- Name: wandb
  - Version: 0.21.0

## Experiment Details
This experiment involves 130 iterations, covering all possible combinations of the following hyperparameters:

- Activation Functions: ReLU, Sigmoid, Tanh, SiLU, GELU
- Optimizers: SGD, Adam, RMSprop, Adagrad, Nadam
- Learning Rates: 0.001, 0.01, 0.1
- Batch Sizes: 32, 64
- Epochs: 20

After identifying the best-performing models from these combinations, additional runs were manually conducted using a batch size of 128 and epochs of 50 and 100 to further evaluate performance.

## How to Run

1. Ensure all required tools and dependencies are installed.
2. Execute the script: cs24m503_vgg6.py

