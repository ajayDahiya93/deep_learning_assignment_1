# VGG6 CIFAR-10 Training Project

This project implements a modular training pipeline for the VGG6 convolutional neural network on the CIFAR-10 dataset using PyTorch and Weights & Biases (W&B).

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

## 📁 Project Structure

- `model.py` – Defines the VGG6 architecture and layer construction.
- `data.py` – Loads and augments CIFAR-10 dataset.
- `evaluate.py` – Contains evaluation logic to compute accuracy.
- `train.py` – Training loop and optimizer setup.
- `sweep.py` – W&B sweep configuration and execution.
- `cs24m503_vgg6.py` – Contains full code and can be use as a back up option.

## 🛠️ Installation

```bash
# Clone the repository
https://github.com/ajayDahiya93/deep_learning_assignment_1.git
cd deep_learning_assignment_1

# Create virtual environment (optional)
python -m venv venv
source venv/bin/activate  # On Windows use venv\Scriptsctivate

# Install dependencies
pip install torch torchvision wandb
```

## 🚀 Running Training

To run a single training job:
```bash
python train.py
```

To run a W&B sweep:
```bash
python sweep.py
```

## 📥 Model Download Note
**Note:** The model was re-run using the best configuration to download the final weights. In the second run, it achieved a validation accuracy of 87.34%. This trained model has been saved and uploaded to the GitHub repository for reference and reproducibility.

