# CIFAR-10 Deep Learning Project

This project implements and analyzes convolutional neural networks (CNNs) for image classification on the CIFAR-10 dataset. The focus lies on model design, training strategies, cross-validation, hyperparameter analysis, and final evaluation.


## Project Structure

```text
.
├── data/                      # CIFAR-10 dataset (local copy)
├── wandb/                     # Weights & Biases logs
├── main.ipynb                 # main notebook (training, analysis, results)
├── examsafe_cifar10_best.pth  # final selected model
├── requirements.txt           # project dependencies
├── README.md                  # project description
└── .gitignore
```


## Methodology

The project follows a structured deep learning workflow:

- Data preprocessing and normalization of CIFAR-10 images
- Custom PyTorch dataset and data loaders
- Baseline CNN architecture and improved final model
- K-fold cross-validation to estimate model stability
- Hyperparameter analysis (learning rate, batch size etc..)
- Overfitting sanity check
- Final model training with learning rate scheduling
- Evaluation on the held-out test set
- Visualization of predictions


## Model Architecture

The final model is a deeper convolutional neural network with:
- stacked convolutional blocks (Conv → BatchNorm → ReLU)
- max pooling for spatial downsampling
- global average pooling for parameter-efficient classification
- Kaiming weight initialization

Training is performed using SGD with momentum, weight decay, and a multi-step learning rate scheduler.


## How to Run
1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Open the main notebook:
```bash
jupyter notebook main.ipynb
```

## Notes

The CIFAR-10 dataset is loaded locally in the data/ folder.

Weights & Biases (wandb) is used for experiment tracking.

The final model checkpoint is stored in examsafe_cifar10_best.pth.


## Conclusion

This project demonstrates how systematic experimentation, model design, and validation strategies can significantly improve performance on a standard image classification task. The final model achieves strong generalization on CIFAR-10 while maintaining interpretability and training stability.