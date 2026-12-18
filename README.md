# MNIST_Neural_Network

## Main ideas
Created a simple two-layer neural network in Python built from scratch using only NumPy. With the structure of 784 nodes -> 64 nodes -> 10 nodes. The network used ReLU and softmax functions, forward propagation, backpropagation, and cross-entropy loss to maintain high accuracy learning (97.16% on the test set, with the learning rate of 0.1, batch 64, 10 epochs).

This is the first time I interact with Python, with the help and structure-guidance of AI, I self calculated the forward pass and partial derivatives of back-propagation of the neural network.

## Requirements
- Python 3
- `numpy`

## Project Structure
mnist_train.csv, mnist_test.csv, can be downloaded via Kaggle main website.
Place mnist_train.csv and mnist_test.csv inside the mnist/ folder, then run the script:
```
python Network.py
```

```text
mnist/
├── mnist_train.csv
├── mnist_test.csv
├── saved_mnist_data.npy   # auto-generated cache
└── saved_mnist_test.npy   # auto-generated cache
