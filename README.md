# MNIST_Neural_Network

## Main ideas
Created a simple two-layer neural network in Python built from scratch using only NumPy. With the structure of 784 nodes -> 64 nodes -> 10 nodes. The network used ReLU and softmax functions, forward propagation, backpropagation, and cross-entropy loss to maintain high accuracy learning (approximately 97%).

## Requirements
- Python 3
- `numpy`

## Project Structure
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
