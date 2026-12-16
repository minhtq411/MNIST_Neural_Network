import numpy as np
from pathlib import Path

# Step 1: Data loading and preparation
# idea: read and then save so it will be easier to load

# read datas from csv files, but check if there is already read or have to start again
# save them into arrays so that it can be easier to read next time
base_dir = Path("mnist")
test_data_path = base_dir / "saved_mnist_test.npy"
train_data_path = base_dir / "saved_mnist_data.npy"

if test_data_path.exists():
    test_data = np.load(test_data_path)
else:
    test_data = np.loadtxt("mnist/mnist_test.csv", delimiter=",", skiprows=1)
    np.save(test_data_path, test_data)

if train_data_path.exists():
    train_data = np.load(train_data_path)
else:
    train_data = np.loadtxt("mnist/mnist_train.csv", delimiter=",", skiprows=1)
    np.save(train_data_path, train_data)

# slicing saved arrays into 2 parts: 
# 1. y is solution (label)
# 2. x is 784 other columns (pixel brightness)
# labels if want to use need to turn from float to int (loadtxt returns float)
x_train = train_data[:, 1:]
y_train = train_data[:, 0].astype(int)
x_test = test_data[:, 1:]
y_test = test_data[:, 0].astype(int)

# normalisation into [0,1] range instead of [0,255] range
x_train = x_train / 255
x_test = x_test / 255

# one-hot to turn into unit vectors so that labels is a column of unit vectors
one_hot_train = np.eye(10)[y_train]
one_hot_test = np.eye(10)[y_test]

# Step 2: Forward pass (simple 2 layers structure)
# Suppose input is 784 nodes, then middle layers will have (for example) 64, then output is 10
# Apply He initialisation to not make the variances exaggerate

# Generate relu function to put values non-negative
def relu(z):
    return np.maximum(z, 0)

# Generate softmax function to transform each row (an image) into probabilities that sum to 1
# Subtract the max to avoid integer overflow
def softmax(z):
    myMax = np.max(z, axis=1, keepdims=True)
    cur = np.exp(z - myMax)
    cur = cur / np.sum(cur, axis=1, keepdims=True)
    return cur

# Finalise forward pass
def forward_pass(x, w_1, b_1, w_2, b_2):
    z_1 = x @ w_1 + b_1
    a_1 = relu(z_1)
    z_2 = a_1 @ w_2 + b_2
    return (z_1, a_1, softmax(z_2))

# Step 3: Loss function
# Determine the loss function, find out how far did the network got wrong from the actual solution
# Can be calculated by using cross-entropy method
# Take np.clip to avoid log(0), take average so that can compare loss between different batches sizes
def cross_entropy(probability_vector, one_hot_input):
    new_vector = np.log(np.clip(probability_vector, 1e-12, 1.0)) * one_hot_input
    mySum = np.sum(new_vector, axis=1, keepdims=True)
    myAverage = np.mean(-mySum)
    return myAverage

# Step 4: Backpropagation
def backward(x, z_1, a_1, p, t, W_2):
    # note that p is softmax(z2) and t is one-hot result
    # x.shape[0] is the number of images that is being processed
    dz_2 = (p - t) / x.shape[0]
    dW_2 = a_1.T @ dz_2
    db_2 = dz_2.sum(axis=0)
    da_1 = dz_2 @ W_2.T
    dz_1 = da_1 * (z_1 > 0)
    dW_1 = x.T @ dz_1
    db_1 = dz_1.sum(axis=0)
    return (dW_2, db_2, dW_1, db_1)

# Step 5: Training loop
def trainingLoop(x, t, w_1, b_1, w_2, b_2):
    learning_rate = 0.1

    for i in range(10):
        perm = np.random.permutation(len(x))
        x = x[perm]
        t = t[perm]
        batch_size = 64

        # Divide into small batches
        for j in range(0, len(x), batch_size):
            sol = forward_pass(x[j : j + batch_size], w_1, b_1, w_2, b_2)
            z_1 = sol[0]
            a_1 = sol[1]
            p = sol[2]

            gradients = backward(x[j : j + batch_size], z_1, a_1, p, t[j : j + batch_size], w_2)
            dW_2 = gradients[0]
            db_2 = gradients[1]
            dW_1 = gradients[2]
            db_1 = gradients[3]

            w_1 -= learning_rate * dW_1
            w_2 -= learning_rate * dW_2
            b_1 -= learning_rate * db_1
            b_2 -= learning_rate * db_2

        p_check = forward_pass(x[:5000], w_1, b_1, w_2, b_2)[2]        
        print(cross_entropy(p_check, t[:5000]))

    return (w_1, b_1, w_2, b_2)

# Step 6: Evaluation
w_1 = np.random.randn(784, 64) * np.sqrt(2.0 / 784)
b_1 = np.zeros(64)
w_2 = np.random.randn(64, 10) * np.sqrt(2.0 / 64)
b_2 = np.zeros(10)
w_1, b_1, w_2, b_2 = trainingLoop(x_train[:60000], one_hot_train[:60000], w_1, b_1, w_2, b_2)
forward_pass_result = forward_pass(x_test, w_1, b_1, w_2, b_2)
toCompare = np.argmax(forward_pass_result[2], axis=1)
print(np.mean(toCompare == y_test))