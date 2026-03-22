# Neural Network from Scratch Tutorial

This project is done by Aloy in an effort to build a Neural Network from scratch using cupy, which is a library similar to numpy but supports cuda acceleration.

Below is the guide to run the project, as well as the arguments guide and some basic knowledge about Neural Networks under the hood.

## Step by step guide to run the Neural Network Script
### 1. Create a virtual environment
Go to your terminal and create a virtual environment to begin with
```aiignore
python -m venv .venv
./.venv/Scripts/activate
```

### 2. Download libraries
You may go to your terminal and download the necessary libraries to run the script:
```aiignore
pip install -r requirements.txt
```

### 3. Running the script
After installing the necessary dependencies, you may begin by running this following command:
```aiignore
python MNIST.py
```
In this script, it will load the MNIST dataset from tensorflow, create our custom Neural Network model, and run the model for training and testing.

## Argument explanation
Below are the arguments used to fully customize our Neural Network model, as well as explanation towards the model architecture at the very end.
```aiignore
python MNIST.py --lr=0.0005 --epochs=80 --batch_size=32 --lambda_l2=0.0001 --lr_decay=0.95 --optimizer=AdamW --dropout_rate=0.0 --no_early_stopping --plot_dataset_images 
```
1. `--lr`: Learning Rate used to train the model (Default: 0.001)
2. `--epochs`: **Epochs**, number of iterations during the model training phase (Default: 100)
3. `--batch_size`: **Batch Size**, the number of training images being trained at once for each parameters update (Default: 64)
4. `--lambda_l2`: **Weight Decay Penalty**, which is added during backpropagation and weights update if using AdamW optimizer
5. `--lr_decay`: **Learning Rate Decay**, useful to reduce the learning rate gradually after each epoch so that the model grows stable towards the global minima
6. `--optimizer`: **Optimizer**, algorithms that are used to update the parameters' gradients in the Neural Network model
7. `--dropout_rate`: **Dropout**, adjusting the percentage of neurons to be randomly removed to reduce overfitting and simplifies the model to learn
8. `--no_early_stopping`: **Early Stopping Toggle**. By default, the early stopping threshold is applied in the Neural Network model. If want to disable, user may add this argument when running the script
9. `--plot-dataset-images`: **Plot Dataset Image Toggle**. User can toggle this on to view some MNIST dataset samples

## Neural Network Model Architecture and Extra Tips
Our custom Neural Network Model consists of 2 hidden layers, along with an input layer and an output layer. Below are the structure and enhancements of our model.
### 1. Parameters Initialization
```aiignore
    def initialize_parameters(self, X):
        num_class = 10
        m, n = X.shape  # X dimension = (60000, 784)
        W1 = cp.random.randn(n, 128) * cp.sqrt(2 / n)  # (784, 128)
        b1 = cp.zeros((1, 128))  # (60000, 128)

        W2 = cp.random.randn(128, 64) * cp.sqrt(2 / 128)  # (128, 64)
        b2 = cp.zeros((1, 64))  # (60000, 64)

        W3 = cp.random.randn(64, 10) * cp.sqrt(2 / 64)  # (64, 10)
        b3 = cp.zeros((1, 10))  # (60000, 10)

        return W1, b1, W2, b2, W3, b3
```
Since our model consists of 2 hidden layers, we will be having 3 weights and bias, each represents the weights and biases in the input layer, 1st hidden layer and 2nd hidden layer. There's no weights and bias in the output layer as it is used to calculate probability score of each class.

Our model also implements He initialization in our weights and bias setup to ensure stability and prevent the values from exploding.

### 2. Forward Propagation
In Neural Network, the process of passing the parameters into the model is similar to a logistic regression, where we perform a linear model and then pass it into an activation function to capture non-linear relationship between features.

However, the difference between logistic regression and Neural Network is that logistic regression only has an input layer mapped to an output layer, while Neural Network or often called as Multi Layered Perceptron (MLP), consists of hidden layers between input and output, which results in the need of chain connection.

In our custom model, we have chosen ReLU as our activation function due to compute cost efficiency and easy to process.
```math
a_1 = ReLU(XW_1 + b_1) [\text{Input layer to 1st hidden layer}]
a_2 = ReLU(a_1W_2 + b_2) [\text{1st hidden layer to 2nd hidden layer}]
a_3 = Softmax(a_2W_3 + b_3) [\text{2nd hidden layer to output layer}]
```
In the final layer, we use softmax instead of ReLU, as we want to convert the output value into probabilistic value across all classes (Meaning the probability of each class being the final predicted result)

### 3. Backpropagation
Similar to all machine learning models, the heart behind allowing a model to learn is to tune its weights and biases until the loss is minimized.

In our Neural Network, we have implemented Cross-Entropy Loss function, which is commonly used to calculate the loss for ML models with multi-label tasks, as well as chain rule to calculate the gradient for each weight and bias across all layers

Essentially, since each layers moving forward takes the values of the previous layer and stack up with the current's layer weights and biases, the output value at the final layer is also affected by the initial input layer weight and bias, though slightly. 

Thus, we would need to find out how much change we need to make on weights and biases across all layers since they're tied together, and to do so we would need chain rule to find the change of previous layers weight and bias towards the newer layers.

```math
\begin{aligned}
    \text{ReLU}'(x) &= \begin{cases} 1 & \text{if } x > 0 \\ 0 & \text{else} \end{cases} \\
    \\
    dz_3 &= \hat{y} - y && \text{(60000, 10)} \\
    dw_3 &= \frac{1}{n} a_2^\top \cdot dz_3 + \lambda W_3 && \text{(64, 10)} \\
    db_3 &= \frac{1}{n} \sum dz_3 && \text{(1, 10)} \\
    \\
    dz_2 &= (dz_3 \cdot W_3^\top) \odot \text{ReLU}'(z_2) && \text{(60000, 64)} \\
    dw_2 &= \frac{1}{n} a_1^\top \cdot dz_2 + \lambda W_2 && \text{(128, 64)} \\
    db_2 &= \frac{1}{n} \sum dz_2 && \text{(1, 64)} \\
    \\
    dz_1 &= (dz_2 \cdot W_2^\top) \odot \text{ReLU}'(z_1) && \text{(60000, 128)} \\
    dw_1 &= \frac{1}{n} X^\top \cdot dz_1 + \lambda W_1 && \text{(784, 128)} \\
    db_1 &= \frac{1}{n} \sum dz_1 && \text{(1, 128)}
\end{aligned}
```

### 4. Optimizers
In Neural Network, the most common way to update the model's weights and biases is through Stochastic Gradient Descent (SGD). However, that is proved to be slow and takes many iterations due to its low momentum when the slope is flat, which also lead to local minimum trap. 

To counter this, many advanced optimization techniques are introduced in modern time and our custom model has implemented some of them as below:


| Optimizer | Description                                                                                                                                                                                                                                       |
|:----------|:--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| **SGD**   | Easy to compute but slow and takes more iterations.                                                                                                                                                                                               |
| **SGDM**  | Added momentum which increases the model convergence speed and helps reduce the number of iterations.                                                                                                                                             |
| **Adam**  | Implement both momentum and RMSProp technique which makes it advanced in both reducing significant amount of iterations and smoothen the convergence graph with less fluctuations.                                                                |
| **AdamW** | Addresses the inefficiency of implementing L2 regularization in loss function, which reduces its effect through chain derivative in backpropagation. Instead, it adds L2 regularization penalty (weight decay) directly during parameters update. |


### 5. Learning Rate Scheduler
Learning rate scheduler is very important as it helps to adjust the learning rate based on the model training curve steepness. Think of LR Scheduler as a smart break system, when the loss curve is steep, the break will speed up to allow the model to get past through the steep quickly to minimize the loss. Likewise when the loss curve is flat, the break will slow down to allow the model to converge at a stable pace.

Due to complexity, our custom Neural Network model only implements the most basic constant LR scheduler, which gradually decreases the LR value over higher epochs to enable the model to be more stable when it converges at the end without overshooting the global minimum.

**For more details about Neural Network structure, I highly recommend to read the deep learning tips and tricks guide in the "Deep Learning Theory Guide" folder**