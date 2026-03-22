# Neural Network in a nutshell
To explain in detail about how neural network learns and act similar to an artificial human brain, we will be using MNIST dataset (Number image from 0 to 9) as an example:

![Neural Network Architecture](../NN_Image/NN_Visualize_Image.png)
<p style="text-align: center;">2 layer Neural Network Architecture</p>

Let's break down the Neural Network Architecture into the 4 different layers:

## 1. Input Layer
This layer act as the data layer where we'll be feeding the data of a number image into the AI Neural Network model

![MNIST Dataset Sample](../NN_Image/MNIST_Sample.png)
<p style="text-align: center;">Sample of a MNIST Dataset</p>

So we'll be using a dataset which is called MNIST. It is a famous dataset that consists of 28x28 pixels of number images from 0 to 9. The structure is as below:

**Training Dataset:** (60000, 10) # 60000 data samples, 10 features ranging from number 0 to number 9\
**Testing Dataset:** (10000, 10) # 10000 data samples, 10 features ranging from number 0 to number 9

Based on the above image as an example, each image consists of 28x28 pixels (1 grid = 1 pixel), and each pixel values ranges from 0 to 1, with 0 as the darkest and 1 as the brightest.

Our goal will be to flatten the 28x28 pixels grid shown above into a vertical (784, 1) matrix which represents 784 neurons and feed it into the input layer. 

```math
\begin{equation}
X = 
\begin{bmatrix}
0\\
0\\
0.3\\
0.8\\
0.5\\
...\\
0\\
\end{bmatrix}
\end{equation}, 
\text{ Shape: (784, 1)}
```

<p style="text-align: center;">Matrix representation of pixel values of a MNIST image sample</p>

However, this X is only the matrix for a single MNIST dataset, for an entire MNIST training dataset, we will have 60000 different number images, thus our matrix will have a shape of (784, 60000):

```math
\begin{equation}
X = 
\begin{bmatrix}
0 & 0 & 0 & ... & 0\\
0 & 0.3 & 0.8 & ... & 0.3\\
0.3 & 0 & 0.7 & ... & 0.4\\
0.8 & 0 & 0 & ... & 0.3\\
0.5 & 0.3 & 0.2 & ... & 0\\
... & ... & ... & ... & ...\\
0 & 0 & 0.2 & ... & 0.1\\
\end{bmatrix}
\end{equation},
\text{ Shape: (784, 60000)}
```

<p style="text-align: center;">Matrix representation of MNIST dataset in input layer</p>

If you recall what you have learnt in linear regression, we will basically be doing a simple linear function $z = X\theta + b$ by passing in the weights and bias in the input layer to the first hidden layer.

```math
\begin{aligned}
z^{input} = X\theta^{input} + b^{input},\\
\text{Matrix Shape X: (60000, 784)}\\
\text{Matrix Shape $\theta^{input}$: (784, 128)}\\
\text{Matrix Shape $b^{input}$: (1, 128)}
\end{aligned}
```

Where:\
$z^{input}$: Input layer linear output\
$\theta^{input}$: Weights of input layer\
$b^{input}$ : Bias of input layer (or known as intercept)

**Additional Notes:** The shape of weights and bias are decided by ourselves, and we choose (784, 128) for the weights is such that we can do dot product with X matrix, while at the same time matching the number of neurons in the 1st hidden layer

Before we pass the final values, z into the 1st hidden layer, we will be introducing a new concept known as `activation function`.

- Since our neural network is quite complex as shown above, with 784-D instead of your usual 2D line graphs, it is inevitable that we will have non-linear relationships between the pixel values. 
- As a result, a normal linear regression shown above is not enough to capture the relationship between the values in input X. 
- Thus, we require a special function that can transform our current linear regression into a complex function that can understand non-linear relationship between input X values. This complex function is known as activation function, and there are 3 main types of activation function out there:

a) ReLU (Rectified Linear Units): Transform all negative values into 0, while keeping the positive values as it is\
`Formula:` $a^{input} = max(0, z^{input})$

Graph:
![ReLU Graph](../NN_Image/ReLU.png)

b) Sigmoid: Converts all input value into a range of 0 and 1\
`Formula`: $a^{input} = \frac{1}{1+e^{-z^{input}}}$

Graph:
![Sigmoid Graph](../NN_Image/Sigmoid.png)

c) Tanh: Converts all input value into a range of -1 and 1\
`Formula:` $a^{input} = tanh(z^{input})$

Graph:
![Tanh Graph](../NN_Image/Tanh.png)

**Tips:** You may choose to test with different activation functions and see the results, for simplicity and popular choice we'll be using ReLU for this entire documentation.

### Summary of Input Layer Forward Propagation:
1. Linear Function:\
    $z^{Input} = X\theta^{input} + b^{input}$
2. Pass Linear Function Results into Activation Function:\
    $a^{input} = ReLU(z^{input}), ReLU(z^{input}) = max(0, z^{input})$

Final Shapes:\
```math
\begin{aligned}
\text{Matrix Shape X: (60000, 784)}\\
\text{Matrix Shape $\theta^{input}$: (784, 128)}\\
\text{Matrix Shape $b^{input}$: (1, 128)}\\
\text{Matrix Shape $z^{input}$: (60000, 128)}\\
\text{Matrix Shape $a^{input}$: (60000, 128)}
\end{aligned}
```

Where:\
$z^{input}$: Linear Function results in input layer (Before activation)\
$\theta^{input}$: Weights of input layer\
$b^{input}$ : Bias of input layer (or known as intercept)\
$a^{input}$: Final Linear Function results in input layer (After activation)

## 2. Hidden Layer 1
In the 1st hidden layer, we will be introducing how the neurons in Neural Network act as the brain of the AI model.

**Analogy:** Think of each neuron in the hidden layers as an eye that helps to detect the patterns of the image. For example, in the 1st hidden layer, 1 neuron is assigned to analyze if there's a straight line in the image (i.e. indicate number 1, 2, 4, 5, 7, 9) while the other neuron is assigned to analyze if there's a loop in the image (i.e. indicate number 0 6 8, 9), and etc

**Additional Notes:** The number of neurons in both hidden layers are decided by ourselves as well, you can choose different number of neurons like 256, 512, etc but we tend to keep it as the power of 2 and less than initial 784 neurons.

**Trade-offs between number of neurons:** As the number of neurons in the hidden layer increases, it is more sensitive to the detail of the image pixels, but at a cost of higher computational power. 
Higher neurons also fall victim to overfitting problem, as the neural network will be too sensitive causing it to fit the noise in the dataset as well.

### Forward propagation in Hidden Layer 1
Similar to the input layer, we will be passing the linear function results from input layer into another linear function in hidden layer 1, and pass it through an activation function to capture non-linear relationships:

1. Linear Function:\
    $z^{L1} = a^{input}\theta^{L1} + b^{L1}$
2. Pass Linear Function Results into Activation Function:\
    $a^{L1} = ReLU(z^{L1}), ReLU(z^{L1}) = max(0, z^{L1})$

Final Shapes:
```math
\begin{aligned}
\text{Matrix Shape $a^{input}$: (60000, 128)}\\
\text{Matrix Shape $\theta^{L1}$: (128, 64)}\\
\text{Matrix Shape $b^{L1}$: (1, 64)}\\
\text{Matrix Shape $z^{L1}$: (60000, 64)}\\
\text{Matrix Shape $a^{L1}$: (60000, 64)}\\
\end{aligned}
```

Where:\
$a^{input}$: Final Linear Function results from input layer (After activation)\
$\theta^{L1}$: Weights of 1st hidden layer\
$b^{L1}$: Bias of 1st hidden layer\
$z^{L1}$: Linear Function results in 1st hidden layer (Before activation)\
$a^{L1}$: Final Linear Function results in 1st hidden layer (After activation)

## 3. Hidden Layer 2
Similar to the 1st hidden layer, it acts as the brain of the AI model, but it receives the knowledge from the 1st hidden layer and process the knowledge even further.

**Analogy:** After the neurons in the 1st hidden layer have analyzed the pattern of the input image, the neurons in the 2nd hidden layer will utilize the knowledge and further analyze the more detail pattern of the input image and pinpoint the most likely number.
For example, if the neurons in 1st hidden layer have analyzed that the input image has a closed circle, the numbers might be 0, 6, 9 or 8. The neurons in the 2nd hidden layer will then analyze the details of the pattern, i.e. if the image has 2 closed circle (number 8), only 1 closed circle (number 0) or if there's a curve line along with closed circle (6 or 9).

In this hidden layer 2, we will be introducing a new formula which is softmax function

### Formula of softmax:
```math
\begin{aligned}
a^{L2} = Softmax(z^{L2})\\
= \frac{e^{z^{L2}_i}}{\sum_{j=1}^{10}(e^{z^{L2}_j})}
\end{aligned}
```
Where:\
e = Exponent\
i = Class index from 0 to 9 (Total 10 classes represent 1 number)\
$z^{L2}$: Linear Function results in 2nd hidden layer (Before softmax)\
$a^{L2}$: Final Linear Function results in 2nd hidden layer (After softmax)

Do not let the complex formula scares you. Essentially what we're doing here is to convert each column (from column 1 to 10) values into probabilistic values between 0 and 1. This is because we will need to pass these probabilistic values into the final layer to predict the most likely number label based on the input image. Below is a visualization of softmax formula in action:

```math
\begin{aligned}
z^{L2} = 
\begin{bmatrix}
0.3 & 0.5 & 0.8 & 0.9 & 1.3 & 2.3 & 0.7 & 0.1 & 0 & 1.0\\
0.8 & 0.3 & 0.7 & 0.3 & 3.3 & 2.4 & 2.5 & 1.4 & 2 & 1.3\\
... & ... & ... & ... & ... & ... & ... & ... & ... & ...\\
1.2 & 0.3 & 0.2 & 0.1 & 0.9 & 1.7 & 2.1 & 1.1 & 2.3 & 0.9\\
\end{bmatrix},\\
a^{L2} = Softmax(z^{L2})\\
= \begin{bmatrix}
0.0479 & 0.0585 & 0.079 & 0.0873 & 0.1303 & 0.3541 & 0.0715 & 0.0392 & 0.0355 & 0.0965\\
0.0308 & 0.0187 & 0.0278 & 0.0187 & 0.3746 & 0.1523 & 0.1683 & 0.056 & 0.1021 & 0.0507\\
... & ... & ... & ... & ... & ... & ... & ... & ... & ...\\
0.0862 & 0.035 & 0.0317 & 0.0287 & 0.0638 & 0.1421 & 0.2119 & 0.078 & 0.2588 & 0.0638\\
\end{bmatrix}
\end{aligned}
```

For each row (each data sample of number digit image) at $z^{L2}$, it has 10 columns which represent the output of linear function in hidden layer 2. It is then passed into a softmax function to produce the final output in probabilistic values, $a^{L2}$. These values represent the probability of which number the input image might be

### Forward propagation in Hidden Layer 2
The process of forward propagation in hidden layer 2 is the similar as hidden layer 1 but with some twists.

We will still be passing a linear function in Hidden Layer 2 from the previous layer's output, however we will not be implementing ReLU activation function. Instead, we will be using softmax function.

This is because we need to convert the final output values into probability values across all 10 classes (Number 0 to 9), which will then be used for predicting the correct labels later.

1. Linear Function:\
    $z^{L2} = a^{L1}\theta^{L2} + b^{L2}$
2. Pass Linear Function Results into Activation Function:\
    $a^{L2} = Softmax(z^{L2})$

Final Shapes:
```math
\begin{aligned}
\text{Matrix Shape $a^{L1}$: (60000, 64)}\\
\text{Matrix Shape $\theta^{L2}$: (64, 10)}\\
\text{Matrix Shape $b^{L2}$: (1, 10)}\\
\text{Matrix Shape $z^{L2}$: (60000, 10)}\\
\text{Matrix Shape $a^{L2}$: (60000, 10)}\\
\end{aligned}
```

Where:\
$a^{L1}$: Final Linear Function results from input layer (After activation)\
$\theta^{L2}$: Weights of 2nd hidden layer\
$b^{L2}$: Bias of 2nd hidden layer\
$z^{L2}$: Linear Function results in 2nd hidden layer (Before softmax)\
$a^{L2}$: Final Linear Function results in 2nd hidden layer (After softmax)

## 4. Final Layer
Now that we've reached the final layer, all that's left is 2 steps: Make prediction and calculate the loss

### Make Prediction
In the final layer, the neural network will predict the input image is which number by taking the class with the highest probability values. For example, recall the above softmax result we got in hidden layer 2,

```math
a^{L2} = \begin{bmatrix}
0.0479 & 0.0585 & 0.079 & 0.0873 & 0.1303 & 0.3541 & 0.0715 & 0.0392 & 0.0355 & 0.0965\\
0.0308 & 0.0187 & 0.0278 & 0.0187 & 0.3746 & 0.1523 & 0.1683 & 0.056 & 0.1021 & 0.0507\\
... & ... & ... & ... & ... & ... & ... & ... & ... & ...\\
0.0862 & 0.035 & 0.0317 & 0.0287 & 0.0638 & 0.1421 & 0.2119 & 0.078 & 0.2588 & 0.0638\\
\end{bmatrix}
```

Based on the 1st row (1st data), class 5 has the highest probability (0.3541), thus the neural network will predict that the label for the first input image is 5. On the other hand, in the last data row (60000th data), class 8 has the highest probability, thus the label prediction will be number 8

### Calculate loss
Once the model has made the prediction for each data row, we need to compare the predicted labels and the actual labels to see how accurate our model is at recognizing handwritten digits. There are a lot of loss functions out there, but for multiclass classification we will be using `cross entropy loss function`.

Formula:
```math
L = -\sum_{i=1}^{k}y_i\cdot log(p_i)
```
Where:
$L$: Cross entropy loss function\
k: Total number of class (k = 10)
$y_i$: Probability of the actual label number (If the actual number is 2, $y_2$ will be 1 representing its true and others will be 0 representing its false)
log: Natural log
$p_i$: Predicted probability values (The result we got from softmax earlier)

To visualize how loss is calculated, we will be using the above demo values but only consider data row 1, 2 and 60000 (3 in total):
```math
\begin{aligned}
a^{L2} = \begin{bmatrix}
0.0479 & 0.0585 & 0.079 & 0.0873 & 0.1303 & 0.3541 & 0.0715 & 0.0392 & 0.0355 & 0.0965\\
0.0308 & 0.0187 & 0.0278 & 0.0187 & 0.3746 & 0.1523 & 0.1683 & 0.056 & 0.1021 & 0.0507\\
0.0862 & 0.035 & 0.0317 & 0.0287 & 0.0638 & 0.1421 & 0.2119 & 0.078 & 0.2588 & 0.0638\\
\end{bmatrix}\\
y = \begin{bmatrix}
0 & 0 & 0 & 0 & 0 & 1 & 0 & 0 & 0 & 0 & 0\\
0 & 0 & 0 & 0 & 0 & 0 & 1 & 0 & 0 & 0\\
0 & 0 & 0 & 0 & 0 & 0 & 1 & 0 & 0 & 0\\
\end{bmatrix}\\
L = -\sum_{i=1}^{10}y_i\cdot log(p_i)\\
= \begin{bmatrix}
0\cdot log(0.0479) + 0\cdot log(0.0585) + 0\cdot log(0.079) + 0\cdot log(0.0873) + 0\cdot log(0.1303) + 1\cdot log(0.3541) + 0\cdot log(0.0715) + 0\cdot log(0.0392) + 0\cdot log(0.0355) + 0\cdot log(0.0965)\\
0\cdot log(0.0308) + 0\cdot log(0.0187) + 0\cdot log(0.0278) + 0\cdot log(0.0187) + 0\cdot log(0.3746) + 0\cdot log(0.1523) + 1\cdot log(0.1683) + 0\cdot log(0.056) + 0\cdot log(0.1021) + 0\cdot log(0.0507)\\
0\cdot log(0.0862) + 0\cdot log(0.035) + 0\cdot log(0.0317) + 0\cdot log(0.0287) + 0\cdot log(0.0638) + 0\cdot log(0.1421) + 1\cdot log(0.2119) + 0\cdot log(0.078) + 0\cdot log(0.2588) + 0\cdot log(0.0638)\\
\end{bmatrix}
= \begin{bmatrix}
0\\
0\\
0
\end{bmatrix}
= , \text{average loss}
\end{aligned}
```

The main goal of neural network is to calculate the loss of the model (how wrong our model is from the correct result), tune the weights and biases until the loss is minimized. In the next part, we will be discussing on how the loss is minimized through weights and biases.

# Backpropagation
As discussed earlier, the goal of the neural network is to minimize the loss to maximize the accuracy of the AI model. However, the question arises on how do we know what values we need to adjust for each weight and bias to reach minimize loss?

Recall in linear regression when we're using Mean Square Error, we minimize the loss by calculating the gradient of the weights and bias, and update the weights and bias with the respective gradients shown below:
```math
\theta = \theta - \frac{\partial L}{\partial \theta}
b = b - \frac{\partial L}{\partial b}
```

In neural network, the logic is the same where we'll be finding the gradient of the weights and biases, but it'll be more complex.

This is because if you recall the forward propagation in neural network, we are doing chaining where we pass the linear function results of 1 layer to the linear function in the next layer. Thus, at the final layer, all weights and biases in each layer are involved in influencing the final probability output.
As a result, when we're deriving back, we need to perform chain rule to find the gradient of the weights and bias in each layer, and update each weight and bias in each layer as well. This is because all weights and biases contribute to the final layer as shown in forward propagation.

```math
\begin{aligned}
\theta^{L2} = \theta^{L2} - \frac{\partial L}{\partial \theta^{L2}}\\
b^{L2} = b^{L2} - \frac{\partial L}{\partial b^{L2}}\\
\theta^{L1} = \theta^{L1} - \frac{\partial L}{\partial \theta^{L1}}\\
b^{L1} = b^{L1} - \frac{\partial L}{\partial b^{L1}}\\
\theta^{input} = \theta^{input} - \frac{\partial L}{\partial \theta^{input}}\\
b^{input} = b^{input} - \frac{\partial L}{\partial b^{input}}
\end{aligned}
```

Below is the derivation of finding the gradient for each weight and bias at each layer:

## Final Layer to 2nd hidden Layer:
```math
\begin{flalign*}
&\frac{\partial L}{\partial \theta^{L2}}&\\
&= \frac{\partial L}{\partial z^{L2}}\cdot \frac{\partial z^{L2}}{\partial \theta^{L2}}\\
&= (a^{L2} - y)\cdot (a^{L1})\\
&= (a^{L1})^T\cdot (a^{L2} - y), \text{ Shape: (64, 10)} 
\end{flalign*}
```
\
```math
\begin{flalign*}
&\frac{\partial L}{\partial b^{L2}}&\\
&= \frac{\partial L}{\partial z^{L2}}\cdot \frac{\partial z^{L2}}{\partial b^{L2}}\\
&= \frac{1}{n}\sum_{i=1}^{n}(a^{L2} - y), \text{ Shape: (1, 10)}  
\end{flalign*}
```

### Additional Notes:
The derivative with respect to bias, $\frac{\partial z^{L2}}{\partial b^{L2}}$ is always 1 but we get the mean to average out the value and equally distribute it to all the matrix rows, hence $\frac{1}{n}\sum_{i=1}^{n}$

## 2nd Hidden Layer to 1st Hidden Layer
```math
\begin{flalign*}
&\frac{\partial L}{\partial \theta^{L1}}&\\
&= \frac{\partial L}{\partial z^{L2}}\cdot \frac{\partial z^{L2}}{\partial a^{L1}}\cdot \frac{\partial a^{L1}}{\partial z^{L1}}\cdot \frac{\partial z^{L1}}{\partial W^{L1}}\\
&= (a^{L2} - y) \cdot \theta^{L2} * ReLU'(z^{L1}) \cdot a^{input}\\
&= (a^{input})^T\cdot (a^{L2} - y) \cdot (\theta^{L2})^T * ReLU'(z^{L1})\\
&= (a^{input})^T\cdot \frac{\partial L}{\partial z^{L1}}, \text{ Shape: (128, 64)}
\end{flalign*}
```
\
```math
\begin{flalign*}
&\frac{\partial L}{\partial b^{L1}}&\\
&= \frac{\partial L}{\partial z^{L2}}\cdot \frac{\partial z^{L2}}{\partial a^{L1}}\cdot \frac{\partial a^{L1}}{\partial z^{L1}}\cdot \frac{\partial z^{L1}}{\partial b^{L1}}\\
&= (a^{L2} - y) \cdot (\theta^{L2})^T * ReLU'(z^{L1})\cdot \frac{1}{n}\sum_{i=1}^{n}\\
&= \frac{1}{n}\sum_{i=1}^{n}\frac{\partial L}{\partial z^{L1}}, \text{ Shape: (1, 64)}\\
\end{flalign*}
```

### Additional Notes:
`Derivative of ReLU:` ReLU'(x) = 0 if x <= 0 else 1

## 1st Hidden Layer to Input Layer
```math
\begin{flalign*}
&\frac{\partial L}{\partial \theta^{input}}&\\
&= \frac{\partial L}{\partial z^{L1}}\cdot \frac{\partial z^{L1}}{\partial a^{input}}\cdot \frac{\partial a^{input}}{\partial z^{input}}\cdot \frac{\partial z^{input}}{\partial \theta^{input}}\\
&= (a^{L2} - y) \cdot \theta^{L2} * ReLU'(z^{L1}) \cdot \theta^{L1} * ReLU'(z^{input}) \cdot X\\
&= X^T\cdot \frac{\partial L}{\partial z^{L1}}\cdot (\theta^{L1})^T*ReLU'(z^{input})\\
&= X^T\cdot \frac{\partial L}{\partial z^{input}}, \text{ Shape: (784, 128)}
\end{flalign*}
```
\
```math
\begin{flalign*}
&\frac{\partial L}{\partial b^{input}}&\\
&= \frac{\partial L}{\partial z^{L1}}\cdot \frac{\partial z^{L1}}{\partial a^{input}}\cdot \frac{\partial a^{input}}{\partial z^{input}}\cdot \frac{\partial z^{input}}{\partial b^{input}}\\
&= (a^{L2} - y) \cdot \theta^{L2} * ReLU'(z^{L1}) \cdot \theta^{L1} * ReLU'(z^{input}) \cdot \frac{1}{n}\sum_{i=1}^{n}\\
&= \frac{1}{n}\sum_{i=1}^{n}\frac{\partial L}{\partial z^{L1}}\cdot (\theta^{L1})^T*ReLU'(z^{input})\\
&= \frac{1}{n}\sum_{i=1}^{n}\frac{\partial L}{\partial z^{input}}, \text{ Shape: (1, 128)}
\end{flalign*}
```