# Extra improvements optimizations for deep learning

# 1. Random Dropout
- Random Dropout was first released in 2014 by Srivastava et al. to reduce overfitting problems in deep learning, which includes neural network.
- It works by randomly removing a percentage of neurons during training. This is able to prevent the model from memorizing the patterns during training and causes it to generalize badly in testing.
- Furthermore, when the number of neurons is reduced in a model, it enables the model to be less complex with fewer neurons, which reduce the chance for model to overfit when adjusting the large amounts of parameters.
- **Note:** If the dropout rate is too high (i.e. too many neurons are dropped), the model will be too simple to learn the underlying patterns, which results in underfitting. 
- Thus, it is important to find the balance between high and low dropout rate to ensure the model is best fitted.

![Dropout Image Comparison from original paper](../NN_Image/Dropout_Image.png)
<p style="text-align: center;">Image of dropout mechanism in a neural network shown in original paper by Srivastava et al.</p>

# 2. Full Batch vs Stochastic vs Mini Batch Gradient Descent
| Features             | Full Batch Gradient Descent                                                                                                                            | Stochastic Gradient Descent                                                                                                                                                                           | Mini Batch Gradient Descent                                                                              |
|:---------------------|:-------------------------------------------------------------------------------------------------------------------------------------------------------|:------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:---------------------------------------------------------------------------------------------------------|
| Parameters Update    | text{Updated only once after going through entire dataset (1 full epoch)                                                                               | Updated every single data sample per epoch                                                                                                                                                            | Updated every small batch of dataset per epoch (i.e. every 8, 16, 32, 64, 256 data samples in a dataset) |
| Speed/Iterations     | text{Slow updating speed per epoch but takes fewer iterations in an epoch (Since going through an entire dataset at once is computationally expensive) | Fast updating speed but takes more iterations in an epoch (Since updating every single data sample is cheap but takes a lot of iterations, i.e. 60000 iterations per epoch if dataset has 60000 rows) | Moderate updating speed, moderate iteration per epoch                                                    |
| Memory Usage         | High Memory Usage (Need to fit entire dataset per epoch for computational update)                                                                      | Low Memory Usage (Need to fit only 1 data sample for computational update)                                                                                                                            | Moderate Memory Usage (Need to fit a small batch of data samples for computational update)               |
| Convergence Graph    | Smooth Convergence Graph since updating the least times per epoch than others                                                                          | Noisy Convergence with alot fluctuations since updating the most times per epoch                                                                                                                      | Moderate Convergence Noise (Since more updates per epoch than Full Batch but less than Stochastic)       |
| Local Minima Problem | Might fall into local minima since the update is bulky                                                                                                 | Easily escape into local minima since the update done very frequently causing it to be very light, but it might be too unstable as it might even escape global minima                                 | Easier to escape local minima than Full Batch GD, and more stable than SGD                               |

General Rule of thumb, choose mini batch gradient descent as it is takes the best from both sides. It is more stable than Stochastic Gradient Descent during training, but requires less computational power and memory usage than Full Batch Gradient Descent.

# 3. Xavier vs He Initialization
- These 2 initialization is used at the beginning of initializing untrained weights for the model before forward and backpropagation to ensure numerical stability.
- This is to ensure the variance of the weights matrices is stable and prevent the values from exploding or vanishing. Think of it as ensuring the values of weights is kept controlled within a certain range and not increasing/decreasing exponentially/linearly.
- Through rigorous initialization variance derive, Xavier is more suitable for sigmoid/tanh activation function, while He is more suitable for ReLU/Leaky ReLU activation function.

## Xavier Formula:
$$\theta = \theta \cdot \sqrt{\frac{1}{n_{input}}}$$

## He Formula:
$$\theta = \theta \cdot \sqrt{\frac{2}{n_{input}}}$$

Where:\
$\theta$: Initialized untrained weights\
$n_{input}$: Dimension of weight input
