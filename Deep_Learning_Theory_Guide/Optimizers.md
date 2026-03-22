# Optimizers
As we now know, in a neural network, we use backpropagation to calculate the gradient of our weights and biases. However, to update the new weights and biases we need optimizers to increase/decrease them until the minimum point(global minimum) is found. 

In this tutorial, we'll be covering the 7 main optimizers, and the meta ones will be put more emphasize:
1. Stochastic Gradient Descent (SGD)
2. SGD with Momentum (SGDM)
3. Adaptive Gradient (AdaGrad)
4. Root mean squared propagation (RMSProp)
5. Adaptive Delta (AdaDelta)
6. Adaptive Momentum Estimation (Adam)
7. Adaptive Momentum Estimation with Weight Decay (AdamW)

# 1. Stochastic Gradient Descent (SGD)
This is the most common optimizers that you'll come by across all deep learning algorithms and even machine learning algorithms, as it is the simplest optimizers to implement.

Essentially, what SGD does is just updating the weights and biases by minus the weights and biases with their respective gradients.

## Formula:
$$\theta_t = \theta_{t-1} - \alpha\frac{\partial}{\partial\theta_{t-1}}$$
$$b_t = b_{t-1} - \alpha\frac{\partial}{\partial b_{t-1}}$$

Where:\
t = index of previous iterations (epochs)\
$\theta$ = Weights\
b = Bias\
$alpha$ = Learning Rate

That's all, and what it does is to update the weights and biases using this formula until it reaches the global minimum (when derivative = 0) of the curve.

However, there are 2 main problems faced by SGD:
1. Takes too long iterations to converge
2. Stuck in local minima and couldn't reach local minimum

For `problem #1`, the reason is that as the Neural Network's weights are reaching the minimum point of the loss, the loss curve will become flatter, which results in the gradient becoming smaller. 
As a result, the NN is unable to learn effectively due to the small gradient changes through SGD. This also causes the NN to take more iterations to reach the minimum point as the gradient update becomes smaller near the end of the loss curve.

For `problem #2`, since we're using Cross Entropy Loss for our NN, and there's hundreds of parameters in our NN, the loss function will become very complex, where there'll be multiple local minimum points and a global minimum point. Local minimum points refers to a small "pit hole" that is not yet the lowest point in the curve, while global minimum refers to the lowest point in the curve.
Since our NN weights and bias updates starts randomly, it'll be placed at any point of the loss curve. As a result, during SGD, it might fall to one of the local minima and assume it is the lowest point in the curve (since the gradient at a local minimum is very small causing very little update made to the weights and biases in the NN). As a result, SGD might've missed the lowest point in the curve, which is the most optimum solution.

Thus, to solve these problems we introduce SGD with Momentum, SGDM.

# 2. Stochastic Gradient Descent with Momentum (SGDM)
In SGDM, it uses a mathematical technique called Exponential Movement Average (EMA) to calculate the past n gradient of the Neural Networks.

This technique solves problem 1 of SGD as vanilla SGD couldn't "see" the past gradients of the weights and biases in the NN. This issue causes it to converge slowly at the end due to smaller gradient (flatter surface).

However, with the addition of "seeing" past gradients, SGDM is able to get the average of past gradients, making it smarter in making optimization decisions. For example, at the end of convergence where the loss surface is becoming flatter, SGDM will take in the previous 9 gradient values and averaged them with the latest gradient value to get the overall newest gradient value. Since the previous gradients are more steeper (going down to the flat surface), the value of the previous gradients give a "bump" like a momentum to move faster at a flatter surface. This helps SGDM to take less iterations on flatter surface than SGD due to the extra value boost from the previous steeper gradient.

Moreover, SGDM is also able to solve problem 2 of SGD by breaking free from the local minimum and has a higher tendency to reach the global minimum. This is because if the local minimum is shallow (the point is not too low compared to the lowest point), the previous steep gradient values will increase the overall value of the latest gradient value, causing it to be more voilatile and jump off from the local minimum. Thus, only the global minimum (the lowest point) will be able to slow down the momentum(gradient values) in SGDM

## Formula:
$$v_t = \beta v_{t-1} + (1-\beta)d\theta_t$$
$$w_t = w_{t-1} - \alpha v_t$$

Where:\
$\beta$ = Hyperparameter in SGDM (Recommended: 0.9)\
$\theta$ = Weights\
$v_t$ = 1st Moment (Sum of past gradients)

## Additional Notes:
1. The only downside of SGDM is that sometimes it might overshoot, meaning it might jump over the global minimum if the "pit hole" is too shallow, causing it to not able to converge well
2. The reason we use 0.9 for hyperparameter $\beta$ in SGDM is due to it able to see the past 10 gradient average of our NN well, which is generally a good estimation.
3. For $v_0$, we will set its initial value as 0 since gradient is taken starting from the 1st iteration.

## Explanation on EMA
Let's slow down and focus on the first formula, $v_t$ in our SGDM:

$$v_t = \beta v_{t-1} + (1-\beta)d\theta_t$$

Essentially, this is a recursive functions of taking in the past t gradient values in our SGDM, if we expand the recursive function it'll be like this:

$$
\begin{aligned}
v_0 = 0\\
\\
v_1 = \beta v_0 + (1-\beta)\partial\theta_1\\ = (1-\beta)\partial\theta_1\\
\\
v_2 = \beta v_1 + (1-\beta)\partial\theta_2 \\= \beta(1-\beta)\partial\theta_1 + (1-\beta)\partial\theta_2 \\= (1-\beta)(\beta \partial\theta_1 + \partial\theta_2)\\
\\
v_3 = \beta v_2 + (1-\beta)\partial\theta_3 \\= \beta((1-\beta)(\beta \partial\theta_1 + \partial\theta_2)) + (1-\beta)\partial\theta_3 \\= (1-\beta)(\beta^2\partial\theta_1 + \beta \partial\theta_2 + \partial\theta_3)\\
\\...\\
\\
v_t = \beta v_t + (1-\beta)\partial\theta_t \\= \beta((1-\beta)(\beta^{t-2}\partial\theta_1 + \beta^{t-3}\partial\theta_2 + \beta^{t-4}\partial\theta_3 + ... + \beta \partial\theta_{t-2} + \partial\theta_{t-1})) + (1-\beta)\partial\theta_t \\= (1-\beta)(\beta^{t-1}\partial\theta_1 + \beta^{t-2}\partial\theta_2 + \beta^{t-3}\partial\theta_3 + ... + \beta^2\partial\theta_{t-2} + \beta \partial\theta_{t-1} + \partial\theta_t)
\end{aligned}
$$

As you can see, the latest gradient, $\partial \theta_t$ is given the highest ratio of 1, while the older gradients are scaled by multiplying with $\beta$. This aligns with the assumption of EMA, where the older time series value are given less emphasis, in this case the older gradient values are given less emphasis. This is visualized as below:

Given $\beta$ = 0.9,\
$\partial\theta_t$: Ratio 1 \
$\partial\theta_{t-1}$: Ratio 0.9 ($\beta\partial\theta_{t-1} = 0.9\partial\theta_{t-1}$) \
$\partial\theta_{t-2}$: Ratio 0.81 ($\beta^2$)  
$\partial\theta_{t-3}$: Ratio 0.729 ($\beta^3$)  
...\
$\partial\theta_{1}$: Ratio $\beta^{t-1}$

As the gradient values is older (towards initial), the ratio decreases. This key technique allows the optimizer to "forgot" or technically ignores older gradient values

## Choosing Hyperparameter Value in Momentum (Optional Reading)
Another secret behind choosing the hyperparameters value $\beta$ in SGDM is based on the `limit definition of euler's number`:

$$\lim_{x \to 0}(1-x)^{\frac{1}{x}} = \frac{1}{e} \approx 0.368$$

Based on this definition, we can sub x with our weights by doing $\beta = 1 -x$:

$$\lim_{\beta \to 1}{\beta}^{\frac{1}{1-\beta}} = \frac{1}{e}$$

The assumption that we're doing here is that we'll be assuming when the ratio of the gradient value is smaller than $\frac{1}{e}$ which is approximately 0.368, the gradient will be too old and not contributing much to the average gradient of SGDM.

Thus, by using this logic, we can do some comparison to see how much past gradients can our SGDM see when we tune the hyperparameter's value.

$$\beta^t = \beta^{\frac{1}{1-\beta}}$$
$$t = \frac{1}{1-\beta}$$

| $\beta$ Value | Time Window ($t = \frac{1}{1 - \beta}$) |
|:--------------|:----------------------------------------|
| 0.5           | 2                                       |
| 0.6           | 2.5                                     |
| 0.7           | 3.3                                     |
| 0.8           | 5                                       |
| 0.85          | 6.7                                     |
| 0.9           | 10                                      |
| 0.95          | 20                                      |
| 0.96          | 25                                      |
| 0.97          | 33.3                                    |
| 0.98          | 50                                      |
| 0.99          | 100                                     |

As shown on table above, when our $\beta$ = 0.9, it will average the past 10 gradient effectively, while $\beta$ = 0.99 will average past 100 gradient values. Thus, the default recommended values for $\beta$ is 0.9 or 0.99


# 3. Adaptive Gradient (AdaGrad)
While SGDM is great, one problem faced by it is lack of focus towards parameters with smaller total gradients. This is because for parameters (weights) that are rarer in the dataset, it will have a smaller gradient since it is updated less frequently. 
Since SGD and SGDM reduces the parameter values based on their gradient magnitude, rarer parameters with smaller total gradients often take longer time to converge since their gradient update will be smaller (Small gradient = more learning iterations, as update is slow)

Thus, AdaGrad strategy is to update the learning rate of the gradient for each parameter separately. This is done possible by scaling the gradient of each parameter to the square root of the sum of squares of past gradients. This way, rarer parameters with smaller accumulated gradient will be given a higher learning rate, while common parameters with larger accumulated gradient will be given a lower learning rate.

## Formula
$$v_t = v_{t-1} + \partial\theta_t^2$$
$$w_t = w_{t-1} - \alpha\frac{1}{\sqrt{v_t}+\epsilon}$$

Where:\
$v_t$ = 2nd Moment (Calculate the sum of squares of past gradients)\
$\partial\theta_t^2$ = Sum of past gradients square (Also known as $g^2$) \
$\alpha$ = Learning Rate\
$\epsilon$ = Small constant to prevent division by 0 (i.e. 1e-8)\

However, the problem faced by AdaGrad is that it assumes the same focus for all previous gradients as shown in $\partial\theta^2$. This causes the sum of squares of gradients to accumulate up very quickly. Thus, the learning rate will decay extremely fast in the first few iterations, causing the NN model to not able to learn completely after just a few iterations. 
To solve this, RMSProp is implemented where it adds the scale from EMA $(1-\beta)$ to give less emphasise to older gradients. This allows the model to forget older gradients as their ratio is very small

# 4. Root Mean Squared Propagation (RMSProp)
As mentioned above, the increasing sum of square of past gradients, $\partial\theta_t^2$ causes the denominator to be very large, which in turn causes the learning rate to decay quickly, results in the NN model unable to learn things effectively due to the extremely small learning rate.

To counter this, RMSProp improve its predecessor by multiplying sum of squares with the scale from EMA, $(1-\beta)$. This reduces the growth of the sum of square gradients by giving higher ratio towards more current gradients and reduce the ratio towards older gradients

## Formula
$$v_t = \beta v_{t-1} + (1-\beta)\cdot \partial\theta_t^2$$
$$\theta_t = \theta_{t-1} - \alpha\frac{1}{\sqrt{v_t}+\epsilon}$$

Where:\
$v_t$ = 2nd Moment (Calculate the sum of squares of past gradients)\
$\beta$ = Hyperparameter of RMSProp (Also the hyperparameter for EMA mentioned earlier)\
$\partial\theta_t^2$ = Sum of past gradients square (Also known as $g^2$) \
$\alpha$ = Learning Rate\
$\epsilon$ = Small constant to prevent division by 0 (i.e. 1e-8)

# Adaptive Delta (AdaDelta)
AdaDelta is a similar approach as RMSProp to solve the issue of fast learning rate decay in its predecessor, AdaGrad.

Similar as RMSProp, AdaDelta focus on updating the individual parameter's gradient separately with an average sum of square gradients that gives higher ratio for more recent gradient and lower ratio for older gradient values.

# Formula:
$$v_t = \beta v_{t-1} + (1-\beta)\partial\theta_{t-1}^2$$
$$x_t = -\frac{\sqrt{v_{t-1}} + \epsilon}{\sqrt{v_t} + \epsilon}\cdot \partial\theta_{t-1}$$
$$\theta_t = \theta_{t-1} - \alpha x_t$$

Where:\
$v_t$ = 2nd Moment (Calculate the sum of squares of past gradients)\
$x_t$ = Variable for 2nd Moment\
$\beta$ = Hyperparameter of RMSProp (Also the hyperparameter for EMA mentioned earlier)\
$\partial\theta_t^2$ = Sum of past gradients square (Also known as $g^2$) \
$\alpha$ = Learning Rate\
$\epsilon$ = Small constant to prevent division by 0 (i.e. 1e-8)

# 6. Adaptive Moment Estimation (Adam)
Adam is the current State-of The Art (SOTA) optimizers along with its successor, AdamW where it combines both EMA momentum in SGDM and RMSProp.

Essentially Adam consists of 2 momentum, or we called it as "moments", where the 1st moment refers to the EMA momentum, while the 2nd moment refers to RMSProp formula

## Formula
$$v_t = \beta_1 v_{t-1} + (1-\beta_1)\partial\theta_t, \text{First moment (EMA)}$$
$$m_t = \beta_2 m_{t-1} + (1-\beta_2)\partial\theta_t^2, \text{Second moment (RMSProp)}$$

$$w_t = w_{t-1} - \alpha\frac{v_t}{\sqrt{m_t} + \epsilon}$$

Where:\
$v_t$ = 1st Moment EMA (Calculate the sum of past gradients)\
$m_t$ = 2nd Moment RMSProp (Calculate the sum of squares of past gradients)\
$\alpha$ = Learning Rate\
$\epsilon$ = Small constant to prevent division by 0 (i.e. 1e-8)\

In many theoretical papers or notes, you'll see that many author will call the 1st Moment (EMA) as `mean/Expected Value`, while the 2nd Moment (RMSProp) as `uncentered variance`.

This is because for the 1st Moment (EMA), it takes the average values of past n gradients, thus the reason `mean/Expected Value`.\
On the other hand, in the 2nd Moment (RMSProp), it takes the sum of squares of past n gradients and divide the current gradient with it. 
Recall the variance formula is $\sigma^2 = \frac{(X-\mu)^2}{n}$, where n refers to total dataset rows, since we only considered the sum of squares of gradients but do not minus the mean, that's why it is called uncentered as if we minus the gradient with mean it'll be centered.

Thus, by combining both EMA and RMSProp, Adam is able to get the advantage of both worlds:
1. EMA: The values of past gradient will boost the overall average values, allowing the model to not stop on the saddle point (flat surface but not minimum point) and continue to find the global minimum point
2. RMSProp: Helps to guide the model to go smoothly into the global minimum. If the uncentered variance is high, it means that the model is moving through a "noisy" loss area with many saddle points, and Adam will force the model to go slower by lowering the learning rate with higher uncentered variance as denominator.

## Analogy of Adam
Imagine if EMA is the paddle that helps give extra acceleration to the car(model) to go past saddle points (flat loss area) due to the previous high acceleration when going down, then
RMSProp is the smart brake assistance. If the path in front is bumpy, the smart brake assistance will slow down the car preventing it from drifting to other path, and focus to reach the destination smoothly which is the global minimum

## Additional Notes
Though Adam is amazing as shown above with numerous advantage, its not saying that it doesn't have any weakness.

The problem with Adam is that the RMSProp in Adam gives more focus towards weights with smaller total gradient. While those might be rare parameters that doesn't show up often in the dataset, it also might be noises. 
As a result, Adam might put too much focus on noises in the dataset, causing the NN model to not generalize well and even possibly overfit, as Adam might have a chance on guiding the model directly into the noise loss, which is the local minimum

So the recommended approach is to test between different optimizers (Adam vs AdamW vs SGDM) and choose which optimizers that gives the best performances and generalization. Adam is not all you need.

## Bias Correction in Adam
One problem faced in EMA is that since we set $v_0 = 0$, the EMA in SGDM will think that our first gradient has a value of 0. This causes an outlier which skewed the average of the gradient values for the first few iterations. 

For example, consider the following example:\
$\partial \theta_1 = 20$\
$\partial \theta_2 = 24$\
$\partial \theta_3 = 19$

In SGDM, the 3rd iteration gradient values (1, 2, 3) using the $v_t$ formula should be 20.26. However, since we started with $v_0$ with values of 0, if we average across the past 3 gradients, it will be ($v_0, v_1, v_2$), causing the average to drop down to 5.68.

As a result, one way to solve this problem is via bias correction, which is shown as below:
$$\hat{v_t} = \frac{\beta v_{t-1} + (1-\beta)\partial\theta_t}{1-\beta^t}$$

So, instead of using original $v_t$, we scaled it by $(1-\beta^t)$ so that the first few iterations will boost to the average data values. To further visualize, below is a comparison between EMA and bias corrected EMA:

| Gradients                  | EMA                                                 | Bias Corrected EMA                     |
|:---------------------------|:----------------------------------------------------|:---------------------------------------|
|                            | $v_0 = 0$                                           |                                        |
| $\partial\theta_1 = 20$    | $v_1 = 0.9\cdot 0 + (1-0.9)\cdot 20 = 2$            | $v_1=\frac{2}{1-0.9^1} = 20$           |
| $\partial\theta_2 = 24$    | $v_2 = 0.9\cdot 2 + (1-0.9)\cdot 24 = 4.2$          | $v_2=\frac{4.2}{1-0.9^2} = 22.11$      |
| $\partial\theta_3 = 19$    | $v_3 = 0.9\cdot 4.2 + (1-0.9)\cdot 19 = 5.68$       | $v_3=\frac{5.68}{1-0.9^3} = 20.96$     |
| ...                        | ...                                                 | ...                                    |
| $\partial\theta_{10} = 25$ | $v_{10} = 0.9\cdot 13.23 + (1-0.9)\cdot 25 = 14.41$ | $v_1=\frac{14.41}{1-0.9^{10}} = 22.12$ |

Thus, instead of starting slowly at single digits due to $v_0$ outlier, Bias Corrected EMA is able to scale the average gradients to start from 20 directly.

**Additional Notes:** The above concept applies for both Moment in Adam, namely $v_t$ (EMA) and $m_t$ (RMSProp). Thus we will have 2 separate bias correction in Adam, and the final formula for Adam is as below:

## Finalized Formula:
$$v_t = \beta_1 v_{t-1} + (1-\beta_1)\partial\theta_t, \text{First moment (EMA)}$$
$$m_t = \beta_2 m_{t-1} + (1-\beta_2)\partial\theta_t^2, \text{Second moment (RMSProp)}$$
$$\hat{v_t} = \frac{v_t}{1-\beta_1^t}, \text{Bias Correction of 1st Moment}$$
$$\hat{m_t} = \frac{m_t}{1-\beta_2^t}, \text{Bias Correction of 2nd Moment}$$

$$w_t = w_{t-1} - \alpha\frac{\hat{v_t}}{\sqrt{\hat{m_t}} + \epsilon}$$

Where:\
$v_t$ = 1st Moment EMA (Calculate the sum of past gradients)\
$m_t$ = 2nd Moment RMSProp (Calculate the sum of squares of past gradients)\
$\hat{v_t}$ = Bias Correction of 1st Moment (EMA)\
$\hat{m_t}$ = Bias Correction of 2nd Moment (RMSProp)\
$\beta_1$ = Hyperparameter for 1st Moment (EMA) (Recommended Value: 0.9)\
$\beta_2$ = Hyperparameter for 2nd Moment (RMSProp) (Recommended Value: 0.99)\
$\alpha$ = Learning Rate\
$\epsilon$ = Small constant to prevent division by 0 (i.e. 1e-8)\

# 7. Adaptive Momentum Estimation with Decoupled Weight Decay (AdamW)
While Adam is arguably the most powerful optimizers in modern deep learning history, there's an inaccuracy hidden within its mechanics, which is L2 Regularization.

The problem is that in L2 Ridge Regularization, the penalty $\lambda\theta^2$ is added into the loss of the NN model, in this case Cross Entropy Loss, and the formula is as below:

$$Loss = \underbrace{-\sum_{i=1}^{n}y_i\cdot log(p_i)}_\text{Cross Entropy Loss} + \underbrace{\frac{lambda}{2}\sum_{i=1}^{n}\theta_i^2}_\text{L2 Ridge Regularization}$$

Where:\
$\lambda$ = L2 Ridge Hyperparameter

Since L2 is added into the loss in Adam, during backpropagation when finding the gradient of weights (derivative of loss wrt weights), the gradient of the weights with L2 regularization in the end will be divided with the square root of the 2nd moment (RMSProp).
As the value of L2 in the weight gradient is scaled, the magnitude of the L2 Ridge regularization is dampened making it less powerful in penalize the model from overfitting.

Thus, AdamW introduces `weight decay`, which is almost an equivalent form as L2 Ridge Regularization but with some changes. Instead of adding L2 regularization directly into the loss function and then update the weights using the regularized loss, 
weight decay uses the pure cross entropy loss without adding L2 into it, but in the end derivative of the L2 Ridge, $\lambda\theta$, is added during the weights update in the end
This allows the L2 regularization to be in its pure form during weights update in AdamW. Below is the table comparison of L2 Ridge in Adam and Weight decay in AdamW

| Feature                       | L2 Regularization                                                             | Weight Decay                                                                                                                         |
|:------------------------------|:------------------------------------------------------------------------------|:-------------------------------------------------------------------------------------------------------------------------------------|
| Optimizers                    | Adam                                                                          | AdamW                                                                                                                                |
| Where Regularization is Added | In Loss Function                                                              | During Weight Update                                                                                                                 |
| Loss Formula                  | -\sum_{i=1}^{n}y_i\cdot log(p_i) + \frac{\lambda}{2}\sum_{i=1}^{n}\theta_i^2  | -\sum_{i=1}^{n}y_i\cdot log(p_i)                                                                                                     |
| Weights Update                | \theta_t = \theta_{t-1} - \alpha\frac{\hat{v_t}}{\sqrt{\hat{s_t} + \epsilon}} | \theta_t = \theta_{t-1} - \alpha(\frac{\hat{v_t}}{\sqrt{\hat{s_t} + \epsilon}} + \lambda\theta_{t-1})                                |
| Regularization                | Is weakened due to square root division of gradient weights                   | Regularization Strength is preserved as it doesn't go through 2nd moment update and is added separately at the end of weights update |

## Formula:
$$v_t = \beta_1 v_{t-1} + (1-\beta_1)\partial\theta_t, \text{First moment (EMA)}$$
$$m_t = \beta_2 m_{t-1} + (1-\beta_2)\partial\theta_t^2, \text{Second moment (RMSProp)}$$
$$\hat{v_t} = \frac{v_t}{1-\beta_1^t}, \text{Bias Correction of 1st Moment}$$
$$\hat{m_t} = \frac{m_t}{1-\beta_2^t}, \text{Bias Correction of 2nd Moment}$$

$$w_t = w_{t-1} - \alpha(\frac{\hat{v_t}}{\sqrt{\hat{m_t}} + \epsilon} + \lambda\theta_{t-1})$$

Where:\
$v_t$ = 1st Moment EMA (Calculate the sum of past gradients)\
$m_t$ = 2nd Moment RMSProp (Calculate the sum of squares of past gradients)\
$\hat{v_t}$ = Bias Correction of 1st Moment (EMA)\
$\hat{m_t}$ = Bias Correction of 2nd Moment (RMSProp)\
$\beta_1$ = Hyperparameter for 1st Moment (EMA) (Recommended Value: 0.9)\
$\beta_2$ = Hyperparameter for 2nd Moment (RMSProp) (Recommended Value: 0.99)\
$\alpha$ = Learning Rate\
$\lambda\theta_{t-1}$ = Weight Decay (L2 Regularization Derivative)
$\epsilon$ = Small constant to prevent division by 0 (i.e. 1e-8)\