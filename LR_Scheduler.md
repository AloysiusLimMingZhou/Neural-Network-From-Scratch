# Learning Rate Scheduler
## Why need LR Scheduler?
The reason we use LR Scheduler is to enable flexible loss drop movement for our model to learn during training. 

At the beginning of model training the loss is high and the curve is steep. Thus, we can tune the learning rate to be higher so that the model can learn faster and step into the minimum point faster.

On the other hand, when the model training reaches the tail end where the curve is more flat and the loss is more stable, we can tune the learning rate to be lower so that the model will not take too large step and oscilitate around the minimum point and couldn't reach it.

Thus, we introduce LR Scheduler, where this algorithm can help us to automatically tune our learning rate based on the number of epochs (higher lr at beginning of epochs, and lower at the end), and there's difference techniques for it as well.

# 1. Constant LR
Constant LR is used to reduce the value of lr by a factor for the first few epochs, then return to the normal lr value.

**Exp:** \
`Total Epochs`: 100\
`Epoch Breakpoint`: 50\
`Multiplication Factor`: 0.5\
`Initial LR`: 0.05

Epoch 1 - 50:\
lr = 0.05 * 0.5 = 0.025

Epoch 51-100:\
lr = 0.05

# 2. Linear LR
Linear LR multiplies the base learning rate by a multiplication factor per epoch until the epoch breakpoint is reached

## Formula:
$$F_i = S + (E-S)\cdot (\frac{i}{n})$$
$$\alpha_i = F_{i}\cdot \alpha_{base}$$

Where:\
$F_i$ = Factor for i-th iteration\
S = Minimum Multiplication Factor\
E = Maximum Multiplication Factor\
n = Total Epochs\
$\alpha_i$ = i-th learning rate\
$\alpha_{base}$ = Base learning rate

**Exp:**\
`Total Epochs`: 10\
`Epoch Breakpoint`: 5\
`Min Mult Factor`: 0.1\
`Max Mult Factor`: 1.0\
`Base LR`: 0.05

**Epoch 1:**\
$$F_1 = 0.1 + (1.0 - 0.1)\cdot \frac{1}{5} = 0.28$$
```math
\begin{aligned}
& \alpha_1 \\
& = F_1 \cdot \alpha_{base} \\
& = 0.28 \cdot 0.05\\
& = 0.014
\end{aligned}
```

**Epoch 2:**\
$$F_2 = 0.1 + (1.0 - 0.1)\cdot \frac{2}{5} = 0.46$$
```math
\begin{aligned}
& \alpha_2 \\
& = F_2 \cdot \alpha_{base} \\
& = 0.46 \cdot 0.05\\
& = 0.023
\end{aligned}
```

**Epoch 3:**\
$$F_3 = 0.1 + (1.0 - 0.1)\cdot \frac{3}{5} = 0.64$$
```math
\begin{aligned}
& \alpha_3 \\
& = F_3 \cdot \alpha_{base} \\
& = 0.64 \cdot 0.05\\
& = 0.032
\end{aligned}
```

**Epoch 4:**\
$$F_4 = 0.1 + (1.0 - 0.1)\cdot \frac{4}{5} = 0.82$$
```math
\begin{aligned}
& \alpha_4 \\
& = F_4 \cdot \alpha_{base} \\
& = 0.82 \cdot 0.05\\
& = 0.041
\end{aligned}
```

**Epoch 5 - 10:**\
$$F_4 = 0.1 + (1.0 - 0.1)\cdot \frac{5}{5} = 1.00$$
```math
\begin{aligned}
& \alpha_4 \\
& = F_5 \cdot \alpha_{base} \\
& = 1.00 \cdot 0.05\\
& = 0.05
\end{aligned}
```

# 3. Exponential LR
This is more simple, where the base learning rate is multiplied with a constant factor every epoch. Thus, the term lr decay exponentially.

## Formula
$$\alpha_i = F\cdot \alpha_{i-1}$$

Where:\
$\alpha$ = Learning Rate\
F = Multiplication Factor

**Exp:**
`Total Epochs`: 10\
`Mult Factor`: 0.95\
`Base LR`: 0.05

**Epoch 1:**\
```math
\begin{aligned}
&\alpha_1 \\
&= 0.95\cdot 0.05\\
&= 0.0475
\end{aligned}
```

**Epoch 2:**\
```math
\begin{aligned}
&\alpha_2 \\
&= 0.95\cdot 0.0475 \\
&= 0.04513
\end{aligned}
```

**Epoch 3:**\
```math
\begin{aligned}
&\alpha_3\\ 
&= 0.95\cdot 0.0451 \\
&= 0.0429
\end{aligned}
```
...

**Epoch 10:**\
```math
\begin{aligned}
&\alpha_{10} \\
&= 0.95\cdot 0.0315 \\
&= 0.0299
\end{aligned}
```

# 4. Cosine Annealing LR
Adjust the learning rate value that resembles a cosine curve shape

## Formula:
$$\alpha_{i+1} = \alpha_{min} + (\alpha_{i} - \alpha_{min})\cdot \frac{1+cos(\frac{n_{cur}+1}{n_{max}}\pi)}{1+cos(\frac{n_{cur}}{n_{max}}\pi)}$$

Where:\
$\alpha_{i}$: LR at the i-th epoch\
$\alpha_{min}$: LR at minimum\
$n_{cur}$: Number of epochs since last restart\
$n_{max}$: Number of total epochs

**Exp:**
`Total Epochs`: 100\
`Base LR`: 0.05\
`Min LR`: 0

**Epoch 1:**
```math
\begin{aligned}
&\alpha_{1} \\
&=\alpha_{min} + (\alpha_{0} - \alpha_{min})\cdot \frac{1+cos(\frac{n_{cur}+1}{n_{max}}\pi)}{1+cos(\frac{n_{cur}}{n_{max}}\pi)}\\
&= 0 + (0.05 - 0)\cdot \frac{1+cos(\frac{1+1}{100}\pi)}{1+cos(\frac{1}{100}\pi)}\\
&= 0.04996
\end{aligned}
```

**Epoch 2:**
```math
\begin{aligned}
&\alpha_{2} \\
&=\alpha_{min} + (\alpha_{1} - \alpha_{min})\cdot \frac{1+cos(\frac{n_{cur}+1}{n_{max}}\pi)}{1+cos(\frac{n_{cur}}{n_{max}}\pi)}\\
&= 0 + (0.04996 - 0)\cdot \frac{1+cos(\frac{2+1}{100}\pi)}{1+cos(\frac{2}{100}\pi)}\\
&= 0.04989
\end{aligned}
```

**Epoch 3:**
```math
\begin{aligned}
&\alpha_{3} \\
&=\alpha_{min} + (\alpha_{2} - \alpha_{min})\cdot \frac{1+cos(\frac{n_{cur}+1}{n_{max}}\pi)}{1+cos(\frac{n_{cur}}{n_{max}}\pi)}\\
&= 0 + (0.04989 - 0)\cdot \frac{1+cos(\frac{3+1}{100}\pi)}{1+cos(\frac{3}{100}\pi)}\\
&= 0.04980
\end{aligned}
```

...

**Epoch 100:**
```math
\begin{aligned}
&\alpha_{100} \\
&=\alpha_{min} + (\alpha_{99} - \alpha_{min})\cdot \frac{1+cos(\frac{100+1}{100}\pi)}{1+cos(\frac{100}{100}\pi)}\\
&\approx 0
\end{aligned}
```

# 4. Cosine Annealing Warm Restart LR
Similar to #3, but instead of just 1 cosine cycle, it repeats multiple cosine cycle by "restarting" it multiple times. For example, instead of annealing from 0 - 100 in 1 go, it restarts every 20 epochs causing the annealing to start all over.

This allows the model to escape local minima easier by restarting to its original higher learning rate to move faster and get out from local minima.

## Formula:
$$\alpha_{i} = \alpha_{min} + \frac{1}{2}(\alpha_{max} - \alpha_{min})\cdot (1+cos(\frac{n_{cur}}{n_{max}}\pi))$$

Where:\
$\alpha_{i}$: LR at the i-th epoch\
$\alpha_{min}$: Minimum LR\
$\alpha_{max}$: Maximum LR (Base LR)\
$n_{cur}$: Number of epochs since last restart\
$n_{max}$: Number of total epochs per restart

When $n_{cur} = n_{max}$, this means the cycle has reached the final epoch and everything will be restarted starting the next epoch, then starting the next restart the final learning rate from previous restart will be the minimum learning rate, $\alpha_{i} = \alpha_{min}$. 

At the beginning of each restart, the first learning rate will return to the maximum learning rate, which is the base learning rate $\alpha_{i} = \alpha_{max}$

For example, $n_{20} = n_{20}$, $\alpha_{20} = \alpha_{min}$ in 21st epoch while $\alpha_{21} = \alpha_{max}$ which is the base learning rate

# 5. ReduceLROnPlateau
In short, this learning rate scheduler starts to decrease the learning rate if the loss starts to not decreasing

## Formula:
If loss not decreasing after n patience (number of epochs not improving):
$$\alpha = \alpha * \text{factor}$$

Where:\
$\alpha$: Learning rate

