# Logistic regression

## Base definition of logistic regression
The hypothesis of logistic regression is:

$$
f(x) = \sigma(z)
$$

where

$$
\sigma(z) = \frac{1}{1 + e^{-z}}
$$

and

$$
z = w^{T}x + b
$$
## Loss for logistic regression
Let us first set $\hat{y} = f(x)$ for clearer notation
The loss for logistic regression is:
$$
L = -y \cdot ln(\hat{y}) - (1 - y)(ln(1-\hat{y}))
$$

## Sigmoid derivative
Before deriving gradient descent, let's firs introduce the digmoid derivative:
$$
\begin{align}
\sigma'(z) &= \frac{\partial}{\partial z}\left[\frac{1}{1+e^{-z}}\right] \\
&= \frac{\partial}{\partial z}\left(1+e^{-z}\right)^{-1} \\
&= -1 \cdot \left(1+ e^{-z} \right)^{-2} \cdot \frac{\partial}{\partial z} \left(1 + e^{-z} \right) \\
&= -\left(1+ e^{-z}\right)^{-2} \cdot e^{-z} \cdot (-1)
\end{align}
$$
## Gradient descent
We may use gradient descent to find the best parameters $w$ and $b$ as follows:
$$
w_j := w_j - \alpha \frac{dL}{dw_j} \\
b := b - \alpha \frac{dL}{db}
$$


Let us derive these gradients as follows, lets start with $\frac{dL}{db}$:
$$
\begin{align}
\frac{dL}{db}
&= \frac{\partial L}{\partial \hat{y}} \cdot \frac{\partial \hat{y}}{\partial z} \cdot \frac{\partial z}{\partial b} \\
&= \frac{\partial}{\partial \hat{y}} \left[-y \cdot ln(\hat{y}) - (1-y)(ln(1-\hat{y}))\right] \cdot \frac{\partial \hat{y}}{\partial z} \cdot \frac{\partial z}{\partial b} \\
&= \left[-y \cdot \frac{1}{\hat{y}} - (1- y)(\frac{1}{1-\hat{y}} \cdot -1)\right] \cdot \frac{\partial \hat{y}}{\partial z} \cdot \frac{\partial z}{\partial b} \\
&= \left[-\frac{y}{\hat{y}}+\frac{1-y}{1-\hat{y}}\right] \cdot \frac{\partial \hat{y}}{\partial z} \cdot \frac{\partial z}{\partial b} \\
&= \left[-\frac{y \cdot (1-\hat{y})}{\hat{y} \cdot (1-\hat{y})} + \frac{(1-y) \cdot \hat{y}}{(1-\hat{y}) \cdot \hat{y}}\right] \cdot\frac{\partial \hat{y}}{\partial z}\cdot\frac{\partial z}{\partial b} \\
&= \left[\frac{-y\cdot (1-\hat{y})+(1-y)\cdot \hat{y}}{\hat{y}\cdot (1-\hat{y})}\right] \cdot \frac{\partial \hat{y}}{\partial z} \cdot \frac{\partial z}{\partial b} \\
&= \left[\frac{-y+y\hat{y}+\hat{y}-\hat{y}y}{\hat{y} \cdot (1-\hat{y})}\right] \cdot \frac{\partial \hat{y}}{\partial z} \cdot \frac{\partial z}{\partial b} \\
&= \left[\frac{\hat{y}-y +y\hat{y}-\hat{y}y}{\hat{y} \cdot (1-\hat{y})}\right] \cdot \frac{\partial \hat{y}}{\partial z}\cdot \frac{\partial z}{\partial b} \\
&= \frac{\hat{y}-y}{\hat{y} \cdot (1-\hat{y})} \cdot \frac{\partial \hat{y}}{\partial z} \cdot \frac{\partial z}{\partial b} \\
&= \frac{\hat{y}-y}{\hat{y} \cdot (1-\hat{y})} \cdot 
\end{align}

$$


