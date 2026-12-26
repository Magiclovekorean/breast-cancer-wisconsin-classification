# Logistic regression

## Base definition of logistic regression
The hypothesis of logistic regression is:

$$
f_{\mathbf{w},b}(x) = \sigma(z)
$$

where

$$
\sigma(z) = \frac{1}{1 + e^{-z}}
$$

and

$$
z = \mathbf{w}^{T}\mathbf{x} + b
$$

## Loss and cost for logistic regression
Let us first introduce the notation for the training examples. The training set contains $m$ examples $\{(x^{(i)}, y^{(i)})\}_{i=1}^{m}$, where:

- $x^{(i)}$ is the input feature vector of example $i$.
- $y^{(i)}$ is the true label of example $i$.
- $\hat{y}^{(i)} = f_{\mathbf{w},b}(x^{(i)})$ is the prediction for example $i$.

The loss function for logistic regression measures the prediction error for a single training example:

$$
L(y, \hat{y}) = -y \cdot \ln(\hat{y}) - (1 - y)\ln(1-\hat{y})
$$

The cost function over all $m$ training examples is the average of the single-example losses:

$$
J(\mathbf{w}, b) = \frac{1}{m}\sum_{i=1}^{m} L\left(y^{(i)}, \hat{y}^{(i)}\right)
$$

## Sigmoid derivative
Before deriving gradient descent, let's first introduce the sigmoid derivative:

$$
\begin{align}
\sigma'(z) &= \frac{\partial}{\partial z}\left[\frac{1}{1+e^{-z}}\right] \\
&= \frac{\partial}{\partial z}\left(1+e^{-z}\right)^{-1} \\
&= -1 \cdot \left(1+ e^{-z} \right)^{-2} \cdot \frac{\partial}{\partial z} \left(1 + e^{-z} \right) \\
&= -\left(1+ e^{-z}\right)^{-2} \cdot e^{-z} \cdot (-1) \\
&= -\left(1+e^{-z}\right)^{-2} \cdot \left(-e^{-z} \right) \\
&= \left(1+e^{-z}\right)^{-2}\cdot e^{-z} \\
&= \frac{e^{-z}}{\left(1+e^{-z} \right)^{2}} \\
&= \frac{1}{1+e^{-z}}\cdot \left(\frac{e^{-z}}{1+e^{-z}}\right) \\
&= \sigma(z) \cdot \left(\frac{\left(e^{-z} +1\right)-1}{1+e^{-z}}\right) \\
&= \sigma(z) \cdot \left( \frac{e^{-z}+1}{1+e^{-z}} -\frac{1}{1+e^{-z}}\right) \\
&= \sigma(z) \cdot \left(1- \sigma(z) \right)
\end{align}
$$

## Gradient descent
We may use gradient descent to find the best parameters $\mathbf{w}$ and $b$ as follows:

$$
w_j := w_j - \alpha \frac{\partial J}{\partial w_j} \\
b := b - \alpha \frac{\partial J}{\partial b}
$$


Let us derive these gradients as follows, starting with $\frac{\partial J}{\partial b}$. Since $J$ is the average of the single-example losses, its partial derivative is the average of the partial derivatives of each loss:

$$
\frac{\partial J}{\partial b} = \frac{1}{m}\sum_{i=1}^{m}\frac{\partial L\left(y^{(i)}, \hat{y}^{(i)}\right)}{\partial b}
$$

We now derive the derivative of the loss of one example, dropping the superscript $(i)$ for readability:

$$
\begin{align}
\frac{\partial L}{\partial b}
&= \frac{\partial L}{\partial \hat{y}} \cdot \frac{\partial \hat{y}}{\partial z} \cdot \frac{\partial z}{\partial b} \\
&= \frac{\partial}{\partial \hat{y}} \left[-y \cdot \ln(\hat{y}) - (1-y)(\ln(1-\hat{y}))\right] \cdot \frac{\partial \hat{y}}{\partial z} \cdot \frac{\partial z}{\partial b} \\
&= \left[-y \cdot \frac{1}{\hat{y}} - (1- y)(\frac{1}{1-\hat{y}} \cdot -1)\right] \cdot \frac{\partial \hat{y}}{\partial z} \cdot \frac{\partial z}{\partial b} \\
&= \left[-\frac{y}{\hat{y}}+\frac{1-y}{1-\hat{y}}\right] \cdot \frac{\partial \hat{y}}{\partial z} \cdot \frac{\partial z}{\partial b} \\
&= \left[-\frac{y \cdot (1-\hat{y})}{\hat{y} \cdot (1-\hat{y})} + \frac{(1-y) \cdot \hat{y}}{(1-\hat{y}) \cdot \hat{y}}\right] \cdot\frac{\partial \hat{y}}{\partial z}\cdot\frac{\partial z}{\partial b} \\
&= \left[\frac{-y\cdot (1-\hat{y})+(1-y)\cdot \hat{y}}{\hat{y}\cdot (1-\hat{y})}\right] \cdot \frac{\partial \hat{y}}{\partial z} \cdot \frac{\partial z}{\partial b} \\
&= \left[\frac{-y+y\hat{y}+\hat{y}-\hat{y}y}{\hat{y} \cdot (1-\hat{y})}\right] \cdot \frac{\partial \hat{y}}{\partial z} \cdot \frac{\partial z}{\partial b} \\
&= \left[\frac{\hat{y}-y +y\hat{y}-\hat{y}y}{\hat{y} \cdot (1-\hat{y})}\right] \cdot \frac{\partial \hat{y}}{\partial z}\cdot \frac{\partial z}{\partial b} \\
&= \frac{\hat{y}-y}{\hat{y} \cdot (1-\hat{y})} \cdot \frac{\partial \hat{y}}{\partial z} \cdot \frac{\partial z}{\partial b} \\
&= \frac{\hat{y}-y}{\hat{y} \cdot (1-\hat{y})} \cdot \frac{\partial}{\partial z}\sigma(z) \cdot \frac{\partial z}{\partial b} \\
&= \frac{\hat{y}-y}{\hat{y} \cdot (1-\hat{y})} \cdot \left(\sigma(z) \cdot (1- \sigma(z))\right) \cdot \frac{\partial z}{\partial b} \\
&= \frac{\hat{y}-y}{\hat{y} \cdot (1-\hat{y})}\cdot \hat{y}\cdot(1-\hat{y}) \cdot \frac{\partial z}{\partial b} \\
&= (\hat{y}-y) \cdot \frac{\partial z}{\partial b} \\
&= (\hat{y}-y) \cdot \frac{\partial}{\partial b} \left(\sum_{k=1}^{n}\left(w_k x_k \right) + b \right)\\
&= \left(\hat{y}-y \right) \cdot 1 \\
&= \hat{y}-y = f_{\mathbf{w},b}(x)-y
\end{align}
$$

Substituting this back into the average over all training examples gives:

$$
\frac{\partial J}{\partial b} = \frac{1}{m}\sum_{i=1}^{m}\left(\hat{y}^{(i)}-y^{(i)}\right)
$$

Let's derive the gradient of the cost with respect to $w_j$ in the same way. We will skip all the steps that do not vary when deriving with respect to another parameter. Again, $J$ is the average of the single-example losses, so:

$$
\begin{align}
\frac{\partial J}{\partial w_j}
&= \frac{1}{m}\sum_{i=1}^{m}\frac{\partial L\left(y^{(i)}, \hat{y}^{(i)}\right)}{\partial w_j} \\
&= \frac{1}{m}\sum_{i=1}^{m}\left(\hat{y}^{(i)}-y^{(i)}\right) \cdot \frac{\partial z^{(i)}}{\partial w_j} \\
&= \frac{1}{m}\sum_{i=1}^{m}\left(\hat{y}^{(i)}-y^{(i)}\right) \cdot \frac{\partial}{\partial w_j} \left(\sum_{k=1}^{n}\left(w_k x_k^{(i)}\right) + b \right)\\
&= \frac{1}{m}\sum_{i=1}^{m}\left(\hat{y}^{(i)}-y^{(i)}\right) \cdot x_j^{(i)}
\end{align}
$$

## Final gradient descent updates
Substituting the dataset-level gradients into the update rules gives, for each weight:

$$
w_j := w_j - \frac{\alpha}{m}\sum_{i=1}^{m}\left(\hat{y}^{(i)}-y^{(i)}\right)x_j^{(i)}
$$

and for the bias:

$$
b := b - \frac{\alpha}{m}\sum_{i=1}^{m}\left(\hat{y}^{(i)}-y^{(i)}\right)
$$

### Vectorized notation
Let $X \in \mathbb{R}^{m \times n}$ be the design matrix whose $i$-th row is $\left(x^{(i)}\right)^T$, let $\mathbf{w} \in \mathbb{R}^{n}$ be the weight vector, and let $\hat{\mathbf{y}}, \mathbf{y} \in \mathbb{R}^{m}$ be the prediction and label vectors:

$$
X = \begin{bmatrix}
\left(x^{(1)}\right)^T \\
\vdots \\
\left(x^{(m)}\right)^T
\end{bmatrix},
\qquad
\hat{\mathbf{y}} = \begin{bmatrix}
\hat{y}^{(1)} \\
\vdots \\
\hat{y}^{(m)}
\end{bmatrix},
\qquad
\mathbf{y} = \begin{bmatrix}
y^{(1)} \\
\vdots \\
y^{(m)}
\end{bmatrix}.
$$

Then the gradients can be written compactly as:

$$
\nabla_{\mathbf{w}} J = \frac{1}{m}X^T(\hat{\mathbf{y}} - \mathbf{y}),
\qquad
\frac{\partial J}{\partial b} = \frac{1}{m}\mathbf{1}^T(\hat{\mathbf{y}} - \mathbf{y}),
$$

where $\mathbf{1} \in \mathbb{R}^{m}$ is the all-ones vector.

This gives the vectorized gradient descent updates:

$$
\mathbf{w} := \mathbf{w} - \frac{\alpha}{m}X^T(\hat{\mathbf{y}} - \mathbf{y})
$$

$$
b := b - \frac{\alpha}{m}\mathbf{1}^T(\hat{\mathbf{y}} - \mathbf{y})
$$

Here, the $j$-th component of $X^T(\hat{\mathbf{y}} - \mathbf{y})$ is $\sum_{i=1}^{m}(\hat{y}^{(i)} - y^{(i)})x_j^{(i)}$, which matches the scalar update above.
