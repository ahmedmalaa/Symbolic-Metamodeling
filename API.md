# pysymbolic API

A short reference for the symbolic metamodel, the univariate fitter and the instance-wise feature-importance benchmark, with their options.

## Symbolic metamodel

```python
from pysymbolic.algorithms.symbolic_metamodeling import symbolic_metamodel

metamodel = symbolic_metamodel(model, X, mode="classification", metamodel_type="interaction", gradients=None, r=1)
metamodel.fit(num_iter=10, batch_size=100, learning_rate=.01)

metamodel.evaluate(X_test)          # metamodel predictions
metamodel.exact_expression          # symbolic expression (sympy)
```

### Arguments

| Argument | Values | Description |
|---|---|---|
| `model` | fitted model | The black box. Needs `predict_proba` in classification mode, `predict` in regression mode. |
| `X` | array, n x d | Points where the black box is queried. Features are expected in [0, 1]. |
| `mode` | `"classification"` (default), `"regression"` | Classification fits the log-odds of `predict_proba(X)[:, 1]` and returns probabilities. Regression fits `predict(X)` directly. |
| `metamodel_type` | `"interaction"` (default), `"two_layer"` | The form of the metamodel (see below). |
| `gradients` | `None` (default), `"series"`, `"finite_difference"`, `"complex_step"` | How the gradients of the G-functions w.r.t. their parameters are computed (see below). `None` means `"series"` for the interaction metamodel and `"complex_step"` for the two-layer metamodel. |
| `r` | int, default 1 | Two-layer metamodel only: it has `r + 1` outer functions. |

Every basis function is a Meijer G-function G(a, a; a, b | c x) with parameters theta = (a, b, c), evaluated through its order-3 Taylor polynomial around x = 0.5.

### Metamodel types

**`"interaction"`** is the original implementation: a weighted sum of G-functions of every feature x_j and every pairwise product x_i x_j (r = 0 and an identity outer function in Eq. 3 of the paper), i.e., d + d(d - 1)/2 G-functions. `fit` tunes the G-functions of the single features, fits the weights by ridge regression, then takes `num_iter` gradient steps of size `learning_rate`.

**`"two_layer"`** is the Kolmogorov decomposition in Eqs. (3) and (5) of the paper (Figure 3), a 2-layer network of (r + 1)(d + 1) G-functions:

    g(x) = sum_{i=0..r} w_i G(theta_out_i | (1/d) sum_j G(theta_in_ij | x_j)) + w_0

`fit` initializes each inner G-function by fitting it to the (min-max scaled) model output as a function of its own feature, starts the outer G-functions at log(1 + z), z log(1 + z), ..., fits the weights by ridge regression, then takes `num_iter` Adam steps of size `learning_rate` (a step that gives non-finite values is undone and the step size halved). The notebooks use `num_iter` = 200 to 300 and `learning_rate=0.05`.

### Gradient options

| Option | What it computes |
|---|---|
| `"series"` | The original implementation: closed-form derivatives of a truncated series expansion of the G-function (`basis_grad`). Needs c x > 0. |
| `"finite_difference"` | Forward difference (G(theta + h e_k) - G(theta)) / h, with h = `FINITE_DIFFERENCE_STEP` (1e-6). |
| `"complex_step"` | Eq. (6) of the paper: Im G(theta + i h e_k) / h, with h = `COMPLEX_STEP` (1e-20). Valid while the arguments of the G-functions are positive. |

`"finite_difference"` and `"complex_step"` differentiate the Taylor polynomial that the metamodel evaluates. For the interaction metamodel, the option only changes how the derivative of each G-function is computed; the update rule is the original one. For the two-layer metamodel, `"finite_difference"` and `"complex_step"` are applied to the full metamodel output, and `"series"` is combined through the chain rule.

### Methods and attributes

| Name | Description |
|---|---|
| `fit(num_iter=10, batch_size=100, learning_rate=.01)` | Fits the metamodel. |
| `evaluate(X)` | Metamodel predictions (probabilities in classification mode). |
| `get_instancewise_scores(X)` | For each row of `X`, the absolute gradients of the metamodel w.r.t. each feature, used as instance-wise feature importance. |
| `exact_expression` | Symbolic expression in closed form (sympy). Features are named `X0`, `X1`, ... |
| `approx_expression` | Polynomial form of the metamodel (the Taylor polynomials of the G-functions), which is what `evaluate` computes. |
| `params` | Parameters (a, b, c) of the G-functions, one row each. For the two-layer metamodel, these are the inner functions: row `i * d + j` holds theta_in_ij. |
| `params_out` | Two-layer metamodel only: parameters of the outer functions. |
| `init_model.coef_`, `init_model.intercept_` | Output weights w_i (intercept w_0 for the two-layer metamodel only). |
| `metamodel_loss` | Training loss (on the mini-batch) at each gradient step. |

### Examples

Explaining a classifier with the original metamodel:

```python
metamodel = symbolic_metamodel(model, X_train, metamodel_type="interaction", gradients="series")
metamodel.fit(num_iter=10, batch_size=X_train.shape[0], learning_rate=.01)
scores    = metamodel.get_instancewise_scores(X_test)
```

Learning a function with query access only, using the two-layer metamodel:

```python
class black_box:
    def __init__(self, f): self.f = f
    def predict(self, X): return self.f(X)

f         = lambda X: X[:, 0] * X[:, 1]
metamodel = symbolic_metamodel(black_box(f), X_train, mode="regression", metamodel_type="two_layer", gradients="complex_step", r=1)
metamodel.fit(num_iter=300, batch_size=X_train.shape[0], learning_rate=0.05)
```

## Univariate fitter

```python
from pysymbolic.algorithms.symbolic_expressions import get_symbolic_model

symbolic_model, R2 = get_symbolic_model(f, npoints, xrange, gradients="finite_difference")
```

Fits a single Meijer G-function to a univariate function `f` on `npoints` points in `xrange = [low, high]`, trying the G-function orders in the hyperparameter list until the loss falls below 1e-4, and returns the best `MeijerG` object and its R2. `gradients` is `"finite_difference"` (default, the original implementation: scipy's CG optimizer estimates the gradient) or `"complex_step"` (Eq. 6 of the paper, with h = 1e-20). The returned object has `expression()`, `approx_expression()` and `evaluate(X)`.

## Instance-wise feature-importance benchmark

```python
from pysymbolic.algorithms.instancewise_feature_selection import get_instancewise_median_ranks

ranks = get_instancewise_median_ranks(dataset_="XOR", num_samples=1000, num_selected_features=2, method_="SM",
                                      metamodel_type="two_layer", gradients="complex_step", r=1,
                                      num_iter=200, learning_rate=0.05)
```

`dataset_` is `"XOR"`, `"nonlinear_additive"` or `"switch"`, and `method_` is `"L2X"`, `"SHAP"`, `"LIME"`, `"SR"`, `"DeepLIFT"` or `"SM"`. Returns, for each test sample, the median rank of the true features (lower is better). The keyword arguments are used only by `"SM"`: `metamodel_type`, `gradients` and `r` go to `symbolic_metamodel`, and `num_iter` and `learning_rate` (defaults 10 and 0.01) go to `fit`.
