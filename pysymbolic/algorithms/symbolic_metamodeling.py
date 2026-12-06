

# Copyright (c) 2019, Ahmed M. Alaa
# Licensed under the BSD 3-clause license (see LICENSE.txt)

from __future__ import absolute_import, division, print_function

import sys, os, time
import numpy as np
import pandas as pd
import scipy as sc
from scipy.special import digamma, gamma
import itertools
import copy

from mpmath import *
from sympy import *
#from sympy.printing.theanocode import theano_function
from sympy.utilities.autowrap import ufuncify

from pysymbolic.models.special_functions import *

from tqdm import tqdm, trange, tqdm_notebook, tnrange

import warnings
warnings.filterwarnings("ignore")
if not sys.warnoptions:
    warnings.simplefilter("ignore")

from sklearn.preprocessing import PolynomialFeatures
from sklearn.preprocessing import MinMaxScaler
from xgboost import XGBClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sympy import Integral, Symbol
from sympy.abc import x, y

from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split


def is_ipython():
    
    try:
        
        __IPYTHON__
        
        return True
    
    except NameError:
        
        return False


def basis(a, b, c, x, hyper_order=[1, 2, 2, 2]):
    
    epsilon = 0.001
    
    func_   = MeijerG(theta=[a, a, a, b, c], order=hyper_order, approximation_order=3)
    
    return func_.evaluate(x + epsilon)

def basis_expression(a, b, c, hyper_order=[1, 2, 2, 2]):
    
    func_ = MeijerG(theta=[a, a, a, b, c], order=hyper_order, approximation_order=3)
    
    return func_
    

def basis_grad(a, b, c, x, hyper_order=[1, 2, 2, 2]):
    
    K1     = sc.special.digamma(a - b + 1)
    K2     = sc.special.digamma(a - b + 2)
    K3     = sc.special.digamma(a - b + 3)
    K4     = sc.special.digamma(a - b + 4)
    
    G1     = sc.special.gamma(a - b + 1)
    G2     = sc.special.gamma(a - b + 2)
    G3     = sc.special.gamma(a - b + 3)
    G4     = sc.special.gamma(a - b + 4)
    
    nema1  = 6 * ((c * x)**3) * (K4 - np.log(c * x))
    nema2  = 2 * ((c * x)**2) * (-K3 + np.log(c * x))
    nema3  = (c * x) * (K2 - np.log(c * x))
    nema4  = -1 * (K1 - np.log(c * x))
    
    nemb1  = -1 * 6 * ((c * x)**3) * K4 
    nemb2  = 2 * ((c * x)**2) * K3 
    nemb3  = -1 * (c * x) * K2 
    nemb4  = K1 
    
    nemc1  = -1 * (c**2) * (x**3) * (6 * a + 18)
    nemc2  = (c * (x**2)) * (4 + 2 * a) 
    nemc3  = -1 * x * (1 + a)
    nemc4  = a / c
    
    grad_a = ((c * x) ** a) * (nema1/G4 + nema2/G3 + nema3/G2 + nema4/G1) 
    grad_b = ((c * x) ** a) * (nemb1/G4 + nemb2/G3 + nemb3/G2 + nemb4/G1) 
    grad_c = ((c * x) ** a) * (nemc1/G4 + nemc2/G3 + nemc3/G2 + nemc4/G1) 

    return grad_a, grad_b, grad_c


"""
Options for computing the gradients of the basis functions w.r.t. their parameters (a, b, c):

    'series'            : closed-form derivatives of a truncated series expansion of the G-function (basis_grad above).
                          This is the original implementation, and is the default for the interaction metamodel.
    'finite_difference' : forward finite differences of the basis function, (G(theta + h e_k) - G(theta)) / h.
    'complex_step'      : the complex-step formula in Eq. (6) of the paper, Im[G(theta + i h e_k)] / h, which
                          involves no subtraction and is accurate to machine precision for very small h.

The 'finite_difference' and 'complex_step' options differentiate exactly the function that the metamodel evaluates
(the Taylor polynomial of the G-function built by MeijerG.approx_expression).
"""

GRADIENT_OPTIONS        = ['series', 'finite_difference', 'complex_step']
METAMODEL_OPTIONS       = ['interaction', 'two_layer']

FINITE_DIFFERENCE_STEP  = 1e-6
COMPLEX_STEP            = 1e-20


def basis_coefficients(a, b, c, hyper_order=[1, 2, 2, 2], approximation_order=3, midpoint=0.5):

    """
    Returns the Taylor coefficients (around the midpoint) of the basis function. These are the coefficients of the
    polynomial built by MeijerG.approx_expression, computed in complex arithmetic so that a, b and c can be complex.
    """
    
    # chop=False keeps the tiny imaginary parts that carry the complex-step derivative (mpmath chops them by default)
    
    func_   = MeijerG(theta=[a, a, a, b, c], order=hyper_order, approximation_order=approximation_order)
    coeffs_ = taylor(func_.math_expr, midpoint, approximation_order, chop=False)
    
    return np.array([complex(coeffs_[k]) for k in range(len(coeffs_))])


def basis_values(coeffs, x, midpoint=0.5):

    """
    Evaluates the basis function given its Taylor coefficients. Same function as basis(), but vectorized, and it keeps
    the imaginary part when the coefficients are complex.
    """
    
    epsilon = 0.001
    
    return np.polyval(coeffs[::-1], x + epsilon - midpoint)


def basis_input_grad(coeffs, x, midpoint=0.5):

    """
    Derivative of the basis function w.r.t. its input x, given its Taylor coefficients.
    """
    
    epsilon = 0.001
    
    return np.polyval((coeffs[1:] * np.arange(1, len(coeffs)))[::-1], x + epsilon - midpoint)


def basis_gradients(a, b, c, x, gradients="series", hyper_order=[1, 2, 2, 2]):

    """
    Returns the derivatives of the basis function at x w.r.t. its parameters (a, b, c) using the selected gradients option.
    """
    
    epsilon = 0.001
    
    if gradients == "series":
        
        return basis_grad(a, b, c, x + epsilon)
    
    theta_  = np.array([a, b, c], dtype=float)
    grads_  = []
    
    if gradients == "finite_difference":
        
        f_0 = np.real(basis_values(basis_coefficients(theta_[0], theta_[1], theta_[2], hyper_order), x))
    
    for k in range(3):
        
        if gradients == "complex_step":
            
            theta_h = theta_ + 1j * COMPLEX_STEP * np.eye(3)[k]
            f_h     = basis_values(basis_coefficients(theta_h[0], theta_h[1], theta_h[2], hyper_order), x)
            
            grads_.append(np.imag(f_h) / COMPLEX_STEP)
        
        elif gradients == "finite_difference":
            
            theta_h = theta_ + FINITE_DIFFERENCE_STEP * np.eye(3)[k]
            f_h     = np.real(basis_values(basis_coefficients(theta_h[0], theta_h[1], theta_h[2], hyper_order), x))
            
            grads_.append((f_h - f_0) / FINITE_DIFFERENCE_STEP)
        
        else:
            
            raise ValueError("gradients should be one of %s" % GRADIENT_OPTIONS)
    
    return grads_[0], grads_[1], grads_[2]



def tune_single_dim(lr, n_iter, x, y, verbosity=False, gradients="series"):
    
    epsilon   = 0.001
    x         = x + epsilon
    
    a         = 2
    b         = 1
    c         = 1
    
    batch_size  = np.min((x.shape[0], 500)) 
    
    for u in range(n_iter):
        
        batch_index = np.random.choice(list(range(x.shape[0])), size=batch_size)
        
        if gradients == "series":
            
            new_grads   = basis_grad(a, b, c, x[batch_index])
            func_true   = basis(a, b, c, x[batch_index])
        
        else:
            
            new_grads   = basis_gradients(a, b, c, x[batch_index], gradients=gradients)
            func_true   = np.real(basis_values(basis_coefficients(a, b, c), x[batch_index]))
        
        loss        =  np.mean((func_true - y[batch_index])**2)
        
        if verbosity:
        
            print("Iteration: %d \t--- Loss: %.3f" % (u, loss))
        
        grads_a   = np.mean(2 * new_grads[0] * (func_true - y[batch_index]))
        grads_b   = np.mean(2 * new_grads[1] * (func_true - y[batch_index]))
        grads_c   = np.mean(2 * new_grads[2] * (func_true - y[batch_index]))
        
        a         = a - lr * grads_a
        b         = b - lr * grads_b
        c         = c - lr * grads_c
        
    return a, b, c 


def compose_features(params, X):
    
    X_out = [basis(a=float(params[k, 0]), b=float(params[k, 1]), c=float(params[k, 2]), 
                   x=X[:, k], hyper_order=[1, 2, 2, 2]) for k in range(X.shape[1])] 
    
    return np.array(X_out).T
    

class symbolic_metamodel:
    
    """
    Symbolic metamodel of a black-box model, with the following options:
    
    :param metamodel_type: 'interaction' (default) is the original implementation: g(x) = sum_k w_k G(theta_k | z_k), where z_k
                           runs over the features x_j and all pairwise interactions x_i * x_j (r = 0 and g_out = identity in Eq. 3).
                           'two_layer' is the Kolmogorov decomposition in Eqs. (3) and (5) of the paper, a 2-layer network of
                           G-functions: g(x) = sum_{i=0}^{r} w_i G(theta^out_i | (1/d) sum_j G(theta^in_ij | x_j)) + w_0, where the
                           output weights w_i and the 1/d normalization are absorbed into the outer G-functions in Eq. (5).
    :param gradients: How the gradients of the G-functions w.r.t. their parameters are computed: 'series', 'finite_difference'
                      or 'complex_step' (Eq. 6 in the paper). Defaults to 'series' (the original implementation) for the
                      interaction metamodel, and to 'complex_step' for the two-layer metamodel.
    :param r: Number of outer functions minus one (r in Eq. 3), used only by the two-layer metamodel.
    """
    
    def __init__(self, model, X, mode="classification", metamodel_type="interaction", gradients=None, r=1):
        
        if metamodel_type not in METAMODEL_OPTIONS:
            
            raise ValueError("metamodel_type should be one of %s" % METAMODEL_OPTIONS)
        
        if gradients is None:
            
            gradients = "series" if metamodel_type == "interaction" else "complex_step"
        
        if gradients not in GRADIENT_OPTIONS:
            
            raise ValueError("gradients should be one of %s" % GRADIENT_OPTIONS)
        
        self.metamodel_type   = metamodel_type
        self.gradients        = gradients
        self.mode             = mode
        self.r                = r
        
        if self.metamodel_type == "interaction":
            
            self.feature_expander = PolynomialFeatures(2, include_bias=False, interaction_only=True)
            self.X                = X
            self.X_new            = self.feature_expander.fit_transform(X) 
            self.X_names          = self.feature_expander.get_feature_names()
        
        else:
            
            self.X                = X
            self.X_new            = X
            self.X_names          = ['x' + str(k) for k in range(X.shape[1])]
        
        if mode == "classification": 
        
            self.Y                = model.predict_proba(self.X)[:, 1]
            self.Y_r              = np.log(self.Y/(1 - self.Y))
            
        else:
            
            self.Y_r              = model.predict(self.X)
        
        
        a_init                = 1.393628702223735
        b_init                = 1.020550117939659
        c_init                = 1.491820813243337
        
        if self.metamodel_type == "interaction":
            
            self.num_basis        = self.X_new.shape[1]
            self.params_per_basis = 3
            self.total_params     = self.num_basis * self.params_per_basis + 1
        
            self.params           = np.tile(np.array([a_init, b_init, c_init]), [self.num_basis, 1])
        
        else:
            
            # inner G-functions: row i * d + j holds the parameters of G(theta^in_ij | x_j)
            # outer G-functions: row i initialized at G(1+i, 1+i; 1+i, i | z) = z^i log(1 + z), i.e., log(1 + z), z log(1 + z), ...
            
            self.num_outer        = self.r + 1
            self.num_basis        = self.num_outer * self.X.shape[1]
            self.params_per_basis = 3
            self.total_params     = (self.num_basis + self.num_outer) * self.params_per_basis + self.num_outer + 1
            
            self.params           = np.tile(np.array([a_init, b_init, c_init]), [self.num_basis, 1])
            self.params_out       = np.array([[1.0 + k, 0.0 + k, 1.0] for k in range(self.num_outer)])
        
        if is_ipython() and get_ipython().__class__.__name__ == 'ZMQInteractiveShell':
            
            self.tqdm_mode = tqdm_notebook
            
        else:
            
            self.tqdm_mode = tqdm
            
    
    def set_equation(self, reset_init_model=False):
         
        if self.metamodel_type == "interaction":
            
            self.X_init       = compose_features(self.params, self.X_new)
        
        else:
            
            self.X_init       = self.compose_two_layer(self.X_new)
        
        if reset_init_model:
            
            if self.metamodel_type == "interaction":
            
                self.init_model   = Ridge(alpha=.1, fit_intercept=False, normalize=True) #LinearRegression
            
            else:
                
                self.init_model   = Ridge(alpha=.1, fit_intercept=True, normalize=True)
            
            self.init_model.fit(self.X_init, self.Y_r)
    
    def get_gradients(self, Y_true, Y_metamodel, batch_index=None):
        
        param_grads = self.params * 0
        epsilon     = 0.001 
        
        for k in range(self.params.shape[0]):
            
            a                 = float(self.params[k, 0])
            b                 = float(self.params[k, 1])
            c                 = float(self.params[k, 2])
            
            if batch_index is None:
                grads_vals    = basis_gradients(a, b, c, self.X_new[:, k], gradients=self.gradients)
            else:
                grads_vals    = basis_gradients(a, b, c, self.X_new[batch_index, k], gradients=self.gradients)
            
            param_grads[k, :] = np.array(self.loss_grads(Y_true, Y_metamodel, grads_vals))
        
        return param_grads
    
    
    def two_layer_coefficients(self, params=None, params_out=None):
        
        """
        Taylor coefficients of all inner and outer G-functions of the two-layer metamodel
        """
        
        params     = self.params if params is None else params
        params_out = self.params_out if params_out is None else params_out
        
        coeffs_in  = [basis_coefficients(params[k, 0], params[k, 1], params[k, 2]) for k in range(params.shape[0])]
        coeffs_out = [basis_coefficients(params_out[k, 0], params_out[k, 1], params_out[k, 2]) for k in range(params_out.shape[0])]
        
        return coeffs_in, coeffs_out
    
    
    def two_layer_hidden(self, coeffs_in, X):
        
        """
        Inputs to the outer G-functions: z_i = (1/d) sum_j G(theta^in_ij | x_j)
        """
        
        d_ = X.shape[1]
        
        return [np.mean([basis_values(coeffs_in[i * d_ + j], X[:, j]) for j in range(d_)], axis=0) for i in range(self.num_outer)]
    
    
    def two_layer_features(self, X, coeffs_in, coeffs_out):
        
        """
        Outputs of the outer G-functions: G(theta^out_i | z_i), i = 0,..., r  (complex if the coefficients are complex)
        """
        
        hidden_ = self.two_layer_hidden(coeffs_in, X)
        
        return np.array([basis_values(coeffs_out[i], hidden_[i]) for i in range(self.num_outer)]).T
    
    
    def compose_two_layer(self, X):
        
        coeffs_in, coeffs_out = self.two_layer_coefficients()
        
        return np.real(self.two_layer_features(X, coeffs_in, coeffs_out))
    
    
    def two_layer_output(self, X, coeffs_in, coeffs_out):
        
        """
        Output of the two-layer metamodel G(x; theta) (before the sigmoid link), computed in complex arithmetic
        """
        
        return np.dot(self.two_layer_features(X, coeffs_in, coeffs_out), self.init_model.coef_) + self.init_model.intercept_
    
    
    def get_gradients_two_layer(self, Y_true, Y_metamodel, batch_index):
        
        """
        Gradients of the loss w.r.t. all parameters of the two-layer metamodel. With 'complex_step' and 'finite_difference',
        the formulas are applied to the full metamodel output, i.e., dG(x; theta)/dtheta_k = Im[G(x; theta + i h e_k)] / h.
        With 'series', the derivatives of each G-function are given by basis_grad and combined through the chain rule.
        """
        
        epsilon       = 0.001
        X_            = self.X_new[batch_index, :]
        d_            = X_.shape[1]
        loss_weights  = -2 * (Y_true - Y_metamodel)
        
        coeffs_in, coeffs_out = self.two_layer_coefficients()
        
        hidden_       = self.two_layer_hidden(coeffs_in, X_)
        features_     = np.real(self.two_layer_features(X_, coeffs_in, coeffs_out))
        output_0      = np.real(self.two_layer_output(X_, coeffs_in, coeffs_out))
        
        grads_in      = self.params * 0
        grads_out     = self.params_out * 0
        
        for k in range(self.num_basis + self.num_outer):
            
            is_inner  = k < self.num_basis
            idx_      = k if is_inner else k - self.num_basis
            theta_    = self.params[idx_, :] if is_inner else self.params_out[idx_, :]
            
            if self.gradients == "series":
                
                outer_    = int(np.floor(idx_ / d_)) if is_inner else idx_
                
                if is_inner:
                    
                    series_grads = basis_grad(theta_[0], theta_[1], theta_[2], X_[:, idx_ % d_] + epsilon)
                    chain_       = self.init_model.coef_[outer_] * np.real(basis_input_grad(coeffs_out[outer_], hidden_[outer_])) / d_
                
                else:
                    
                    series_grads = basis_grad(theta_[0], theta_[1], theta_[2], np.real(hidden_[outer_]) + epsilon)
                    chain_       = self.init_model.coef_[outer_]
                
                output_grads = [chain_ * series_grads[u] for u in range(3)]
            
            else:
                
                output_grads = []
                
                for u in range(3):
                    
                    if self.gradients == "complex_step":
                        
                        theta_h = theta_ + 1j * COMPLEX_STEP * np.eye(3)[u]
                    
                    else:
                        
                        theta_h = theta_ + FINITE_DIFFERENCE_STEP * np.eye(3)[u]
                    
                    coeffs_in_h  = list(coeffs_in)
                    coeffs_out_h = list(coeffs_out)
                    
                    if is_inner:
                        
                        coeffs_in_h[idx_]  = basis_coefficients(theta_h[0], theta_h[1], theta_h[2])
                    
                    else:
                        
                        coeffs_out_h[idx_] = basis_coefficients(theta_h[0], theta_h[1], theta_h[2])
                    
                    output_h = self.two_layer_output(X_, coeffs_in_h, coeffs_out_h)
                    
                    if self.gradients == "complex_step":
                        
                        output_grads.append(np.imag(output_h) / COMPLEX_STEP)
                    
                    else:
                        
                        output_grads.append((np.real(output_h) - output_0) / FINITE_DIFFERENCE_STEP)
            
            if is_inner:
                
                grads_in[idx_, :]  = np.array([np.mean(loss_weights * output_grads[u]) for u in range(3)])
            
            else:
                
                grads_out[idx_, :] = np.array([np.mean(loss_weights * output_grads[u]) for u in range(3)])
        
        grads_coef      = np.array([np.mean(loss_weights * features_[:, k]) for k in range(self.num_outer)])
        grads_intercept = np.mean(loss_weights)
        
        return grads_in, grads_out, grads_coef, grads_intercept
        
    
    def loss(self, Y_true, Y_metamodel):
        
        return np.mean((Y_true - Y_metamodel)**2)
    
    def loss_grads(self, Y_true, Y_metamodel, param_grads_x):
        
        loss_grad_a = np.mean(2 * (Y_true - Y_metamodel) * param_grads_x[0])
        loss_grad_b = np.mean(2 * (Y_true - Y_metamodel) * param_grads_x[1])
        loss_grad_c = np.mean(2 * (Y_true - Y_metamodel) * param_grads_x[2])
        
        return loss_grad_a, loss_grad_b, loss_grad_c 
    
    def loss_grad_coeff(self, Y_true, Y_metamodel, param_grads_x):
        
        loss_grad_ = np.mean(2 * (Y_true - Y_metamodel) * param_grads_x)
        
        return loss_grad_
        
    
    def fit(self, num_iter=10, batch_size=100, learning_rate=.01):
        
        if self.metamodel_type == "two_layer":
            
            return self.fit_two_layer(num_iter=num_iter, batch_size=batch_size, learning_rate=learning_rate)
        
        print("---- Tuning the basis functions ----")
        
        for u in self.tqdm_mode(range(self.X.shape[1])):
            
            self.params[u, :] = tune_single_dim(lr=0.1, n_iter=500, x=self.X_new[:, u], y=self.Y_r, gradients=self.gradients)
            
        self.set_equation(reset_init_model=True)

        self.metamodel_loss = []
        
        print("----  Optimizing the metamodel  ----")
        
        for _ in self.tqdm_mode(range(num_iter)):
            
            batch_index = np.random.choice(list(range(self.X_new.shape[0])), size=batch_size)
            
            curr_func   = self.init_model.predict(self.X_init[batch_index, :])
            
            self.metamodel_loss.append(self.loss(self.Y_r[batch_index], curr_func))
            
            param_grads  = self.get_gradients(self.Y_r[batch_index], curr_func, batch_index)
            self.params  = self.params - learning_rate * param_grads
            
            coef_grads            = [self.loss_grad_coeff(self.Y_r[batch_index], curr_func, self.X_init[batch_index, k]) for k in range(self.X_init.shape[1])]
            self.init_model.coef_ = self.init_model.coef_ - learning_rate * np.array(coef_grads)
             
            self.set_equation()  
            
            self.exact_expression, self.approx_expression = self.symbolic_expression()
            
    
    def fit_two_layer(self, num_iter=10, batch_size=100, learning_rate=.01):
        
        print("---- Tuning the basis functions ----")
        
        # The inner G-functions are initialized by fitting each of them to the (min-max scaled) model output as a function
        # of its own feature, so that the inputs to the outer G-functions, z_i, start out (mostly) in [0, 1].
        
        d_          = self.X.shape[1]
        Y_scaled    = (self.Y_r - np.min(self.Y_r)) / (np.max(self.Y_r) - np.min(self.Y_r))
        
        for u in self.tqdm_mode(range(d_)):
            
            params_u  = tune_single_dim(lr=0.1, n_iter=500, x=self.X_new[:, u], y=Y_scaled, gradients=self.gradients)
            
            for v in range(self.num_outer):
                
                self.params[v * d_ + u, :] = params_u
        
        self.set_equation(reset_init_model=True)
        
        self.metamodel_loss = []
        
        print("----  Optimizing the metamodel  ----")
        
        # The inner, outer and output parameters have very different scales, so the gradient steps are taken with Adam 
        # (any variant of gradient descent can be used in Algorithm 1). A step that leads to non-finite values is undone 
        # and the step size is halved.
        
        beta_1      = 0.9 
        beta_2      = 0.999 
        eps_stable  = 1e-8 
        m           = 0
        v           = 0
        
        for _ in self.tqdm_mode(range(num_iter)):
            
            batch_index = np.random.choice(list(range(self.X_new.shape[0])), size=batch_size)
            
            curr_func   = self.init_model.predict(self.X_init[batch_index, :])
            
            self.metamodel_loss.append(self.loss(self.Y_r[batch_index], curr_func))
            
            grads_in, grads_out, grads_coef, grads_intercept = self.get_gradients_two_layer(self.Y_r[batch_index], curr_func, batch_index)
            
            loss_grad   = np.concatenate([grads_in.ravel(), grads_out.ravel(), grads_coef.ravel(), np.array(grads_intercept).ravel()])
            theta_      = self.get_two_layer_theta()
            
            m           = beta_1 * m + (1 - beta_1) * loss_grad
            v           = beta_2 * v + (1 - beta_2) * np.power(loss_grad, 2)
            
            m_hat       = m / (1 - np.power(beta_1, _ + 1))
            v_hat       = v / (1 - np.power(beta_2, _ + 1))
            
            self.set_two_layer_theta(theta_ - learning_rate * m_hat / (np.sqrt(v_hat) + eps_stable))
            
            self.set_equation()
            
            if not np.all(np.isfinite(self.X_init)):
                
                self.set_two_layer_theta(theta_)
                self.set_equation()
                
                learning_rate = learning_rate / 2
        
        self.exact_expression, self.approx_expression = self.symbolic_expression()
    
    
    def get_two_layer_theta(self):
        
        return np.concatenate([self.params.ravel(), self.params_out.ravel(), 
                               np.array(self.init_model.coef_).ravel(), np.array(self.init_model.intercept_).ravel()])
    
    
    def set_two_layer_theta(self, theta):
        
        pivot_                     = 0
        self.params                = theta[pivot_ : pivot_ + self.params.size].reshape(self.params.shape)
        pivot_                    += self.params.size
        self.params_out            = theta[pivot_ : pivot_ + self.params_out.size].reshape(self.params_out.shape)
        pivot_                    += self.params_out.size
        self.init_model.coef_      = theta[pivot_ : pivot_ + self.num_outer]
        self.init_model.intercept_ = float(theta[-1])
    
    
    def evaluate(self, X):
        
        if self.metamodel_type == "interaction":
            
            X_modified  = self.feature_expander.fit_transform(X)
            X_modified_ = compose_features(self.params, X_modified)
        
        else:
            
            X_modified_ = self.compose_two_layer(X)
        
        Y_pred_r    = self.init_model.predict(X_modified_)
        
        if self.mode == "classification":
            
            Y_pred  = 1 / (1 + np.exp(-1 * Y_pred_r))
        
        else:
            
            Y_pred  = Y_pred_r
        
        return Y_pred 
    
    
    def symbolic_expression(self):
        
        if self.metamodel_type == "two_layer":
            
            return self.symbolic_expression_two_layer()
    
        dims_ = []

        for u in range(self.num_basis):

            new_symb = self.X_names[u].split(" ")

            if len(new_symb) > 1:
    
                S1 = Symbol(new_symb[0].replace("x", "X"), real=True)
                S2 = Symbol(new_symb[1].replace("x", "X"), real=True)
        
                dims_.append(S1 * S2)
    
            else:
        
                S1 = Symbol(new_symb[0].replace("x", "X"), real=True)
    
                dims_.append(S1)
        
        self.dim_symbols = dims_
        
        sym_exact   = 0
        sym_approx  = 0
        x           = symbols('x')

        for v in range(self.num_basis):
    
            f_curr      = basis_expression(a=float(self.params[v,0]), 
                                           b=float(self.params[v,1]), 
                                           c=float(self.params[v,2]))
        
            sym_exact  += sympify(str(self.init_model.coef_[v] * re(f_curr.expression()))).subs(x, dims_[v])
            sym_approx += sympify(str(self.init_model.coef_[v] * re(f_curr.approx_expression()))).subs(x, dims_[v])    
        
        if self.mode == "classification":
        
            return 1/(1 + exp(-1*sym_exact)), 1/(1 + exp(-1*sym_approx))   
        
        else:
            
            return sym_exact, sym_approx
    
    
    def symbolic_expression_two_layer(self):
        
        d_               = self.X.shape[1]
        dims_            = [Symbol('X' + str(k), real=True) for k in range(d_)]
        
        self.dim_symbols = dims_
        
        sym_exact        = float(self.init_model.intercept_)
        sym_approx       = float(self.init_model.intercept_)
        x                = symbols('x')
        
        for v in range(self.num_outer):
            
            hidden_exact  = 0
            hidden_approx = 0
            
            for u in range(d_):
                
                f_in           = basis_expression(a=float(self.params[v * d_ + u, 0]),
                                                  b=float(self.params[v * d_ + u, 1]),
                                                  c=float(self.params[v * d_ + u, 2]))
                
                hidden_exact  += sympify(str(re(f_in.expression()))).subs(x, dims_[u])
                hidden_approx += sympify(str(re(f_in.approx_expression()))).subs(x, dims_[u])
            
            f_out       = basis_expression(a=float(self.params_out[v, 0]),
                                           b=float(self.params_out[v, 1]),
                                           c=float(self.params_out[v, 2]))
            
            sym_exact  += sympify(str(self.init_model.coef_[v] * re(f_out.expression()))).subs(x, hidden_exact / d_)
            sym_approx += sympify(str(self.init_model.coef_[v] * re(f_out.approx_expression()))).subs(x, hidden_approx / d_)
        
        if self.mode == "classification":
            
            return 1/(1 + exp(-1*sym_exact)), 1/(1 + exp(-1*sym_approx))
        
        else:
            
            return sym_exact, sym_approx
    
    
    def get_gradient_expression(self):
        
        diff_dims  = self.dim_symbols[:self.X.shape[1]]
        gradients_ = [diff(self.approx_expression, diff_dims[k]) for k in range(len(diff_dims))]

        diff_dims  = [str(diff_dims[k]) for k in range(len(diff_dims))]
        evaluator  = [lambdify(diff_dims, gradients_[k], modules=['math']) for k in range(len(gradients_))]
    
        return gradients_, diff_dims, evaluator
    

    def _gradient(self, gradient_expressions, diff_dims, evaluator, x_in):
    
        Dict_syms  = dict.fromkeys(diff_dims)

        for u in range(len(diff_dims)):

            Dict_syms[diff_dims[u]] = x_in[u]
         
        grad_out  = [np.abs(evaluator[k](**Dict_syms)) for k in range(len(evaluator))]
    
        
        return np.array(grad_out)    
    
    
    def get_instancewise_scores(self, X_in):
    
        gr_exp, diff_dims, evaluator = self.get_gradient_expression()
    
        gards_ = [self._gradient(gr_exp, diff_dims, evaluator, X_in[k, :]) for k in range(X_in.shape[0])]
    
        return gards_
    
        
