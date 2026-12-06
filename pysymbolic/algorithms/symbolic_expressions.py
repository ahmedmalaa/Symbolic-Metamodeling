# Copyright (c) 2019, Ahmed M. Alaa
# Licensed under the BSD 3-clause license (see LICENSE.txt)

from __future__ import absolute_import, division, print_function

import sys, os, time
import numpy as np
import pandas as pd
import scipy as sc
import itertools

from mpmath import *
from sympy import *

from scipy.optimize import minimize

import warnings
warnings.filterwarnings("ignore")
if not sys.warnoptions:
    warnings.simplefilter("ignore")

from pysymbolic.models.special_functions import MeijerG
from pysymbolic.utilities.performance import compute_Rsquared

#from sympy.printing.theanocode import theano_function
from sympy.utilities.autowrap import ufuncify

from gplearn.genetic import SymbolicRegressor


def load_hyperparameter_config():

    hyperparameter_space = {
                        'hyper_1': (np.array([1.0,1.0]), [1,0,0,1]),
                        'hyper_2': (np.array([0.0,0.0,1.0,0.0,1.0]), [1,2,2,2]),
                        'hyper_3': (np.array([2.0,2.0,2.0,1.0,1.0]), [0,1,3,1]),
                        'hyper_4': (np.array([0.0,0.0,20.0]), [1,0,0,2])
                        }

    return hyperparameter_space                    


def Optimize(Loss, theta_0, Loss_grad=None):

    # Loss_grad=None: the gradients are approximated by scipy with finite differences (original implementation)
    
    opt       = minimize(Loss, theta_0, jac=Loss_grad, method='CG', options={'xtol': 1e-8, 'disp': True})
    Loss_     = opt.fun
    theta_opt = opt.x
    
    return theta_opt, Loss_ 


def MeijerG_complex_values(theta, G_order, X, midpoint=0.5):

    """
    Values of the (Taylor approximated) MeijerG function evaluated by MeijerG.evaluate, in complex arithmetic
    """
    
    G       = MeijerG(theta=list(theta), order=G_order)
    coeffs_ = taylor(G.math_expr, midpoint, G.approximation_order, chop=False)
    coeffs_ = np.array([complex(coeffs_[k]) for k in range(len(coeffs_))])
    
    return np.polyval(coeffs_[::-1], X - midpoint)


def symbolic_modeling(f, G_order, theta_0, npoints, xrange, gradients="finite_difference"):
    X         = np.linspace(xrange[0], xrange[1], npoints)

    def Loss(theta):
        
        G     = MeijerG(theta=theta, order=G_order)
        loss_ = np.mean((f(X) - G.evaluate(X))**2)
        print("Expression:", G.expression())
        print("Loss:", loss_)
        
        return loss_
    
    def Loss_grad(theta):
        
        # complex-step formula (Eq. 6 in the paper) applied to the loss: dLoss/dtheta_k = Im[Loss(theta + i h e_k)] / h
        
        h_     = 1e-20
        grads_ = []
        
        for k in range(len(theta)):
            
            theta_h = np.array(theta, dtype=complex) + 1j * h_ * np.eye(len(theta))[k]
            
            grads_.append(np.imag(np.mean((f(X) - MeijerG_complex_values(theta_h, G_order, X))**2)) / h_)
        
        return np.array(grads_)
    
    if gradients == "finite_difference":
        
        theta_opt, Loss_ = Optimize(Loss, theta_0)
    
    elif gradients == "complex_step":
        
        theta_opt, Loss_ = Optimize(Loss, theta_0, Loss_grad=Loss_grad)
    
    else:
        
        raise ValueError("gradients should be 'finite_difference' or 'complex_step'")
    
    symbolic_model   = MeijerG(theta=theta_opt, order=G_order)

    return symbolic_model, Loss_ 

def get_symbolic_model(f, npoints, xrange, gradients="finite_difference"):

    hyperparameter_space = load_hyperparameter_config() 
    loss_threshold       = 10e-5

    symbol_exprs         = []
    losses_              = [] 

    for k in range(len(hyperparameter_space)):

        symbolic_model, Loss_ = symbolic_modeling(f, hyperparameter_space['hyper_'+str(k+1)][1], 
                                                  hyperparameter_space['hyper_'+str(k+1)][0], npoints, xrange, gradients=gradients)

        symbol_exprs.append(symbolic_model)
        losses_.append(Loss_)

        if losses_[-1] <= loss_threshold:
            break 

    best_model = np.argmin(np.array(losses_))

    X          = np.linspace(xrange[0], xrange[1], npoints).reshape((-1,1))
    
    Y_true     = f(X).reshape((-1,1))
    Y_est      = symbol_exprs[best_model].evaluate(X).reshape((-1,1))

    R2_perf    = compute_Rsquared(Y_true, Y_est)
    
    return symbol_exprs[best_model], R2_perf    


def symbolic_regressor(f, npoints, xrange):

    X  = np.linspace(xrange[0], xrange[1], npoints).reshape((-1,1))
    y  = f(X)

    est_gp = SymbolicRegressor(population_size=5000,
                               generations=20, stopping_criteria=0.01,
                               p_crossover=0.7, p_subtree_mutation=0.1,
                               p_hoist_mutation=0.05, p_point_mutation=0.1,
                               max_samples=0.9, verbose=1,
                               parsimony_coefficient=0.01, random_state=0)

    est_gp.fit(X, y)

    sym_expr = str(est_gp._program)

    converter = {
        'sub': lambda x, y : x - y,
        'div': lambda x, y : x/y,
        'mul': lambda x, y : x*y,
        'add': lambda x, y : x + y,
        'neg': lambda x    : -x,
        'pow': lambda x, y : x**y
    }

    x, X0   = symbols('x X0')
    sym_reg = simplify(sympify(sym_expr, locals=converter))
    sym_reg = sym_reg.subs(X0,x)

    Y_true  = y.reshape((-1,1))
    Y_est   = np.array([sympify(str(sym_reg)).subs(x,X[k]) for k in range(len(X))]).reshape((-1,1))

    R2_perf = compute_Rsquared(Y_true, Y_est)

    return sym_reg, R2_perf

