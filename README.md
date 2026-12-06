# Symbolic Metamodeling
Code for our NeurIPS 2019 [paper](https://github.com/ahmedmalaa/Symbolic-Metamodeling/blob/master/related%20material/NeurIPS%202019.pdf) *"Demystifying Black-box Models with Symbolic Metamodels"*. 

If you use our code in your research, please cite:
```sh
@inproceedings{SM2019,
	author = {Ahmed M. Alaa, Mihaela van der Schaar},
	title = {Demystifying Black-box Models with Symbolic Metamodels},
	booktitle = {Neural Information Processing Systems},
	year = {2019}
}
```
![Logo](https://github.com/ahmedmalaa/Symbolic-Metamodeling/blob/master/images/FigB1.png)

## Minimal API for Metamodels

The `symbolic_metamodel` class in `pysymbolic.algorithms.symbolic_metamodeling` has two options:

```python
metamodel = symbolic_metamodel(model, X_train, metamodel_type='interaction', gradients='series')
```

- `metamodel_type='interaction'` is the default implementation for the meta-model parameterization as a weighted sum of Meijer G-functions of every feature and every pairwise interaction between features (r = 0 and an identity outer function in Eq. 3 of the paper). `metamodel_type='two_layer'` fits the 2-layer network of G-functions in Eqs. (3) and (5) of the paper (Figure 3), with `r + 1` outer functions (`r=1` by default).
- `gradients` sets how the gradients of the G-functions w.r.t. their parameters are computed: `'series'` (default for the interaction metamodel, closed-form derivatives of a truncated series expansion of the G-function), `'finite_difference'`, or `'complex_step'` (the formula in Eq. 6 of the paper; default for the two-layer metamodel).

The univariate fitter `get_symbolic_model` in `pysymbolic.algorithms.symbolic_expressions` has a `gradients` option as well: `'finite_difference'` (default, the original implementation, which lets scipy approximate the gradients) or `'complex_step'`.

The notebooks were run with Python 3.7, numpy 1.17.3, scipy 1.3.1, sympy 1.4, mpmath 1.1.0, scikit-learn 0.21.3, pandas 0.25.2, xgboost 0.90, tensorflow 1.14.0, Keras 2.2.4, shap 0.40.0 and gplearn 0.4.0.
