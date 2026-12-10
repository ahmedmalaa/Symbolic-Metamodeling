# Symbolic Metamodeling
Code for our NeurIPS 2019 [paper](https://github.com/ahmedmalaa/Symbolic-Metamodeling/blob/master/related%20material/NeurIPS%202019.pdf) *"Demystifying Black-box Models with Symbolic Metamodels"*. 

![Logo](https://github.com/ahmedmalaa/Symbolic-Metamodeling/blob/master/images/FigB1.png)

A symbolic metamodel is a surrogate model of a trained ML model expressed through a succinct symbolic expression parameterized using Meijer G-functions — a class of complex-valued contour integrals that depend on real-valued parameters, and whose solutions reduce to familiar algebraic, analytic and closed-form functions for different parameter settings. This parameterization enables efficient optimization of metamodels via gradient descent, and allows discovering the functional forms learned by a model with minimal a priori assumptions. 

Check out this recent exciting paper on [Kolmogorov-Arnold Networks](https://arxiv.org/abs/2404.19756). It also proposed a similar approach for learning interpretable networks by learning activation functions instead of fixed activations and learnable weights! 

If you use our code in your research, please cite:
```sh
@inproceedings{SM2019,
	author = {Ahmed M. Alaa, Mihaela van der Schaar},
	title = {Demystifying Black-box Models with Symbolic Metamodels},
	booktitle = {Neural Information Processing Systems},
	year = {2019}
}
```
We implemented metamodels in the `pysymbolic` library. Detailed API is provided [here](https://github.com/ahmedmalaa/Symbolic-Metamodeling/blob/master/API.md).

## Minimal API for Metamodels

The `symbolic_metamodel` class in `pysymbolic.algorithms.symbolic_metamodeling` has two options:

```python
metamodel = symbolic_metamodel(model, X_train, metamodel_type='interaction', gradients='series')
```

- `metamodel_type='interaction'` is the default implementation for the meta-model parameterization as a weighted sum of Meijer G-functions of every feature and every pairwise interaction between features (r = 0 and an identity outer function in Eq. 3 of the paper). `metamodel_type='two_layer'` fits the 2-layer network of G-functions in Eqs. (3) and (5) of the paper (Figure 3), with `r + 1` outer functions (`r=1` by default).
- `gradients` sets how the gradients of the G-functions w.r.t. their parameters are computed: `'series'` (default for the interaction metamodel, closed-form derivatives of a truncated series expansion of the G-function), `'finite_difference'`, or `'complex_step'` (the formula in Eq. 6 of the paper; default for the two-layer metamodel).

The univariate fitter `get_symbolic_model` in `pysymbolic.algorithms.symbolic_expressions` has a `gradients` option as well: `'finite_difference'` (default implementation which lets scipy approximate the gradients) or `'complex_step'` (analytic equation provided in the paper).
