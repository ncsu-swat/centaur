import numpy as np
import torch 
import tensorflow as tf
import jax
import jax.numpy as jnp

from utils.defaults import MAX_N_DIM, MAX_SZ_DIM, MAX_SZ_NUM, list_of_available_dtypes, list_of_string_values_jax, np_dtype
from z3 import *

# if a tuple names as many dimensions as the array has axes, every axis of the array must have size 1 (Rule 33)

rule_33 = lambda s, v, n=False: (
    s.add(Not(If(And(v["arg2_length"] == v["arg1_ndim"], v["arg1_ndim"] > 0), (And([Implies(k < (v["arg1_ndim"] - 1 + 1), Select(v["arg1_shape"], k) == 1) for k in range(6)])), True)) if n else
          If(And(v["arg2_length"] == v["arg1_ndim"], v["arg1_ndim"] > 0), (And([Implies(k < (v["arg1_ndim"] - 1 + 1), Select(v["arg1_shape"], k) == 1) for k in range(6)])), True))
)

def rule_33_func(arg1, arg2, solver=None, neg=False):
    arg1 = next(iter(arg1.values()))
    arg2 = next(iter(arg2.values()))

    # Invariant learning phase
    if not solver:
        if not isinstance(arg1, np.ndarray):
            return False
        if not (isinstance(arg2, tuple) and all((isinstance(e, (int, np.integer)) and not isinstance(e, bool)) for e in arg2)):
            return False

        # Variable declarations
        solver = Solver()
        arg1_ndim = Int('arg1_ndim')
        arg1_shape = Array('arg1_shape', IntSort(), IntSort())
        arg2_length = Int('arg2_length')

        # Value assignments
        solver.add(arg1_ndim == arg1.ndim)
        for i in range(arg1.ndim):
            arg1_shape = Store(arg1_shape, i, arg1.shape[i])
        solver.add(arg2_length == len(arg2))

        # Constraints for rule 33
        rule_33(solver, {'arg1_shape': arg1_shape, 'arg1_ndim': arg1_ndim, 'arg2_length': arg2_length})
        return solver.check() == sat

    # Fuzz input generation phase
    else:
        rule_33(solver, {'arg1_shape': arg1['shape'], 'arg1_ndim': arg1['ndim'], 'arg2_length': arg2['length']}, neg)
