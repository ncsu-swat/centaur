import numpy as np
import torch 
import tensorflow as tf
import jax
import jax.numpy as jnp

from utils.defaults import MAX_N_DIM, MAX_SZ_DIM, MAX_SZ_NUM, list_of_available_dtypes, list_of_string_values_jax, np_dtype
from z3 import *

# a single tensor is unstacked along axis 0, so its slices must also have at least 1 dimension, which means the tensor needs at least 2 dimensions. This keeps the unstacked arrays from being 0-dimensional and keeps their ranks equal. (Rule 19)

rule_19 = lambda s, v, n=False: (
    s.add(Not(And(v["arg1_ndim"] >= 2, Select(v["arg1_shape"], 0) >= 1)) if n else
          And(v["arg1_ndim"] >= 2, Select(v["arg1_shape"], 0) >= 1))
)

def rule_19_func(arg1, solver=None, neg=False):
    arg1 = next(iter(arg1.values()))

    # Invariant learning phase
    if not solver:
        if not isinstance(arg1, np.ndarray):
            return False

        # Variable declarations
        solver = Solver()
        arg1_ndim = Int('arg1_ndim')
        arg1_shape = Array('arg1_shape', IntSort(), IntSort())

        # Value assignments
        solver.add(arg1_ndim == arg1.ndim)
        for i in range(arg1.ndim):
            arg1_shape = Store(arg1_shape, i, arg1.shape[i])

        # Constraints for rule 19
        rule_19(solver, {'arg1_shape': arg1_shape, 'arg1_ndim': arg1_ndim})
        return solver.check() == sat

    # Fuzz input generation phase
    else:
        rule_19(solver, {'arg1_shape': arg1['shape'], 'arg1_ndim': arg1['ndim']}, neg)
