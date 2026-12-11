import numpy as np
import torch 
import tensorflow as tf
import jax
import jax.numpy as jnp

from utils.defaults import MAX_N_DIM, MAX_SZ_DIM, MAX_SZ_NUM, list_of_available_dtypes, list_of_string_values_jax, np_dtype
from z3 import *

# dtype is a float16-or-wider-free integer dtype: some index in [1, 5] is equal to the dtype index, and the tensor is not empty along its last dimension, if it has one (Rule 54)

rule_54 = lambda s, v, n=False: (
    s.add(Not(And((Or([And(i < (5 + 1), v["arg1_dtype"] == i + 0) for i in range(6)])), (Or(v["arg1_ndim"] == 0, Select(v["arg1_shape"], v["arg1_ndim"] - 1) > 0)))) if n else
          And((Or([And(i < (5 + 1), v["arg1_dtype"] == i + 0) for i in range(6)])), (Or(v["arg1_ndim"] == 0, Select(v["arg1_shape"], v["arg1_ndim"] - 1) > 0))))
)

def rule_54_func(arg1, solver=None, neg=False):
    arg1 = next(iter(arg1.values()))

    # Invariant learning phase
    if not solver:
        if not isinstance(arg1, np.ndarray):
            return False

        # Variable declarations
        solver = Solver()
        arg1_ndim = Int('arg1_ndim')
        arg1_shape = Array('arg1_shape', IntSort(), IntSort())
        arg1_dtype = Int('arg1_dtype')

        # Value assignments
        solver.add(arg1_ndim == arg1.ndim)
        for i in range(arg1.ndim):
            arg1_shape = Store(arg1_shape, i, arg1.shape[i])
        solver.add(arg1_dtype == list_of_available_dtypes.index(arg1.dtype))

        # Constraints for rule 54
        rule_54(solver, {'arg1_ndim': arg1_ndim, 'arg1_shape': arg1_shape, 'arg1_dtype': arg1_dtype})
        return solver.check() == sat

    # Fuzz input generation phase
    else:
        rule_54(solver, {'arg1_ndim': arg1['ndim'], 'arg1_shape': arg1['shape'], 'arg1_dtype': arg1['dtype']}, neg)
