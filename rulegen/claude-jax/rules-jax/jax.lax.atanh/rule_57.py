import numpy as np
import torch 
import tensorflow as tf
import jax
import jax.numpy as jnp

from utils.defaults import MAX_N_DIM, MAX_SZ_DIM, MAX_SZ_NUM, list_of_available_dtypes, list_of_string_values_jax, np_dtype
from z3 import *

# tensor must have rank at most 3 and all values bounded away from the poles (Rule 57)

rule_57 = lambda s, v, n=False: (
    s.add(Not(And(And(v["arg1_ndim"] <= 3, Select(v["arg1_range"], 0) >= -0.95), Select(v["arg1_range"], 1) <= 0.95)) if n else
          And(And(v["arg1_ndim"] <= 3, Select(v["arg1_range"], 0) >= -0.95), Select(v["arg1_range"], 1) <= 0.95))
)

def rule_57_func(arg1, solver=None, neg=False):
    arg1 = next(iter(arg1.values()))

    # Invariant learning phase
    if not solver:
        if not isinstance(arg1, np.ndarray):
            return False

        # Variable declarations
        solver = Solver()
        arg1_ndim = Int('arg1_ndim')
        arg1_range = Array('arg1_range', IntSort(), IntSort())

        # Value assignments
        solver.add(arg1_ndim == arg1.ndim)
        arg1_range = Store(arg1_range, 0, int(np.min(arg1)))
        arg1_range = Store(arg1_range, 1, int(np.max(arg1)))

        # Constraints for rule 57
        rule_57(solver, {'arg1_range': arg1_range, 'arg1_ndim': arg1_ndim})
        return solver.check() == sat

    # Fuzz input generation phase
    else:
        rule_57(solver, {'arg1_range': arg1['range'], 'arg1_ndim': arg1['ndim']}, neg)
