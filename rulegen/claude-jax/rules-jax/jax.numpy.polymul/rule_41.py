import numpy as np
import torch 
import tensorflow as tf
import jax
import jax.numpy as jnp

from utils.defaults import MAX_N_DIM, MAX_SZ_DIM, MAX_SZ_NUM, list_of_available_dtypes, list_of_string_values_jax, np_dtype
from z3 import *

# a2 has rank exactly 1, expressed with a bounded quantifier over the single valid axis index. Suppresses "convolve( (Rule 41)

rule_41 = lambda s, v, n=False: (
    s.add(Not(And([Implies(i < (0 + 1), v["arg1_ndim"] == i + 1) for i in range(6)])) if n else
          And([Implies(i < (0 + 1), v["arg1_ndim"] == i + 1) for i in range(6)]))
)

def rule_41_func(arg1, solver=None, neg=False):
    arg1 = next(iter(arg1.values()))

    # Invariant learning phase
    if not solver:
        if not isinstance(arg1, np.ndarray):
            return False

        # Variable declarations
        solver = Solver()
        arg1_ndim = Int('arg1_ndim')

        # Value assignments
        solver.add(arg1_ndim == arg1.ndim)

        # Constraints for rule 41
        rule_41(solver, {'arg1_ndim': arg1_ndim})
        return solver.check() == sat

    # Fuzz input generation phase
    else:
        rule_41(solver, {'arg1_ndim': arg1['ndim']}, neg)
