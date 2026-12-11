import numpy as np
import torch 
import tensorflow as tf
import jax
import jax.numpy as jnp

from utils.defaults import MAX_N_DIM, MAX_SZ_DIM, MAX_SZ_NUM, list_of_available_dtypes, list_of_string_values_jax, np_dtype
from z3 import *

# sorter dtype must not be a floating-point type, stated via an existence check on allowed codes (Rule 53)

rule_53 = lambda s, v, n=False: (
    s.add(Not(Or([And(k < (5 + 1), v["arg1_dtype"] == k) for k in range(6)])) if n else
          Or([And(k < (5 + 1), v["arg1_dtype"] == k) for k in range(6)]))
)

def rule_53_func(arg1, solver=None, neg=False):
    arg1 = next(iter(arg1.values()))

    # Invariant learning phase
    if not solver:
        if not isinstance(arg1, np.ndarray):
            return False

        # Variable declarations
        solver = Solver()
        arg1_dtype = Int('arg1_dtype')

        # Value assignments
        solver.add(arg1_dtype == list_of_available_dtypes.index(arg1.dtype))

        # Constraints for rule 53
        rule_53(solver, {'arg1_dtype': arg1_dtype})
        return solver.check() == sat

    # Fuzz input generation phase
    else:
        rule_53(solver, {'arg1_dtype': arg1['dtype']}, neg)
