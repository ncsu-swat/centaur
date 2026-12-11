import numpy as np
import torch 
import tensorflow as tf
import jax
import jax.numpy as jnp

from utils.defaults import MAX_N_DIM, MAX_SZ_DIM, MAX_SZ_NUM, list_of_available_dtypes, list_of_string_values_jax, np_dtype
from z3 import *

# input tensor dtype index minus 6 must be non-negative, and the distance to 10 must be non-negative, so the dtype is floating or complex (Rule 25)

rule_25 = lambda s, v, n=False: (
    s.add(Not(And(v["arg1_dtype"] - 6 >= 0, 10 - v["arg1_dtype"] >= 0)) if n else
          And(v["arg1_dtype"] - 6 >= 0, 10 - v["arg1_dtype"] >= 0))
)

def rule_25_func(arg1, solver=None, neg=False):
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

        # Constraints for rule 25
        rule_25(solver, {'arg1_dtype': arg1_dtype})
        return solver.check() == sat

    # Fuzz input generation phase
    else:
        rule_25(solver, {'arg1_dtype': arg1['dtype']}, neg)
