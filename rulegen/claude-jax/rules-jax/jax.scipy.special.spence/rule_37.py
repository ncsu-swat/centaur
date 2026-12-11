import numpy as np
import torch 
import tensorflow as tf
import jax
import jax.numpy as jnp

from utils.defaults import MAX_N_DIM, MAX_SZ_DIM, MAX_SZ_NUM, list_of_available_dtypes, list_of_string_values_jax, np_dtype
from z3 import *

# dtype differs from every index in 0–6 and in 9–12, leaving float32 or float64 (Rule 37)

rule_37 = lambda s, v, n=False: (
    s.add(Not(And((And([Implies(i < (6 + 1), v["arg1_dtype"] != i) for i in range(6)])), (And([Implies(j < (12 + 1), v["arg1_dtype"] != j) for j in range(6)])))) if n else
          And((And([Implies(i < (6 + 1), v["arg1_dtype"] != i) for i in range(6)])), (And([Implies(j < (12 + 1), v["arg1_dtype"] != j) for j in range(6)]))))
)

def rule_37_func(arg1, solver=None, neg=False):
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

        # Constraints for rule 37
        rule_37(solver, {'arg1_dtype': arg1_dtype})
        return solver.check() == sat

    # Fuzz input generation phase
    else:
        rule_37(solver, {'arg1_dtype': arg1['dtype']}, neg)
