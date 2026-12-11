import numpy as np
import torch 
import tensorflow as tf
import jax
import jax.numpy as jnp

from utils.defaults import MAX_N_DIM, MAX_SZ_DIM, MAX_SZ_NUM, list_of_available_dtypes, list_of_string_values_jax, np_dtype
from z3 import *

# every divisor of n that is at least 2 must be even, so n has no odd prime factor and is a power of 2 (Rule 9)

rule_9 = lambda s, v, n=False: (
    s.add(Not(And(v["arg1_value"] >= 1, (And([Implies(k < (v["arg1_value"] + 1), If(v["arg1_value"] % k == 0, k % 2 == 0, True)) for k in range(6)])))) if n else
          And(v["arg1_value"] >= 1, (And([Implies(k < (v["arg1_value"] + 1), If(v["arg1_value"] % k == 0, k % 2 == 0, True)) for k in range(6)]))))
)

def rule_9_func(arg1, solver=None, neg=False):
    arg1 = next(iter(arg1.values()))

    # Invariant learning phase
    if not solver:
        if not (isinstance(arg1, (int, np.integer)) and not isinstance(arg1, bool)):
            return False

        # Variable declarations
        solver = Solver()
        arg1_value = Int('arg1_value')

        # Value assignments
        solver.add(arg1_value == int(arg1))

        # Constraints for rule 9
        rule_9(solver, {'arg1_value': arg1_value})
        return solver.check() == sat

    # Fuzz input generation phase
    else:
        rule_9(solver, {'arg1_value': arg1['value']}, neg)
