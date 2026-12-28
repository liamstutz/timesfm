"""Version-pinned diagnostic: count 1-D JAX slices during a warmed XReg fit."""
from argparse import ArgumentParser
from unittest.mock import patch

import jax.numpy as jnp
import numpy as np
from timesfm.utils.xreg_lib import BatchedInContextXRegLinear


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--expect", type=int, default=0)
    args = parser.parse_args()
    batch = 16
    train = [np.arange(128, dtype=np.float32) + i for i in range(batch)]
    test = [np.arange(24, dtype=np.float32) + 128 + i for i in range(batch)]
    model = BatchedInContextXRegLinear(
        targets=[x * 2 + 3 for x in train],
        train_lens=[128] * batch,
        test_lens=[24] * batch,
        train_dynamic_numerical_covariates={"x": train},
        test_dynamic_numerical_covariates={"x": test},
    )
    # Warm JAX before counting. This intentionally instruments the concrete
    # array implementation in JAX 0.7.2; the library unit tests do not rely on it.
    model.fit(debug_info=True, force_on_cpu=True, ridge=0.1)
    array_type = type(jnp.asarray([0.0]))
    original = array_type.__getitem__
    slices = []

    def counted_getitem(self, key):
        if self.ndim == 1 and isinstance(key, slice):
            slices.append(key)
        return original(self, key)

    with patch.object(array_type, "__getitem__", counted_getitem):
        result = model.fit(debug_info=True, force_on_cpu=True, ridge=0.1)
    assert len(result[0]) == len(result[1]) == batch
    print(f"1-D JAX slices: {len(slices)}; expected: {args.expect}")
    assert len(slices) == args.expect


if __name__ == "__main__":
    main()
