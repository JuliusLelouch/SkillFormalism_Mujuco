"""Ensure unavailable trust-region wrappers fail explicitly, without BoTorch."""

import pytest

from adaptive_peg_in_hole.optimizers.modern import SCBOOptimizer, TuRBOOptimizer


@pytest.mark.parametrize("optimizer", [TuRBOOptimizer, SCBOOptimizer])
def test_unimplemented_optimizers_are_not_misrepresented(optimizer):
    with pytest.raises(NotImplementedError, match="not implemented") as error:
        optimizer(dimension=2, budget=3, seed=7)
    assert "installing torch and botorch will not enable it" in str(error.value)