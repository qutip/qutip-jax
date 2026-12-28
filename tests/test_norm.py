import jax
import qutip
import qutip.testing.stat_mixin as testing_norm
import qutip_jax
import pytest
import numbers

class TestOneNorm(testing_norm.TestOneNorm):
    specialisations = [
        pytest.param(
            qutip_jax.norm.one_jaxarray,
            qutip_jax.JaxArray,
            object,
        )
    ]


class TestFrobeniusNorm(testing_norm.TestFrobeniusNorm):
    specialisations = [
        pytest.param(
            qutip_jax.norm.frobenius_jaxarray,
            qutip_jax.JaxArray,
            object,
        )
    ]


class TestMaxNorm(testing_norm.TestMaxNorm):
    specialisations = [
        pytest.param(
            qutip_jax.norm.max_jaxarray,
            qutip_jax.JaxArray,
            object,
        )
    ]


class TestL2Norm(testing_norm.TestL2Norm):
    specialisations = [
        pytest.param(
            qutip_jax.norm.l2_jaxarray,
            qutip_jax.JaxArray,
            object,
        )
    ]


class TestTraceNorm(testing_norm.TestTraceNorm):
    specialisations = [
        pytest.param(
            qutip_jax.norm.trace_jaxarray,
            qutip_jax.JaxArray,
            object,
        )
    ]


def test_trace_norm_grad():
    """The gradient of the trace norm, also through ``Qobj.unit``."""
    projector = qutip.fock_dm(2, 0).to("jax")
    identity = qutip.qeye(2).to("jax")

    def norm(noise):
        return (projector + noise * identity).norm()

    def population(noise):
        state = (projector + noise * identity).unit()
        return qutip.expect(projector, state).real

    # norm = 1 + 2 * noise, population = (1 + noise) / (1 + 2 * noise)
    assert jax.grad(norm)(0.2) == pytest.approx(2)
    assert jax.grad(population)(0.2) == pytest.approx(-1 / 1.4**2)
