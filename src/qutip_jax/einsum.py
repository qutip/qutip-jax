import jax
import jax.numpy as jnp
from qutip.core.data import einsum
from qutip.core.data.convert import to as _to
from .jaxarray import JaxArray 


from functools import partial


@partial(jax.jit, static_argnums=(2, 3, 4))
def _einsum_jax_core(
    op0_arr, 
    rest_arrs, 
    subscripts, 
    tensor_shapes, 
    out_shape
):
    operands = (op0_arr,) + rest_arrs
    tensors = [jnp.reshape(arr, shape) for arr, shape in zip(operands, tensor_shapes)]
    result = jnp.einsum(subscripts, *tensors, optimize=True)
    return jnp.reshape(result, out_shape)


def einsum_jax(
        op0, /,
        *rest_operands,
        subscripts,
        tensor_shapes,
        out_shape=None
):
    """
    JAX / XLA specialization for einsum.
    """
    # Unwrap QuTiP JaxArrays into raw JAX arrays
    jax_op0 = _to(JaxArray, op0)._jxa
    rest_arrs = tuple(_to(JaxArray, op)._jxa for op in rest_operands)

    tensor_shapes = tuple(tuple(s) for s in tensor_shapes)
    if out_shape is not None:
        out_shape = tuple(out_shape)

    result_arr = _einsum_jax_core(
        jax_op0, rest_arrs, subscripts, tensor_shapes, out_shape
    )
    
    return JaxArray(result_arr)

einsum.add_specialisations([
    (JaxArray, JaxArray, einsum_jax),
])