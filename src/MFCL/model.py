import flax.linen as nn
from typing import Sequence, Any, Tuple, Dict
PyTree = Any
import jax.numpy as jnp
import jax 

class MLP(nn.Module):
    layers: Sequence[int]
    output_dim: int
    activation: nn.activation = nn.activation.selu


    @nn.compact
    def __call__(self, x:jnp.ndarray) -> jnp.ndarray:
        init_ = nn.initializers.xavier_uniform()
        for i, fs in enumerate(self.layers):
            x = nn.Dense(fs, 
                         name=f"layer_{i}",
                         kernel_init=init_,
                         dtype=jnp.float32)(x)
            x = self.activation(x)
        x = nn.Dense(self.output_dim)(x)
        return x


class DeepONet_MLP(nn.Module):
    branch_layers: Sequence[int]
    trunk_layers: Sequence[int]
    activation: nn.activation = nn.activation.selu
    output_dim: int = 1


    @nn.compact
    def __call__(self, 
                 branch_x:jnp.ndarray, 
                 trunk_x:jnp.ndarray) -> jnp.ndarray:

        dtype_config = jnp.float32
        init = nn.initializers.xavier_uniform()
        activation = self.activation
       
        # Branch: 
        for i, fs in enumerate(self.branch_layers):
            branch_x = nn.Dense(fs, 
                                name=f"branch_{i}",
                                kernel_init=init,
                                dtype=dtype_config)(branch_x)
            branch_x = activation(branch_x) # (ts, l)

        # Trunk network
        for i, fs in enumerate(self.trunk_layers):
            trunk_x = nn.Dense(fs, 
                                name=f"trunk_{i}",
                                kernel_init=init,
                                dtype=dtype_config)(trunk_x)
            trunk_x = activation(trunk_x) # (ts, l)
        
        result = jnp.einsum('ip, np -> in', 
                            branch_x, trunk_x)

        # Add bias
        bias = self.param('output_bias', 
                          nn.initializers.zeros,
                          (self.output_dim,))
        result += bias

        return result
