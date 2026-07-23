import flax.linen as nn
from typing import Sequence, Any, Tuple, Dict
PyTree = Any
import jax.numpy as jnp
import jax 

class MLP(nn.Module):
    hidden_dim: int
    output_dim: int

    @nn.compact
    def __call__(self, x):
        x = nn.Dense(self.hidden_dim)(x)
        x = nn.tanh(x)
        x = nn.Dense(self.hidden_dim)(x)
        x = nn.tanh(x)
        x = nn.Dense(self.output_dim)(x)
        return x


class DeepONet_MLP(nn.Module):
    branch_layers: Sequence[int]
    trunk_layers: Sequence[int]
    #activation = jnp.sin
    output_dim: int = 1

    @nn.compact
    def __call__(self, branch_x, trunk_x):

        dtype_config = jnp.float32
        init = nn.initializers.xavier_uniform()
        activation = nn.activation.selu
       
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
        
        result = jnp.einsum('ip, np -> in', branch_x, trunk_x)

        # Add bias
        bias = self.param('output_bias', 
                          nn.initializers.zeros,
                          (self.output_dim,))
        result += bias

        return result
