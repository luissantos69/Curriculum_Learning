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
                         kernel_init=init_)(x)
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


class MIONET(nn.Module):
    branches: Sequence[int]
    trunk_layers: Sequence[int]
    output_dim: int = 1
    activation: callable = nn.activation.tanh

    @nn.compact
    def __call__(self, branch_inp: jnp.ndarray, trunk_x: jnp.ndarray) -> jnp.ndarray:

        dtype_config = jnp.float32
        init = nn.initializers.xavier_uniform()
        activation = self.activation
        # Get x_data 
        x1 = branch_inp[:, :-1]
        x2 = branch_inp[:, -1:]
        branch_inp = (x1, x2)

        # loop through all branch networks:
        branch_out = []
        for n, branch_layers in enumerate(self.branches):
        # Branch stress: 
            sbranch_x = branch_inp[n]
            for i, fs in enumerate(branch_layers):
                sbranch_x = nn.Dense(fs, 
                                    name=f"{n}_branch_{i}",
                                    kernel_init=init,
                                    dtype=dtype_config)(sbranch_x)
                sbranch_x = activation(sbranch_x) # (ts, l)
            branch_out.append(sbranch_x)
        

        # Transform list with outputs to multiple array and multiply them 
        branch_x = jnp.stack(branch_out, axis=-1)  # (ts, n_branches, l)
        branch_x = jnp.prod(branch_x, axis=-1, keepdims=True) #.reshape(branch_x.shape[0], branch_x.shape[1], 1)  # (ts,
        if len(branch_x.shape) == 3:
            branch_x = jnp.squeeze(branch_x, axis=-1)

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