import jax
import jax.numpy as jnp
import flax.linen as nn
import numpy as np
from flax.linen.initializers import constant, orthogonal

from models.alt_activations import get_activation


class MLP(nn.Module):
    hidden_size: int
    num_layers: int
    out_dim: int
    activation: str
    final_activation: bool = False
    final_activation_name: str = ""

    @nn.compact
    def __call__(self, x):
        act = get_activation(self.activation)
        if self.num_layers < 1:
            raise ValueError("MLP num_layers must be at least one.")

        # Project once, then retain the previous depth convention by consuming
        # each subsequent pair of layers as a pre-normalized residual branch.
        # Keeping the second projection linear is the standard residual form:
        # the branch remains nonlinear, while its output is not gated before
        # being added to the identity path.
        x = nn.Dense(self.hidden_size, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(x)
        x = act(x)
        remaining_layers = self.num_layers - 1
        for _ in range(remaining_layers // 2):
            residual = x
            branch = nn.LayerNorm(use_bias=False, use_scale=False)(x)
            branch = nn.Dense(self.hidden_size, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(branch)
            branch = act(branch)
            branch = nn.Dense(self.hidden_size, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(branch)
            x = residual + branch

        # Even hidden-layer counts leave one non-residual layer after pairing.
        if remaining_layers % 2:
            x = nn.Dense(self.hidden_size, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(x)
            x = act(x)
        x = nn.Dense(self.out_dim)(x)
        if self.final_activation:
            final_act = get_activation(self.final_activation_name) if self.final_activation_name else act
            x = final_act(x)
        return x


class CALOREncoder(nn.Module):
    """Deterministically encode observations into CALOR's reconstruction space."""

    layer_size: int
    num_layers: int
    activation: str
    latent_size: int
    latent_activation: str = ""

    @nn.compact
    def __call__(self, obs: jnp.ndarray) -> jnp.ndarray:
        mlp = MLP(
            self.layer_size,
            self.num_layers,
            self.latent_size,
            self.activation,
            final_activation=bool(self.latent_activation),
            final_activation_name=self.latent_activation,
        )
        with jax.named_scope("calor_encoder_forward"):
            return mlp(obs)


class CALORDecoder(nn.Module):
    """Decode one latent vector back into the complete observation."""

    layer_size: int
    num_layers: int
    output_dim: int
    activation: str

    @nn.compact
    def __call__(self, latent: jnp.ndarray) -> jnp.ndarray:
        mlp = MLP(self.layer_size, self.num_layers, self.output_dim, self.activation, final_activation=False)
        with jax.named_scope("calor_decoder_forward"):
            return mlp(latent)


class CALORConvEncoder(nn.Module):
    """Encode a flattened symbolic observation while preserving map geometry.

    Craftax stores the map first, flattened from ``[height, width, tile_in]``,
    followed by inventory/player scalars.  The two portions are encoded by
    separate spatial and scalar branches before being fused into the latent.
    """

    grid_h: int
    grid_w: int
    tile_in: int
    latent_size: int
    activation: str
    latent_activation: str = ""

    @nn.compact
    def __call__(self, obs: jnp.ndarray) -> jnp.ndarray:
        act = get_activation(self.activation)
        conv_act = nn.leaky_relu
        grid_size = self.grid_h * self.grid_w * self.tile_in
        if obs.shape[-1] < grid_size:
            raise ValueError(
                f"Observation has {obs.shape[-1]} features, but the configured "
                f"CALOR grid requires {grid_size}."
            )

        batch_shape = obs.shape[:-1]
        grid = obs[..., :grid_size].reshape(*batch_shape, self.grid_h, self.grid_w, self.tile_in)
        rest = obs[..., grid_size:]

        with jax.named_scope("calor_conv_encoder_forward"):
            # Keep the tiny 7x9 map at full resolution.  Strided convolutions
            # made isolated one-tile features pass through two spatial
            # bottlenecks before reaching the latent.  The final narrow
            # feature map limits the size of the fusion MLP without discarding
            # spatial locations.
            grid = conv_act(nn.Conv(32, (3, 3), padding="SAME")(grid))
            grid = conv_act(nn.Conv(48, (3, 3), padding="SAME")(grid))
            grid = conv_act(nn.Conv(64, (3, 3), padding="SAME")(grid))
            grid = conv_act(nn.Conv(48, (3, 3), padding="SAME")(grid))
            grid = conv_act(nn.Conv(32, (3, 3), padding="SAME")(grid))
            grid = grid.reshape(*batch_shape, -1)

            rest = act(nn.Dense(32)(rest))
            rest = act(nn.Dense(32)(rest))
            combined = jnp.concatenate((grid, rest), axis=-1)
            return MLP(
                hidden_size=512,
                num_layers=2,
                out_dim=self.latent_size,
                activation=self.activation,
                final_activation=bool(self.latent_activation),
                final_activation_name=self.latent_activation,
            )(combined)


class CALORConvDecoder(nn.Module):
    """Mirror :class:`CALORConvEncoder` and reconstruct map plus scalars."""

    grid_h: int
    grid_w: int
    tile_in: int
    output_dim: int
    activation: str

    @nn.compact
    def __call__(self, latent: jnp.ndarray) -> jnp.ndarray:
        conv_act = nn.leaky_relu
        grid_size = self.grid_h * self.grid_w * self.tile_in
        rest_size = self.output_dim - grid_size
        if rest_size < 0:
            raise ValueError(
                f"Decoder output has {self.output_dim} features, but the configured "
                f"CALOR grid requires {grid_size}."
            )

        batch_shape = latent.shape[:-1]
        with jax.named_scope("calor_conv_decoder_forward"):
            # Decode directly at full map resolution.  As in the encoder, a
            # narrow spatial feature map keeps the dense projection compact
            # while avoiding any stride-induced loss of one-tile details.
            grid = MLP(
                hidden_size=512,
                num_layers=2,
                out_dim=self.grid_h * self.grid_w * 32,
                activation=self.activation,
                final_activation=False,
            )(latent)
            grid = grid.reshape(*batch_shape, self.grid_h, self.grid_w, 32)
            grid = conv_act(nn.Conv(64, (3, 3), padding="SAME")(grid))
            grid = conv_act(nn.Conv(48, (3, 3), padding="SAME")(grid))
            grid = conv_act(nn.Conv(32, (3, 3), padding="SAME")(grid))
            # Keep the last spatial projection linear so the output layer can
            # always send a gradient back, even if every feature is negative.
            grid = nn.Conv(self.tile_in, (3, 3), padding="SAME")(grid)
            grid = grid.reshape(*batch_shape, grid_size)

            rest = MLP(
                hidden_size=32,
                num_layers=2,
                out_dim=rest_size,
                activation=self.activation,
                final_activation=False,
            )(latent)
            return jnp.concatenate((grid, rest), axis=-1)


class CALORPredictor(nn.Module):
    """Map an encoder code to the unconstrained scalar underlying ``x``."""

    layer_size: int
    num_layers: int
    activation: str

    @nn.compact
    def __call__(self, latent: jnp.ndarray) -> jnp.ndarray:
        with jax.named_scope("calor_predictor_forward"):
            y = MLP(self.layer_size, self.num_layers, 1, self.activation, final_activation=False)(latent)
            return jnp.squeeze(y, axis=-1)
