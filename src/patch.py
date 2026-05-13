import torch
import torch.nn as nn
import math
import types
from comfy.model_patcher import ModelPatcher
from comfy import model_sampling
from .rope import get_1d_rotary_pos_embed, get_2d_rotary_pos_embed_flexible


class ChromaPosEmbed(nn.Module):
    """
    A hybrid module for calculating RoPE for multiple positional axes.

    It is designed for spatio-temporal data (e.g., T, H, W).
    - If initialized for 3 axes, it applies 1D RoPE to the first axis (Time) and
      a unified 2D RoPE to the next two axes (Height, Width).
    - If initialized for 2 axes, it applies a standard 2D RoPE.
    - If initialized for 1 axis, it applies a standard 1D RoPE.

    This combines the benefits of independent temporal encoding with principled
    2D spatial encoding.
    """

    def __init__(
        self,
        axes_dim: list[int],
        theta: float = 10000.0,
        method: str = "yarn",
        rope_percentage: float = 1.0,
        dype: bool = True,
        ori_max_pe_len_spatial: int = 64,
        yarn_ramp_type: str = "linear",
        yarn_ratio: float = 1.0,
        yarn_beta_fast: int = 32,
        yarn_beta_slow: int = 1,
        timestep_modulation: bool = False,
        theta_period_min: float = 1.0,
        theta_period_max: float = 10000.0,
        attn_ratio: float = 1.0,
    ):
        super().__init__()
        self.n_axes_init = len(axes_dim)
        for dim in axes_dim:
            assert dim % 2 == 0, (
                f"Each dimension in axes_dim must be even, but found {dim}"
            )

        if self.n_axes_init == 3:
            # For 3 axes, the spatial dimension is the sum of the last two.
            self.dim_axis0 = axes_dim[0]
            self.dim_spatial = axes_dim[1] + axes_dim[2]
            assert self.dim_spatial % 2 == 0, (
                "Sum of spatial dims (axes 1 and 2) must be even."
            )
        elif self.n_axes_init == 2:
            self.dim_spatial = axes_dim[0] + axes_dim[1]
            assert self.dim_spatial % 2 == 0, "Sum of spatial dims must be even."
        elif self.n_axes_init == 1:
            self.dim_axis0 = axes_dim[0]
        else:
            raise ValueError(
                f"axes_dim must have 1, 2, or 3 elements, but got {self.n_axes_init}"
            )

        # Store all parameters
        self.axes_dim = axes_dim
        self.theta = theta
        self.method = method
        self.rope_percentage = rope_percentage
        self.dype = dype
        self.ori_max_pe_len_spatial = ori_max_pe_len_spatial
        self.yarn_ramp_type = yarn_ramp_type
        self.yarn_ratio = yarn_ratio
        self.yarn_beta_fast = yarn_beta_fast
        self.yarn_beta_slow = yarn_beta_slow
        self.timestep_modulation = timestep_modulation
        self.theta_period_min = theta_period_min
        self.theta_period_max = theta_period_max
        self.current_timestep = 0.0
        self.attn_ratio = attn_ratio

    def set_timestep(self, timestep: float):
        self.current_timestep = timestep

    def _get_rotation_matrix(self, cos, sin):
        """Helper to convert cos/sin frequencies to a rotation matrix."""
        cos_reshaped = cos.view(*cos.shape[:-1], -1, 2)[..., :1]
        sin_reshaped = sin.view(*sin.shape[:-1], -1, 2)[..., :1]
        row1 = torch.cat([cos_reshaped, -sin_reshaped], dim=-1)
        row2 = torch.cat([sin_reshaped, cos_reshaped], dim=-1)
        return torch.stack([row1, row2], dim=-2)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        n_axes_in = ids.shape[-1]
        if n_axes_in != self.n_axes_init:
            raise ValueError(
                f"Input `ids` has {n_axes_in} axes, but module was initialized for {self.n_axes_init} axes."
            )

        pos = ids.float()
        matrix_parts = []

        shared_rope_kwargs = {
            "theta": self.theta,
            "freqs_dtype": torch.float32,
            "method": self.method,
            "rope_percentage": self.rope_percentage,
            "dype": self.dype,
            "yarn_ramp_type": self.yarn_ramp_type,
            "yarn_ratio": self.yarn_ratio,
            "yarn_beta_fast": self.yarn_beta_fast,
            "yarn_beta_slow": self.yarn_beta_slow,
            "current_timestep": self.current_timestep,
            "timestep_modulation": self.timestep_modulation,
            "theta_period_min": self.theta_period_min,
            "theta_period_max": self.theta_period_max,
            "attn_ratio": self.attn_ratio,
        }

        # --- Hybrid Logic ---
        if self.n_axes_init == 3:
            # Case 1: 1D (Time) + 2D (Spatial)

            # --- Axis 0 (Time): 1D RoPE ---
            pos_t = pos[..., 0]
            axis0_kwargs = {**shared_rope_kwargs, "dim": self.dim_axis0, "pos": pos_t}
            # Time axis is typically not scaled
            axis0_kwargs["method"] = "base" if self.method != "base" else "base"
            cos_t, sin_t = get_1d_rotary_pos_embed(**axis0_kwargs)
            matrix_parts.append(self._get_rotation_matrix(cos_t, sin_t))

            # --- Axes 1 & 2 (Height, Width): 2D RoPE ---
            pos_x, pos_y = pos[..., 1], pos[..., 2]
            spatial_kwargs = {**shared_rope_kwargs, "dim": self.dim_spatial}
            # Use one of the spatial axes to determine scaling length
            current_max = (pos_y.max().item() + 1 + pos_x.max().item() + 1) // 2
            spatial_kwargs["max_pe_len"] = current_max
            spatial_kwargs["ori_max_pe_len"] = self.ori_max_pe_len_spatial

            cos_spatial, sin_spatial = get_2d_rotary_pos_embed_flexible(
                pos_x=pos_x, pos_y=pos_y, **spatial_kwargs
            )
            matrix_parts.append(self._get_rotation_matrix(cos_spatial, sin_spatial))

        elif self.n_axes_init == 2:
            # Case 2: Standard 2D RoPE
            pos_y, pos_x = pos[..., 0], pos[..., 1]
            spatial_kwargs = {**shared_rope_kwargs, "dim": self.dim_spatial}
            current_max = (pos_y.max().item() + 1 + pos_x.max().item() + 1) // 2
            spatial_kwargs["max_pe_len"] = current_max
            spatial_kwargs["ori_max_pe_len"] = self.ori_max_pe_len_spatial

            cos_spatial, sin_spatial = get_2d_rotary_pos_embed_flexible(
                pos_x=pos_x, pos_y=pos_y, **spatial_kwargs
            )
            matrix_parts.append(self._get_rotation_matrix(cos_spatial, sin_spatial))

        elif self.n_axes_init == 1:
            # Case 3: Standard 1D RoPE
            pos_t = pos[..., 0]
            axis0_kwargs = {**shared_rope_kwargs, "dim": self.dim_axis0, "pos": pos_t}
            current_max_len = pos_t.max().item() + 1
            axis0_kwargs["max_pe_len"] = current_max_len
            axis0_kwargs["ori_max_pe_len"] = (
                self.ori_max_pe_len_spatial
            )  # Assuming spatial scaling applies here too

            cos_t, sin_t = get_1d_rotary_pos_embed(**axis0_kwargs)
            matrix_parts.append(self._get_rotation_matrix(cos_t, sin_t))

        # Concatenate the matrices for different axes along the feature dimension
        emb = torch.cat(matrix_parts, dim=-3)

        return emb.unsqueeze(1).to(ids.device)


def apply_dype_to_flux(
    model: ModelPatcher,
    method: str = "yarn",
    rope_percentage: float = 1.0,
    dype: bool = True,
    max_pe_length: int = 64,
    yarn_ramp_type: str = "linear",
    yarn_ratio: float = 1.00,
    yarn_beta_fast: int = 32,
    yarn_beta_slow: int = 1,
    timestep_modulation: bool = False,
    timestep_period_min: float = 1000.0,
    timestep_period_max: float = 10000.0,
    attn_ratio: float = 1.0,
) -> ModelPatcher:
    m = model.clone()

    try:
        orig_embedder = m.model.diffusion_model.pe_embedder
        theta, axes_dim = orig_embedder.theta, orig_embedder.axes_dim
    except AttributeError:
        raise ValueError("The provided model is not a compatible FLUX model.")

    new_pe_embedder = ChromaPosEmbed(
        axes_dim,
        theta,
        method,
        rope_percentage,
        dype,
        max_pe_length,
        yarn_ramp_type,
        yarn_ratio,
        yarn_beta_fast,
        yarn_beta_slow,
        timestep_modulation,
        timestep_period_min,
        timestep_period_max,
        attn_ratio,
    )
    m.add_object_patch("diffusion_model.pe_embedder", new_pe_embedder)

    sigma_max = m.model.model_sampling.sigma_max.item()

    def dype_wrapper_function(model_function, args_dict):
        timestep_tensor = args_dict.get("timestep")
        if timestep_tensor is not None and timestep_tensor.numel() > 0:
            current_sigma = timestep_tensor.item()
            if sigma_max > 0:
                normalized_timestep = min(max(current_sigma / sigma_max, 0.0), 1.0)
                new_pe_embedder.set_timestep(normalized_timestep)

        input_x, c = args_dict.get("input"), args_dict.get("c", {})
        return model_function(input_x, args_dict.get("timestep"), **c)

    m.set_model_unet_function_wrapper(dype_wrapper_function)

    return m
