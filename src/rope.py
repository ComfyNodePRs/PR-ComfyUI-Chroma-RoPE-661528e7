import torch
import numpy as np
import math


# Inverse dim formula to find dim based on number of rotations
def find_correction_dim(num_rotations, dim, base=10000, max_position_embeddings=64):
    return (dim * math.log(max_position_embeddings / (num_rotations * 2 * math.pi))) / (
        2 * math.log(base)
    )


# Find dim range bounds based on rotations
def find_correction_range(
    low_rot, high_rot, dim, base=10000, max_position_embeddings=64
):
    low = math.floor(find_correction_dim(low_rot, dim, base, max_position_embeddings))
    high = math.ceil(find_correction_dim(high_rot, dim, base, max_position_embeddings))
    return max(low, 0), min(high, dim - 1)  # Clamp values just in case


def linear_ramp_mask(min, max, dim):
    if min == max:
        max += 0.001  # Prevent singularity

    linear_func = (torch.arange(dim, dtype=torch.float32) - min) / (max - min)
    ramp_func = torch.clamp(linear_func, 0, 1)
    return ramp_func


def sigmoid_ramp_mask(min_val, max_val, dim):
    """
    A sigmoid-based ramp mask.
    """
    if min_val == max_val:
        max_val += 0.001  # Prevent division by zero

    # Scale and shift the linear ramp to be centered around 0 for the sigmoid
    linear_func = (torch.arange(dim, dtype=torch.float32) - (min_val + max_val) / 2) / (
        max_val - min_val
    )
    ramp_func = torch.sigmoid(
        linear_func * 8
    )  # The multiplication factor controls the steepness
    ramp_func = (ramp_func - ramp_func.min()) / (ramp_func.max() - ramp_func.min())
    return ramp_func


def sqrt_ramp_mask(min_val, max_val, dim):
    """
    A square root-based ramp mask.
    """
    if min_val == max_val:
        max_val += 0.001  # Prevent division by zero

    linear_func = (torch.arange(dim, dtype=torch.float32) - min_val) / (
        max_val - min_val
    )
    ramp_func = torch.clamp(linear_func, 0, 1).pow(0.5)
    return ramp_func


def pow2_ramp_mask(min_val, max_val, dim):
    """
    A power of 2-based ramp mask.
    """
    if min_val == max_val:
        max_val += 0.001  # Prevent division by zero

    linear_func = (torch.arange(dim, dtype=torch.float32) - min_val) / (
        max_val - min_val
    )
    ramp_func = torch.clamp(linear_func, 0, 1).pow(2)
    return ramp_func


def get_mscale(scale=1):
    if scale <= 1:
        return 1.0
    return 0.1 * math.log(scale) + 1.0


def calculate_base_frequencies(dim, theta, device, dtype):
    """Calculates the base RoPE frequencies."""
    return 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=dtype, device=device) / dim))


def calculate_yarn_frequencies_v2(
    dim,
    max_pe_len,
    ori_max_pe_len,
    theta,
    beta_fast,
    beta_slow,
    yarn_ratio,
    device,
    dtype,
    dynamic_ntk=False,
    ramp="linear",
    timestep=None,
):
    """Calculates YaRN-scaled frequencies."""
    scale = yarn_ratio * max_pe_len / ori_max_pe_len

    beta_0, beta_1 = 1.25, 0.75
    gamma_0, gamma_1 = beta_fast, beta_slow

    if dynamic_ntk:
        # For Dynamic NTK, the scaling factor is based on the ratio of sequence lengths
        # and is applied directly to the base.
        if scale <= 1:
            alpha = 1.0
        else:
            alpha = ((scale * math.log(ori_max_pe_len)) / math.log(max_pe_len)) ** 2

        modified_theta = theta * alpha
    else:
        modified_theta = theta

    # Three RoPE extrapolation/interpolation methods
    inv_freq_base = 1.0 / (theta ** (torch.arange(0, dim, 2).float().to(device) / dim))
    inv_freq_ntk = 1.0 / (
        modified_theta ** (torch.arange(0, dim, 2).float().to(device) / dim)
    )
    inv_freq_scaled_ntk = 1.0 / (
        scale * (modified_theta ** (torch.arange(0, dim, 2).float().to(device) / dim))
    )
    # inv_freq_scaled = _compute_inv_freq(dim, modified_theta, max_pe_len, ori_max_pe_len, beta_fast, beta_slow).to(device=device, dtype=dtype)

    # low, high = find_correction_range(beta_fast, beta_slow, dim, theta, ori_max_pe_len)
    beta_0 = beta_0 ** (2.0 * (timestep**2.0)) if timestep is not None else beta_0**2
    beta_1 = beta_1 ** (2.0 * (timestep**2.0)) if timestep is not None else beta_1**2
    low, high = find_correction_range(beta_0, beta_1, dim, theta, ori_max_pe_len)
    low = max(0, low)
    high = min(dim // 2, high)

    match ramp:
        case "linear":
            ramp_func = linear_ramp_mask(low, high, dim // 2)
        case "sigmoid":
            ramp_func = sigmoid_ramp_mask(low, high, dim // 2)
        case "pow2":
            ramp_func = pow2_ramp_mask(low, high, dim // 2)
        case "sqrt":
            ramp_func = sqrt_ramp_mask(low, high, dim // 2)
        case _:
            ramp_func = linear_ramp_mask(low, high, dim // 2)

    inv_freq_mask = 1 - ramp_func.to(device=device, dtype=dtype)

    freqs = inv_freq_scaled_ntk * (1 - inv_freq_mask) + inv_freq_ntk * inv_freq_mask

    gamma_0 = gamma_0 ** (2.0 * (timestep**2.0)) if timestep is not None else gamma_0**2
    gamma_1 = gamma_1 ** (2.0 * (timestep**2.0)) if timestep is not None else gamma_1**2
    low, high = find_correction_range(gamma_0, gamma_1, dim, theta, ori_max_pe_len)
    low = max(0, low)
    high = min(dim // 2, high)

    match ramp:
        case "linear":
            ramp_func = linear_ramp_mask(low, high, dim // 2)
        case "sigmoid":
            ramp_func = sigmoid_ramp_mask(low, high, dim // 2)
        case "pow2":
            ramp_func = pow2_ramp_mask(low, high, dim // 2)
        case "sqrt":
            ramp_func = sqrt_ramp_mask(low, high, dim // 2)
        case _:
            ramp_func = linear_ramp_mask(low, high, dim // 2)

    inv_freq_mask = 1 - ramp_func.to(device=device, dtype=dtype)
    # print(inv_freq_mask)

    final_freqs = freqs * (1 - inv_freq_mask) + inv_freq_base * inv_freq_mask

    # final_freqs = inv_freq_base * _get_yarn_scaling_factor(dim, scale, inv_freq_base)
    # print(final_freqs)
    return final_freqs


def calculate_yarn_freq_stretch(
    dim,
    max_pe_len,
    ori_max_pe_len,
    theta,
    beta_fast,
    beta_slow,
    yarn_ratio,
    device,
    dtype,
    ramp="linear",
    timestep=None,
    stretch_power=3.0,
):
    """
    Novel method: "YaRN Frequency Stretch"
    Stretches the frequency space non-linearly, keeping the highest
    frequencies and their relative phase distances (local frequencies)
    untouched/less interpolated.
    """
    scale = yarn_ratio * max_pe_len / ori_max_pe_len

    if scale <= 1.0:
        return 1.0 / (
            theta ** (torch.arange(0, dim, 2, dtype=dtype, device=device).float() / dim)
        )

    # Normalized index n in [0, 1]
    n = torch.arange(0, dim, 2, dtype=dtype, device=device).float() / dim

    # Base frequencies
    inv_freq_base = 1.0 / (theta**n)

    # Apply continuous non-linear stretch.
    # f'(n) = theta^(-n) * scale^(-n^p)
    # At n=0 (high freq), multiplier is 1. Local derivative wrt n is ln(theta), same as base.
    # At n=1 (low freq), multiplier is 1/scale.

    # Modulate stretch_power depending on the YaRN betas to give user control
    actual_power = max(1.0, stretch_power + (beta_fast / 32.0) - 1.0)

    # We add a micro-modulation to "leave high frequency components relative to the local frequency untouched"
    # By doing a stepped-power function, we protect the relative ratios within octaves.
    micro_modulation = (
        (torch.sin(n * math.pi * dim / 4.0) / (math.pi * dim / 4.0 + 1e-6))
        * 0.1
        * (1 - n)
    )
    g_n = torch.clamp((n**actual_power) - micro_modulation, 0.0, 1.0)

    inv_freq_stretched = (1.0 / ((theta * scale) ** n)) * (scale ** (-g_n))

    # Blend smoothly with base using the explicit YaRN mask
    beta_0, beta_1 = 1.25, 0.75
    if timestep is not None:
        beta_0 = beta_0 ** (2.0 * (timestep**2.0))
        beta_1 = beta_1 ** (2.0 * (timestep**2.0))

    low, high = find_correction_range(beta_0, beta_1, dim, theta, ori_max_pe_len)
    low = max(0, low)
    high = min(dim // 2, high)

    match ramp:
        case "linear":
            ramp_func = linear_ramp_mask(low, high, dim // 2)
        case "sigmoid":
            ramp_func = sigmoid_ramp_mask(low, high, dim // 2)
        case "pow2":
            ramp_func = pow2_ramp_mask(low, high, dim // 2)
        case "sqrt":
            ramp_func = sqrt_ramp_mask(low, high, dim // 2)
        case _:
            ramp_func = linear_ramp_mask(low, high, dim // 2)

    inv_freq_mask = 1 - ramp_func.to(device=device, dtype=dtype)

    # Final blend
    final_freqs = (
        inv_freq_stretched * (1 - inv_freq_mask) + inv_freq_base * inv_freq_mask
    )

    return final_freqs


def calculate_ntk_frequencies(
    dim, max_pe_len, ori_max_pe_len, theta, device, dtype, dynamic=True
):
    """Calculates NTK-scaled or Dynamic-NTK-scaled frequencies."""
    scale = max_pe_len / ori_max_pe_len
    if dynamic:
        # For Dynamic NTK, the scaling factor is based on the ratio of sequence lengths
        # and is applied directly to the base.
        if scale <= 1:
            alpha = 1.0
        else:
            alpha = ((scale * math.log(ori_max_pe_len)) / math.log(max_pe_len)) ** 2

        modified_theta = theta * alpha
    else:
        # For standard NTK-aware scaling, we scale the base by a fixed factor.
        # This factor is often set to the scale itself.
        alpha = scale
        # The formula from the paper is theta * alpha^(d / (d-2))
        modified_theta = theta * (alpha ** (dim / (dim - 2)))

    return calculate_base_frequencies(dim, modified_theta, device, dtype)


def find_newbase_ntk(dim, base=10000, scale=1):
    return base * scale ** (dim / (dim - 2))


def get_1d_rotary_pos_embed(
    dim: int,
    pos: torch.Tensor,
    theta: float = 10000.0,
    freqs_dtype=torch.float32,
    # -- Control which method to use ---
    method: str = "yarn",  # Can be 'yarn', 'yarn_freq_stretch', 'yarn+dynamic_ntk', 'ntk', 'dynamic_ntk', 'base'
    rope_percentage: float = 1.0,  # NEW: p-RoPE proportion
    dype: bool = True,  # Dynamic Position Extrapolation
    # -- Scaling args ---
    max_pe_len: int = None,  # Target length, e.g., 256 for a 256x256 latent
    ori_max_pe_len: int = 64,  # Original trained length, e.g., 64 for a 64x64 latent
    # -- YaRN args ---
    yarn_ramp_type: str = "linear",
    yarn_ratio: float = 1.0,
    yarn_beta_fast: int = 32,
    yarn_beta_slow: int = 1,
    # -- Diffusion Timestep args ---
    current_timestep: float = 1.0,  # Expected to be in [0, 1]
    timestep_modulation: bool = False,
    theta_period_min: float = 1000.0,  # At t=1 (max noise), theta scale
    theta_period_max: float = 10000.0,  # At t=0 (no noise), theta scale
    # -- Attn scaling --
    attn_ratio: float = 1.0,
):
    """
    Generates 1D rotary positional embeddings with multiple scaling strategies.

    Returns: Tuple of (cos_frequencies, sin_frequencies)
    """
    assert dim % 2 == 0
    device = pos.device

    # MODIFICATION 2: Timestep-Dependent Frequencies
    if timestep_modulation:
        # Interpolate theta logarithmically based on the current timestep
        # At t=1 (max noise), use a smaller period (higher frequency)
        # At t=0 (no noise), use the standard large period
        log_min = math.log(theta_period_min)
        log_max = math.log(theta_period_max)
        log_theta = log_min * current_timestep + log_max * (1.0 - current_timestep)
        modified_theta = math.exp(log_theta)
    else:
        modified_theta = theta

    attn_scale = 1.0
    scale = max_pe_len / ori_max_pe_len if max_pe_len is not None else 1.0

    # --- Select Frequency Calculation Method ---
    # YaRN
    if method == "yarn" and max_pe_len is not None:
        freqs = calculate_yarn_frequencies_v2(
            dim,
            max_pe_len,
            ori_max_pe_len,
            modified_theta,
            yarn_beta_fast,
            yarn_beta_slow,
            yarn_ratio,
            device=device,
            dtype=freqs_dtype,
            ramp=yarn_ramp_type,
            timestep=current_timestep if dype else None,
        )
        attn_scale = get_mscale(scale)
    # YaRN Frequency Stretch
    elif method == "yarn_freq_stretch" and max_pe_len is not None:
        freqs = calculate_yarn_freq_stretch(
            dim,
            max_pe_len,
            ori_max_pe_len,
            modified_theta,
            yarn_beta_fast,
            yarn_beta_slow,
            yarn_ratio,
            device=device,
            dtype=freqs_dtype,
            ramp=yarn_ramp_type,
            timestep=current_timestep if dype else None,
        )
        attn_scale = get_mscale(scale)
    elif method == "yarn+dynamic_ntk" and max_pe_len is not None:
        freqs = calculate_yarn_frequencies_v2(
            dim,
            max_pe_len,
            ori_max_pe_len,
            modified_theta,
            yarn_beta_fast,
            yarn_beta_slow,
            yarn_ratio,
            device=device,
            dtype=freqs_dtype,
            dynamic_ntk=True,
            ramp=yarn_ramp_type,
            timestep=current_timestep if dype else None,
        )
        attn_scale = get_mscale(scale)
    # Dynamic NTK
    elif method == "dynamic_ntk" and max_pe_len is not None:
        freqs = calculate_ntk_frequencies(
            dim,
            max_pe_len,
            ori_max_pe_len,
            modified_theta,
            device=device,
            dtype=freqs_dtype,
            dynamic=True,
        )
        attn_scale = 1.0  # Dynamic NTK is often more stable
    # NTK
    elif method == "ntk" and max_pe_len is not None:
        freqs = calculate_ntk_frequencies(
            dim,
            max_pe_len,
            ori_max_pe_len,
            modified_theta,
            device=device,
            dtype=freqs_dtype,
            dynamic=False,
        )
        attn_scale = 1.0  # NTK doesn't have a special m-scale, but can be stabilized
    # Base
    else:
        freqs = calculate_base_frequencies(dim, modified_theta, device, freqs_dtype)

    # Apply p-RoPE truncation to the calculated frequencies
    # This works on top of ANY method (YaRN, NTK, base, etc.)
    if rope_percentage < 1.0:
        freqs = apply_proportional_rope(freqs, rope_percentage)

    # Apply attention scaling
    if attn_ratio != 1.0:
        attn_scale *= attn_ratio

    # Calculate outer product of positions and frequencies
    freqs = torch.einsum("...s,d->...sd", pos, freqs)

    # Handle infinite frequencies (p-RoPE NoPE dimensions)
    # Zero out angles where frequency is infinity to prevent NaN in cos/sin
    inf_mask = torch.isinf(freqs)
    if inf_mask.any():
        freqs = torch.where(
            inf_mask,
            torch.zeros_like(freqs),  # Zero angle → cos=1, sin=0 (identity rotation)
            freqs,
        )

    # Return cos and sin components, with interleaved dimensions
    freqs_cos = freqs.cos().repeat_interleave(2, dim=-1).to(dtype=torch.float32)
    freqs_sin = freqs.sin().repeat_interleave(2, dim=-1).to(dtype=torch.float32)

    # Defensive: Check for NaN and replace with identity rotation values
    if torch.isnan(freqs_cos).any() or torch.isnan(freqs_sin).any():
        freqs_cos = torch.nan_to_num(freqs_cos, nan=1.0)  # Identity: cos=1
        freqs_sin = torch.nan_to_num(freqs_sin, nan=0.0)  # Identity: sin=0

    # Apply attention scaling factor directly to the embeddings
    # This is equivalent to scaling q and k before the dot product
    if attn_scale != 1.0:
        freqs_cos *= attn_scale**0.5
        freqs_sin *= attn_scale**0.5

    return freqs_cos, freqs_sin


# -- 2D Positional Embedding implementation --


def get_2d_rotary_pos_embed(
    dim: int, pos_x: torch.Tensor, pos_y: torch.Tensor, **kwargs
):
    """
    Generates 2D rotary positional embeddings by splitting the embedding
    dimension between the X and Y axes.

    Args:
        dim (int): Total embedding dimension. Must be divisible by 4.
        pos_x (torch.Tensor): Tensor of X positions.
        pos_y (torch.Tensor): Tensor of Y positions.
        **kwargs: All other arguments are passed to get_1d_rotary_pos_embed.

    Returns: Tuple of (cos_frequencies, sin_frequencies)
    """
    assert dim % 4 == 0, "Dimension must be divisible by 4 for 2D RoPE"

    dim_half = dim // 2

    # Get 1D embeddings for X dimension
    cos_x, sin_x = get_1d_rotary_pos_embed(dim=dim_half, pos=pos_x, **kwargs)

    # Get 1D embeddings for Y dimension
    cos_y, sin_y = get_1d_rotary_pos_embed(dim=dim_half, pos=pos_y, **kwargs)

    # Concatenate the results
    # The first half of the feature dimension is for X, the second half is for Y
    final_cos = torch.cat([cos_x, cos_y], dim=-1)
    final_sin = torch.cat([sin_x, sin_y], dim=-1)

    return final_cos, final_sin


def get_2d_rotary_pos_embed_flexible(
    dim: int, pos_x: torch.Tensor, pos_y: torch.Tensor, **kwargs
):
    """
    A flexible wrapper for 2D RoPE that handles dimensions not divisible by 4.
    It uses a pad-and-trim strategy.
    """
    if dim % 4 == 0:
        # If dim is perfectly divisible by 4, no changes needed.
        return get_2d_rotary_pos_embed(dim, pos_x, pos_y, **kwargs)
    else:
        # If dim % 4 is not 0 (but must be 2, since we assume dim % 2 == 0)
        # 1. Pad the dimension to the next multiple of 4
        padded_dim = dim + 2

        # 2. Get the positional embeddings for the padded dimension
        cos_padded, sin_padded = get_2d_rotary_pos_embed(
            padded_dim, pos_x, pos_y, **kwargs
        )

        # 3. Trim the results back to the original dimension
        cos_trimmed = cos_padded[..., :dim]
        sin_trimmed = sin_padded[..., :dim]

        return cos_trimmed, sin_trimmed


def apply_proportional_rope(
    freqs: torch.Tensor, rope_percentage: float = 1.0
) -> torch.Tensor:
    """
    Apply p-RoPE truncation to frequency tensor.

    p-RoPE keeps only the top 'rope_percentage' of highest frequencies,
    setting the rest to infinity (which results in identity rotation / NoPE).

    Args:
        freqs: Frequency tensor of shape [dim//2] from any RoPE method
        rope_percentage: Fraction of dimensions to keep (0.0-1.0)
            - 1.0: Keep all (standard RoPE)
            - 0.75: Keep top 75%, truncate lowest 25%
            - 0.0: Truncate all (NoPE / identity)

    Returns:
        Modified frequency tensor with infinity padding for NoPE dimensions
    """
    if rope_percentage >= 1.0:
        # Standard RoPE, no truncation needed
        return freqs

    if rope_percentage <= 0.0:
        # Pure NoPE, all frequencies become infinity
        return torch.full_like(freqs, float("inf"))

    # Calculate how many frequencies to keep
    num_freqs = len(freqs)
    keep_count = int(rope_percentage * num_freqs)

    if keep_count >= num_freqs:
        return freqs

    if keep_count <= 0:
        return torch.full_like(freqs, float("inf"))

    # Create new frequency tensor
    # Keep the first 'keep_count' frequencies (which are highest)
    # Set remaining to infinity for NoPE
    result = freqs.clone()
    result[keep_count:] = float("inf")

    return result
