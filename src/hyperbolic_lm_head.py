import torch
import torch.nn as nn

from src.manifolds import Hyperboloid


SCALE_INIT_CONFIG = {
    "weight_scale": "hyperbolic_weight_scale",
    "hidden_scale": "hyperbolic_hidden_scale",
}


def unwrap_model(model):
    return model.module if hasattr(model, "module") else model


def get_output_embeddings(model):
    if hasattr(model, "get_output_embeddings"):
        embeddings = model.get_output_embeddings()
        if embeddings is not None:
            return embeddings
    if hasattr(model, "module") and hasattr(model.module, "get_output_embeddings"):
        embeddings = model.module.get_output_embeddings()
        if embeddings is not None:
            return embeddings
    raise ValueError("Cannot find model output embeddings needed for hyperbolic logits.")


def get_hyperboloid(manifold=None, curvature=1.0, device=None, dtype=None):
    if dtype is None:
        dtype = torch.float32
    if device is None:
        device = torch.device("cpu")

    if manifold is None:
        return Hyperboloid(k=torch.tensor(float(curvature), dtype=dtype, device=device))

    if not torch.is_tensor(manifold.k):
        manifold.k = torch.tensor(float(manifold.k), dtype=dtype, device=device)
    else:
        manifold.k = manifold.k.to(device=device, dtype=dtype)
    return manifold


def _default_scale_from_lm_head(lm_head):
    return float(lm_head.weight.size(-1) ** -0.5)


def _get_config_scale(model, attr_name, default_value):
    model = unwrap_model(model)
    config = getattr(model, "config", None)
    config_name = SCALE_INIT_CONFIG[attr_name]
    if config is not None and hasattr(config, config_name):
        return float(getattr(config, config_name))
    return float(default_value)


def ensure_trainable_hyperbolic_lm_scales(model, lm_head=None, trainable=True):
    """Register hidden/weight scale parameters on the model if missing."""
    model = unwrap_model(model)
    if lm_head is None:
        lm_head = get_output_embeddings(model)

    default_value = _default_scale_from_lm_head(lm_head)
    device = lm_head.weight.device
    scales = {}
    for attr_name in ["weight_scale", "hidden_scale"]:
        current_value = getattr(model, attr_name, None)
        if isinstance(current_value, nn.Parameter):
            current_value.requires_grad_(trainable)
            scales[attr_name] = current_value
            continue
        if current_value is not None:
            delattr(model, attr_name)
        init_value = _get_config_scale(model, attr_name, default_value)
        parameter = nn.Parameter(
            torch.tensor(init_value, dtype=torch.float32, device=device),
            requires_grad=trainable,
        )
        model.register_parameter(attr_name, parameter)
        scales[attr_name] = parameter
    return scales


def load_hyperbolic_lm_scales_from_config(model, lm_head=None, trainable=False):
    """Attach hidden/weight scales from config for evaluation or resumed training."""
    model = unwrap_model(model)
    if lm_head is None:
        lm_head = get_output_embeddings(model)

    default_value = _default_scale_from_lm_head(lm_head)
    device = lm_head.weight.device
    scales = {}
    for attr_name in ["weight_scale", "hidden_scale"]:
        current_value = getattr(model, attr_name, None)
        if isinstance(current_value, nn.Parameter) and current_value.requires_grad == trainable:
            scales[attr_name] = current_value
            continue
        if current_value is not None:
            delattr(model, attr_name)
        init_value = _get_config_scale(model, attr_name, default_value)
        parameter = nn.Parameter(
            torch.tensor(init_value, dtype=torch.float32, device=device),
            requires_grad=trainable,
        )
        model.register_parameter(attr_name, parameter)
        scales[attr_name] = parameter
    return scales


def get_hyperbolic_lm_scales(model, lm_head=None, device=None, dtype=None):
    model = unwrap_model(model)
    if lm_head is None:
        lm_head = get_output_embeddings(model)
    if device is None:
        device = lm_head.weight.device

    default_value = _default_scale_from_lm_head(lm_head)
    scales = {}
    for attr_name in ["weight_scale", "hidden_scale"]:
        scale = getattr(model, attr_name, None)
        if scale is None:
            scale = torch.tensor(_get_config_scale(model, attr_name, default_value), dtype=torch.float32, device=device)
        scales[attr_name] = scale.to(device=device, dtype=torch.float32)
    return scales["hidden_scale"], scales["weight_scale"]


def save_hyperbolic_lm_scales_to_config(model, lm_head=None):
    model = unwrap_model(model)
    if not hasattr(model, "config"):
        return {}
    if lm_head is None:
        lm_head = get_output_embeddings(model)

    hidden_scale, weight_scale = get_hyperbolic_lm_scales(model, lm_head=lm_head, device=lm_head.weight.device)
    scale_values = {
        "hyperbolic_hidden_scale": float(hidden_scale.detach().cpu()),
        "hyperbolic_weight_scale": float(weight_scale.detach().cpu()),
    }
    for key, value in scale_values.items():
        setattr(model.config, key, value)
    return scale_values


def compute_hyperbolic_lm_logits(
    model,
    token_hidden_states,
    manifold=None,
    curvature=1.0,
    hidden_scale=None,
    weight_scale=None,
    weight_lorentz=None,
):
    """Compute vocabulary logits from hidden states using Lorentz-space negative squared distance."""
    original_shape = token_hidden_states.shape[:-1]
    hidden_size = token_hidden_states.shape[-1]
    hidden_flat = token_hidden_states.reshape(-1, hidden_size).float()

    lm_head = get_output_embeddings(model)
    if lm_head.weight.shape[-1] != hidden_size:
        raise ValueError(
            f"LM head hidden size {lm_head.weight.shape[-1]} does not match hidden state size {hidden_size}."
        )

    if hidden_scale is None or weight_scale is None:
        default_hidden_scale, default_weight_scale = get_hyperbolic_lm_scales(
            model,
            lm_head=lm_head,
            device=hidden_flat.device,
            dtype=hidden_flat.dtype,
        )
        hidden_scale = default_hidden_scale if hidden_scale is None else hidden_scale
        weight_scale = default_weight_scale if weight_scale is None else weight_scale
    hidden_scale = hidden_scale.to(device=hidden_flat.device, dtype=hidden_flat.dtype)
    weight_scale = weight_scale.to(device=hidden_flat.device, dtype=hidden_flat.dtype)

    manifold = get_hyperboloid(
        manifold=manifold,
        curvature=curvature,
        device=hidden_flat.device,
        dtype=hidden_flat.dtype,
    )
    hidden_lorentz = manifold.expmap0(hidden_flat * hidden_scale)
    if weight_lorentz is None:
        weight_lorentz = manifold.expmap0(lm_head.weight.float() * weight_scale)
    else:
        weight_lorentz = weight_lorentz.to(device=hidden_flat.device, dtype=hidden_flat.dtype)
    logits = -manifold.mydist2_small(hidden_lorentz, weight_lorentz)

    if getattr(lm_head, "bias", None) is not None:
        logits = logits + lm_head.bias.float()

    return logits.view(*original_shape, -1)


def compute_hyperbolic_weight_lorentz(
    model,
    manifold=None,
    curvature=1.0,
    weight_scale=None,
):
    """Precompute Lorentz-space output embeddings for eval-time generation."""
    lm_head = get_output_embeddings(model)
    if weight_scale is None:
        _, weight_scale = get_hyperbolic_lm_scales(
            model,
            lm_head=lm_head,
            device=lm_head.weight.device,
            dtype=torch.float32,
        )
    weight_scale = weight_scale.to(device=lm_head.weight.device, dtype=torch.float32)
    manifold = get_hyperboloid(
        manifold=manifold,
        curvature=curvature,
        device=lm_head.weight.device,
        dtype=torch.float32,
    )
    return manifold.expmap0(lm_head.weight.float() * weight_scale)
