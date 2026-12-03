"""transformers compat shims for the PaddleOCR-VL remote code.

Adapted from john-rocky/hf-to-litertlm `paddleocr_work/pocr_compat.py` (Apache-2.0,
https://github.com/john-rocky/hf-to-literm/blob/main/paddleocr_work/pocr_compat.py).
The 1.6 and 1.8 repos ship byte-identical `modeling_paddleocr_vl.py`, so the same
three breaks apply to both. Verified against transformers 5.14.1:

  1. ROPE_INIT_FUNCTIONS has no 'default' key any more (its keys are dynamic,
     linear, llama3, longrope, proportional, yarn), but the remote
     RotaryEmbedding still looks it up in __init__.
  2. PreTrainedModel._init_weights calls module.compute_default_rope_parameters()
     on any *RotaryEmbedding* module carrying an `original_inv_freq` buffer; the
     remote classes do not define it.
  3. create_causal_mask() dropped `cache_position` and takes 2D position_ids,
     while the remote code passes cache_position plus 3D mrope positions.
     Batch is 1 with no padding here, so the plain causal mask is exact: the
     mrope positions only feed RoPE, not the mask.

`load_pocr()` installs all of them and returns the loaded model.
"""

from __future__ import annotations

import sys

import torch
from transformers import AutoModelForCausalLM
from transformers.dynamic_module_utils import get_class_from_dynamic_module
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS


def _default_rope(config=None, device=None, seq_len=None, **kwargs):
    base = float(getattr(config, "rope_theta", 10000.0))
    dim = getattr(config, "head_dim", None) or (
        config.hidden_size // config.num_attention_heads
    )
    dim = int(dim * getattr(config, "partial_rotary_factor", 1.0))
    inv_freq = 1.0 / (
        base
        ** (torch.arange(0, dim, 2, dtype=torch.float32, device=device) / dim)
    )
    return inv_freq, 1.0


if "default" not in ROPE_INIT_FUNCTIONS:
    ROPE_INIT_FUNCTIONS["default"] = _default_rope


def _cdrp(self, config=None, device=None, seq_len=None, **kwargs):
    cfg = config if config is not None else self.config
    return _default_rope(cfg, device=device, seq_len=seq_len)


def install_shims(model_dir):
    """Patch the remote module for modern transformers and return it.

    Separate from load_pocr so a caller can instantiate a model *from config*
    (random weights) with the same fixes applied -- that is how the tiny
    self-test builds its fixture without downloading the real weights.
    """
    cls = get_class_from_dynamic_module(
        "modeling_paddleocr_vl.PaddleOCRVLForConditionalGeneration", model_dir
    )
    mod = sys.modules[cls.__module__]
    for name in dir(mod):
        obj = getattr(mod, name)
        if isinstance(obj, type) and "RotaryEmbedding" in name:
            obj.compute_default_rope_parameters = _cdrp

    if hasattr(mod, "create_causal_mask") and not getattr(
        mod.create_causal_mask, "_pocr_shim", False
    ):
        orig_ccm = mod.create_causal_mask

        def _ccm(*args, **kwargs):
            kwargs.pop("cache_position", None)
            pi = kwargs.get("position_ids")
            if pi is not None and pi.dim() == 3:
                kwargs["position_ids"] = None
            return orig_ccm(*args, **kwargs)

        _ccm._pocr_shim = True
        mod.create_causal_mask = _ccm
    return mod


def load_pocr(model_dir, dtype=torch.float32, attn_implementation="sdpa"):
    """Load PaddleOCR-VL with the remote code, patched for modern transformers."""
    install_shims(model_dir)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        dtype=dtype,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
        attn_implementation=attn_implementation,
    ).eval()

    # generate() no longer synthesizes cache_position for remote-code models,
    # and the PaddleOCR-VL code indexes it unconditionally.
    orig_prep = model.prepare_inputs_for_generation

    # The var-keyword MUST be named **kwargs: generate()'s _validate_model_kwargs
    # only unions forward()'s signature when it sees a parameter called "kwargs".
    def _prep(input_ids, past_key_values=None, **kwargs):
        if kwargs.get("cache_position") is None:
            past_len = 0
            if past_key_values is not None:
                try:
                    past_len = int(past_key_values.get_seq_length())
                except Exception:
                    past_len = 0
            kwargs["cache_position"] = torch.arange(
                past_len, past_len + input_ids.shape[1], device=input_ids.device
            )
        return orig_prep(input_ids, past_key_values=past_key_values, **kwargs)

    model.prepare_inputs_for_generation = _prep
    return model


def revive_vision_rope(model):
    """Recompute the vision tower's rotary inv_freq after a meta-device load.

    transformers' meta-device init leaves the NON-PERSISTENT inv_freq buffer of
    the remote SigLIPRotaryEmbedding ZEROED (the class has no original_inv_freq,
    so _init_weights skips it). RoPE then becomes the identity and the tower
    silently loses all positional information -- the export still "works" and
    produces fluent-looking garbage. This is the single most dangerous failure
    mode in the whole conversion, so it is asserted, not assumed.
    """
    enc = model.visual.vision_model.encoder
    enc.rotary_pos_emb.rope_init()
    total = float(enc.rotary_pos_emb.inv_freq.abs().sum())
    # The upstream check used > 1.0, which is right for the real 1152-wide tower
    # but marginal for a narrow test fixture. What matters is that it is not zero.
    if total <= 1e-6:
        raise RuntimeError(
            "vision rotary inv_freq is still zero after rope_init(); the "
            "exported encoder would have no positional information"
        )
    return total
