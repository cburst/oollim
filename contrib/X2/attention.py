#!/usr/bin/env python3
"""X2 arm A1. Scaled dot-product attention at inference, by run-time patch.

No file that carries a provenance hash is edited. Everything here acts on
instances of an already loaded model, and `restore` puts them back.

The two encoders need different treatment, and the reason was read from the
pinned sources rather than assumed.

PhoneticXeus. Its vendored `pxeus.espnet_import.attention.MultiHeadedAttention`
already carries the path: the constructor takes `use_sdpa`, defaults it to
False, stores it, and `forward` tests `getattr(self, "use_sdpa", False)` before
calling `torch.nn.functional.scaled_dot_product_attention`. Turning the flag on
after loading is therefore enough.

XEUS. The `MultiHeadedAttention` of the pinned ESPnet fork at
`espnet.nets.pytorch_backend.transformer.attention` has no such path, so this
module binds a replacement `forward` to the instances.

A trap that both share. In each module the two relative-position subclasses,
`LegacyRelPositionMultiHeadedAttention` and `RelPositionMultiHeadedAttention`,
override `forward` and ignore `use_sdpa`. Setting the flag on one of those
would be a silent no-op, so this module refuses instead. Both encoders are
configured with `attention_layer_type: selfattn`, which is the plain class, so
the refusal should never fire. It is there because a future configuration could
change that quietly.
"""
import math

import torch

FLAG = '_x2_a1_original_forward'


def _is_plain(module):
 """True only for the plain attention class, never for a rel-pos subclass."""
 name = type(module).__name__
 if name != 'MultiHeadedAttention':
  return False
 return hasattr(module, 'h') and hasattr(module, 'd_k') and hasattr(module, 'forward_qkv')


def _rel_pos_instances(model):
 bad = []
 for name, module in model.named_modules():
  if type(module).__name__ in ('LegacyRelPositionMultiHeadedAttention',
                               'RelPositionMultiHeadedAttention'):
   bad.append(name)
 return bad


def _sdpa_forward(self, query, key, value, mask, expand_kv=False):
 """Replacement forward. Same contract as the original, without the map.

 The original builds the (batch, head, time1, time2) probabilities, keeps them
 in `self.attn` and multiplies. This asks the kernel for the same product and
 never materializes them, so `self.attn` stays None.
 """
 q, k, v = self.forward_qkv(query, key, value)
 attn_mask = None
 if mask is not None:
  m = mask.unsqueeze(1).eq(0) if mask.dim() == 3 else mask.eq(0)
  attn_mask = ~m if m.dtype == torch.bool else None
  if attn_mask is None:
   raise ValueError('A1 expects a boolean mask, as the release passes')
 out = torch.nn.functional.scaled_dot_product_attention(
     q, k, v, attn_mask=attn_mask, dropout_p=0.0, scale=1.0 / math.sqrt(self.d_k))
 self.attn = None
 batch = out.size(0)
 out = out.transpose(1, 2).contiguous().view(batch, -1, self.h * self.d_k)
 return self.linear_out(out)


def patch(model, encoder):
 """Turns A1 on for one loaded encoder. Returns what it touched.

 `encoder` is 'phoneticxeus' or 'xeus', because the mechanism differs.
 """
 if encoder not in ('phoneticxeus', 'xeus'):
  raise ValueError(f'Unknown encoder {encoder}')
 bad = _rel_pos_instances(model)
 if bad:
  raise ValueError(f'A1 refuses: {len(bad)} relative-position attention instances ignore '
                   f'the scaled dot-product path, first {bad[:3]}')
 touched = []
 for name, module in model.named_modules():
  if not _is_plain(module):
   continue
  if encoder == 'phoneticxeus':
   if not hasattr(module, 'use_sdpa'):
    raise ValueError(f'{name} has no use_sdpa attribute; the vendored class is expected to carry it')
   module.use_sdpa = True
  else:
   if hasattr(module, FLAG):
    continue
   setattr(module, FLAG, module.forward)
   module.forward = _sdpa_forward.__get__(module, type(module))
  module.attn = None
  touched.append(name)
 if not touched:
  raise ValueError('A1 found no plain attention instance to patch')
 return {'encoder': encoder, 'instances': len(touched), 'names': touched}


def restore(model, encoder):
 """Puts the instances back, so one process can measure A0 and A1 in turn."""
 undone = 0
 for _, module in model.named_modules():
  if encoder == 'phoneticxeus':
   if _is_plain(module) and getattr(module, 'use_sdpa', False):
    module.use_sdpa = False
    undone += 1
  elif hasattr(module, FLAG):
   module.forward = getattr(module, FLAG)
   delattr(module, FLAG)
   undone += 1
 return undone


def self_check(heads=8, dim=256, time=37, seed=0):
 """Checks the replacement forward against the original on random inputs.

 Builds the pinned ESPnet class if it can be imported, so the comparison is
 against the code that actually runs, not against a stand-in.
 """
 torch.manual_seed(seed)
 try:
  from espnet.nets.pytorch_backend.transformer.attention import MultiHeadedAttention
  source = 'pinned ESPnet fork'
 except Exception:
  from pxeus.espnet_import.attention import MultiHeadedAttention
  source = 'vendored PhoneticXeus copy'
 layer = MultiHeadedAttention(heads, dim, 0.0).eval()
 x = torch.randn(2, time, dim)
 mask = torch.ones(2, 1, time, dtype=torch.bool)
 mask[1, :, time // 2:] = False
 with torch.no_grad():
  reference = layer(x, x, x, mask)
  kept = layer.attn
  bound = _sdpa_forward.__get__(layer, type(layer))
  produced = bound(x, x, x, mask)
 gap = float((reference - produced).abs().max())
 if not (kept is not None and tuple(kept.shape) == (2, heads, time, time)):
  raise ValueError('the original did not keep the attention map, so the comparison is not meaningful')
 if layer.attn is not None:
  raise ValueError('the replacement left an attention map behind')
 if gap > 2e-5:
  raise ValueError(f'the replacement disagrees with the original by {gap}')
 print(f'A1 self-check ok against the {source}: max absolute difference {gap:.2e}, '
       f'original kept {tuple(kept.shape)}, replacement kept nothing')
 return {'source': source, 'max_abs_difference': gap, 'kept_shape': list(kept.shape)}


if __name__ == '__main__':
 import json
 print(json.dumps(self_check(), indent=1))
