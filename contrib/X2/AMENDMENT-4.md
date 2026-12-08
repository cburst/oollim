## Amendment 4, 11 November 2026

Recorded before any X2 measurement. It makes the description of arm A1 exact
and records a guard that the protocol did not mention. No target, no arm and no
measure changes.

### How A1 is applied, by encoder

PhoneticXeus. A1 sets `use_sdpa` to True on the instances of the vendored
`pxeus.espnet_import.attention.MultiHeadedAttention` after the model is loaded.
The protocol already says the path exists, and two details are worth recording.
`use_sdpa` is the last keyword parameter of the constructor, after `qk_norm`,
`use_flash_attn`, `causal` and `cross_attn`, and the vendored E-Branchformer
builder passes its arguments positionally only as far as `use_flash_attn`, so
nothing in the release turns the flag on. In `forward` the scaled dot product
branch is tested before the flash attention branch, so the flag takes
precedence over flash attention. On the measuring host `flash_attn_interface`
is not importable, so the flash path is inactive in any case.

XEUS. The `MultiHeadedAttention` of the pinned ESPnet fork at
`espnet.nets.pytorch_backend.transformer.attention` carries no scaled dot
product path at all. A1 therefore binds a replacement `forward` to its
instances, which calls `torch.nn.functional.scaled_dot_product_attention` and
leaves `attn` as None. The replacement was compared with the original of the
pinned fork on random inputs, with a padding mask, before any measurement. The
maximum absolute difference of the output is 1.3e-07, the original keeps a
tensor of shape (2, 8, 37, 37) and the replacement keeps nothing.

### The guard

Both attention modules define `LegacyRelPositionMultiHeadedAttention` and
`RelPositionMultiHeadedAttention`. Both override `forward` and neither consults
`use_sdpa`, so setting the flag on one of them would be a silent no-op: A1
would look applied while the attention probabilities were still materialized.
The patch therefore refuses to run if any instance of those two classes is
present, rather than proceeding.

The refusal is a guard and not an expected path. Both encoders are configured
with `attention_layer_type: selfattn`, `pos_enc_layer_type: conv` and
`rel_pos_type: latest`, and with `selfattn` the vendored builder instantiates
the plain class. The guard is there because the signature default of that
builder is `rel_selfattn`, so a different configuration would change the class
without any other sign.

### Measurement

A0 and A1 are measured in the same process. The patch is reversible and
`restore` puts the instances back, so the two arms see the same loaded weights.

### Open item

The PhoneticXeus flag path has not yet been compared numerically against its
own unpatched forward. That comparison runs with the A1 measurements and is
reported with them. The XEUS comparison above is already done.
