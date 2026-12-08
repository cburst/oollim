#!/usr/bin/env python3
"""X2. The pass over the corpus for the options that change the encoder run.

A1 and A3 change how the encoders compute, so their features have to be
produced again. A0, A2 and A4 do not, and `refit.py` covers those.

A1 sets a flag or binds a replacement forward on each attention instance. A3
pins the quantization engine to the one the protocol names, fbgemm, because the
default on this build is the unified x86 backend, and then replaces every linear
layer with its dynamically quantized form, which has to
happen on the parent because the quantizer returns a new module, and the hook
therefore acts on the outermost module of a pass and converts its whole subtree
before anything runs. Both record counts taken before and after, so the output
says what changed rather than what was seen.

The option is applied at run time, through a global forward pre-hook, so no
file that carries a provenance hash is edited. That is the same mechanism the
release uses to clear attention maps, and it is what the protocol requires of
A1. The hook acts on each attention instance the first time it is seen, which
is the only moment at which the instances exist, because the release scoring
call builds and discards the three encoders per utterance.

What is written is the pooled feature vector of each utterance, in the order the
release concatenates its blocks, plus the per-utterance sha256 of that vector.
Per-layer statistics and phone posteriors are not written: the options here do
not need them and the test module already saved them for the unmodified run.

The comparison against the unmodified features is a separate step, `--compare`,
which reads the store of the test module. For A1 the protocol fixes the
acceptance there: the features and the scores must not move by more than the
stated tolerance.
"""
import argparse, hashlib, json, sys, time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
# The same three entries the test module puts on the path, so the release code
# and the pinned ESPnet fork are the ones that run here too.
ESPNET = ROOT / 'speech/resources/source/wanchichen-espnet-5b52d57'
PXEUS = ROOT / 'speech/resources/phoneticxeus'
sys.path[:0] = [str(ROOT), str(ROOT / 'speech'), str(ESPNET), str(PXEUS), str(HERE)]
import machine
import manifests                                                             # noqa: E402
import options as O                                                          # noqa: E402

BLOCKS = ('xeus', 'xlsr', 'phoneticxeus', 'ipa')

# Blocks an option leaves exactly as the release computes them, so that a pass
# can be checked against the X4 store as it goes. From the per-phase receipts of
# RECEIPT-NOTE.md: A1 patches 19 attention instances in the xeus phase and 19 in
# the phonetic phase and none in the xlsr phase, which is a transformers model
# and outside the two modules A1 names. A3 reaches every linear layer everywhere,
# including 145 in xlsr, so it leaves nothing untouched. A5 windows every block,
# except on a recording shorter than its window, where it leaves all of them and
# the inheritance check covers that case separately.
UNTOUCHED_BY = {'A0': BLOCKS, 'A1': ('xlsr',), 'A3': (), 'A5': ()}

# The field each installer keeps its count in. One table, read by the progress
# line and by the refusal, so they cannot disagree. The progress line used to
# guess at 'patched' then 'quantized' and printed None for A3, whose field is
# layers_replaced, which made a correct run look like an unapplied one.
TOUCHED_FIELD = {'A0': None, 'A1': 'patched', 'A3': 'layers_replaced',
                 'A5': 'calls'}


def applied_count(option, seen):
 field = TOUCHED_FIELD.get(option, 'missing')
 if field == 'missing':
  raise ValueError(f'there is no touched-count field for {option} in this table, '
                   f'so neither the progress line nor the refusal can tell an '
                   f'applied option from an unapplied one')
 if field is None:
  return 'nothing to count'
 # A live runtime counts as it goes and a dict copy of its counters does not.
 # The release attention path filled seen['patched'] only when it was removed,
 # so on 4 December 2026 a whole smoke pass printed "instances touched 0" while
 # the record of that same pass wrote patched 114 and calls 114. A log saying
 # nothing was touched, beside a record saying 114 were, is read as the pass
 # having done nothing, which is the opposite of what happened. Any installer
 # that leaves its live object under _live is now read from it.
 live = seen.get('_live')
 if live is not None and hasattr(live, field):
  return int(getattr(live, field))
 return seen.get(field, 0)
ATTENTION_MODULES = ('espnet.nets.pytorch_backend.transformer.attention',
                     'pxeus.espnet_import.attention')
PLAIN = 'MultiHeadedAttention'
RELPOS = ('LegacyRelPositionMultiHeadedAttention', 'RelPositionMultiHeadedAttention')


def install_a1_release(repo_main='origin/main'):
 """A1 as the release implements it, for comparing the two implementations.

 This is not a ninth option. A1 is one option of amendment 3 and this is a
 second implementation of it, so the arm keeps its name and the record of the
 pass carries which implementation produced the features.

 The release's `oollim_app/attention_runtime.py` is read out of the committed
 upstream tree rather than imported from the working tree, because this branch
 does not carry that file. The blob is checked against the version the upstream
 release validated, so a figure cannot be attributed to code that was not the
 code under test.

 What differs from `install_a1`, read from both sources before either ran:

 - On a plain instance that carries a `use_sdpa` flag, `install_a1` sets the
   flag, so upstream's own scaled dot product path runs. This binds the
   release's own forward over it instead.
 - `install_a1` refuses a relative-position instance. This patches it, because
   the release computes the relative bias by hand.

 Returns the handle and the mutable record, matching the other installers.
 """
 import subprocess, tempfile, hashlib, importlib.util
 VALIDATED = '438d7937f'  # the blob in tag 0.4.1 and in the 0.5 main
 asked = f'{repo_main}:oollim_app/attention_runtime.py'
 got = subprocess.run(['git', 'rev-parse', asked], capture_output=True, text=True)
 blob = got.stdout.strip()
 # A failed rev-parse echoes the argument it could not resolve, so a bare read of
 # stdout reports a blob that is really the path. Measured: asking for a ref from
 # before the file existed returned 'HEAD:ooll' as the blob and the refusal named
 # a nonsense hash instead of the absent file.
 if got.returncode != 0 or len(blob) != 40 or any(c not in '0123456789abcdef' for c in blob):
  raise ValueError(
      f'{asked} does not resolve to a file. The release attention runtime has to '
      f'be read from a tree that holds it, and this branch does not carry that '
      f'file, so the upstream ref is the one to name')
 if not blob.startswith(VALIDATED):
  raise ValueError(
      f'the release attention runtime at {repo_main} has blob {blob[:9]} and the '
      f'version the release validated is {VALIDATED}. A comparison against code '
      f'other than the validated code would be attributed to the wrong path, so '
      f'this refuses rather than running')
 source = subprocess.run(['git', 'show', f'{repo_main}:oollim_app/attention_runtime.py'],
                         capture_output=True, text=True).stdout
 if 'scaled_dot_product_attention' not in source:
  raise ValueError('the release runtime read from git holds no call to scaled '
                   'dot product attention, so it is not the file meant')
 holder = tempfile.NamedTemporaryFile('w', suffix='.py', delete=False)
 holder.write(source); holder.close()
 spec = importlib.util.spec_from_file_location('release_attention_runtime', holder.name)
 release = importlib.util.module_from_spec(spec)
 spec.loader.exec_module(release)
 runtime = release.AttentionRuntime()
 runtime.__enter__()
 seen = {'option': 'A1', 'implementation': 'release',
         'runtime_blob': blob[:9], 'source_sha256': hashlib.sha256(source.encode()).hexdigest(),
         'patched': 0, 'calls': 0}

 class Handle:
  def remove(self):
   seen['patched'] = int(runtime.patched)
   seen['calls'] = int(runtime.calls)
   runtime.__exit__(None, None, None)

 # The counts are read at removal, because the release's object counts as it
 # goes and a count read before the pass would be zero.
 seen['_live'] = runtime
 return Handle(), seen


def install_a5(window_seconds):
 """Arm A5: fixed windows, through the module that carries the arithmetic.

 Returns the handle and record shape the other installers return, so the runner
 needs no special case. The record counts encoder calls that saw a window, which
 is what proves the arm was applied.
 """
 import windows as W
 state, close = W.install(window_seconds)

 class Handle:
  def remove(self):
   closed = close()
   state.update(closed)
   return None

 return Handle(), state


def install_a0():
 """The baseline, which changes nothing and says so.

 A0 is the release path run through this runner, with this thread count and
 these economies, which is what score_check.py calls a protocol-grade
 baseline. The handle is a stub so the caller needs no special case, and the
 record carries the same shape the other installers return, with zero touched,
 so a reader can tell a baseline from an option that failed to apply.
 """
 class Nothing:
  def remove(self):
   return None
 return Nothing(), {'option': 'A0', 'changed': 'nothing', 'patched': 0,
                    'baseline': True}


# The mark A1 leaves on a module it has walked, for the reason the hook gives.
A1_WALKED = '_x2_a1_walked'


def attention_is_patched(module):
 """Whether this instance carries A1's change, asked of the instance itself.

 The first form of A1 kept a set of `id(module)` instead. The release path
 frees every encoder after every utterance and an id is an address, so a new
 instance can land on the address of a freed one and read as already patched.
 The per-option identity proof measured it on 18 November 2026: over twenty
 recordings the call path patched 748 instances where 760 exist, twelve short,
 while the persistent path, which frees nothing, patched all 38 of its own. The
 option was silently not applied to 1.6 per cent of the instances it names, and
 the receipt said nothing, because a skip was counted the same as a success.

 The instance is the only thing that knows, so the instance is what is asked.
 Both forms the option can take are read: the flag of a model that has one, and
 the attribute the patch module binds when it replaces the forward.
 """
 import attention as A
 if getattr(module, 'use_sdpa', False) is True:
  return True
 return hasattr(module, A.FLAG)


def install_a1():
 """A global pre-hook that turns the scaled dot product path on, per instance.

 Refuses on a relative-position subclass, where the flag would be a silent
 no-op, exactly as the patch module does. Returns a dict the caller can read to
 see how many instances were touched, which is the only proof that the option
 was applied at all.
 """
 import torch
 import attention as A
 seen = {'patched': 0, 'refused': 0, 'already_patched': 0, 'models_walked': 0}

 def change(module):
  """Apply the option to one attention instance. True when it did."""
  name = type(module).__name__
  if type(module).__module__ not in ATTENTION_MODULES:
   return False
  if name in RELPOS:
   seen['refused'] += 1
   raise ValueError('A1 refuses: a relative-position attention instance would ignore '
                    'the scaled dot product path, so the option would look applied '
                    'while the maps were still materialized')
  if name != PLAIN:
   return False
  if attention_is_patched(module):
   seen['already_patched'] += 1
   return False
  if hasattr(module, 'use_sdpa'):
   module.use_sdpa = True
  else:
   setattr(module, A.FLAG, module.forward)
   module.forward = A._sdpa_forward.__get__(module, type(module))
  module.attn = None
  seen['patched'] += 1
  return True

 def pre_hook(module, args):
  # `args` is required by the hook signature of PyTorch and is unused here.
  #
  # The instances are changed from the pre-hook of a module above them and not
  # from their own. PyTorch binds `forward_call` before it runs the pre-hooks,
  # so an instance whose forward is replaced inside its own pre-hook still runs
  # the forward it was called with, and the replacement only reaches the next
  # call. The release path builds the encoder, runs one forward and frees it, so
  # for that path there is no next call and the replacement never ran at all.
  #
  # Measured, on 18 November 2026, both ways. A stand-in module patched in its
  # own pre-hook returned the original value on every call when a fresh
  # instance was built each time, and the patched value only from the second
  # call of a held instance. Patched from the pre-hook of its parent it
  # returned the patched value on the first call of a fresh parent.
  #
  # The same proof came from the identity of the two paths: with the change
  # applied from the instance's own pre-hook, the per-call path and the
  # persistent path agreed on the first recording of twenty and differed on the
  # other nineteen, in the xeus block alone, by up to 3.8e-06. The xeus
  # attention of this release has no flag to set, so it is the one that needs
  # the forward replaced, and the phonetic one has a flag that its forward
  # reads, which is why that block agreed.
  if type(module).__module__ in ATTENTION_MODULES:
   change(module)
   return None
  if getattr(module, A1_WALKED, False):
   return None
  # Everything under this module is marked, so the containers inside it do not
  # each walk their own subtree again.
  seen['models_walked'] += 1
  for child in module.modules():
   setattr(child, A1_WALKED, True)
   if child is not module:
    change(child)
  return None

 handle = torch.nn.modules.module.register_module_forward_pre_hook(pre_hook)
 return handle, seen


# The mark A3 leaves on a module it has walked. On the module and not in a set
# of addresses, for the reason the hook below gives.
A3_DONE = '_x2_a3_converted'


def quantize_in_place(root):
 """Converts every nn.Linear under `root` to its dynamically quantized form.

 The call has to receive the module whose children are to be converted, and it
 has to be in place. Two readings of the API were wrong and both were silent:

 Calling it on a single `nn.Linear` returns a plain `Linear`, not a quantized
 one, because the function converts the matching children of what it receives
 and a linear layer has no linear children. A first version of this module
 replaced each child that way, reported five replacements and changed the output
 by exactly zero.

 Without `inplace`, the converted tree is a new object and the parent of `root`
 keeps the old one, so the pass would still run unquantized.

 Checked on a module with five linear layers: plain five to zero, quantized zero
 to five, and the output moved by 5.06e-03.
 """
 import torch
 before = count_linear(root)
 if not before['plain']:
  return [], before, before
 torch.ao.quantization.quantize_dynamic(
     root, {torch.nn.Linear}, dtype=torch.qint8, inplace=True)
 after = count_linear(root)
 names = [name for name, module in root.named_modules()
          if isinstance(module, torch.ao.nn.quantized.dynamic.Linear)]
 return names, before, after


def count_linear(root):
 """How many linear layers are plain and how many are quantized, after a walk."""
 import torch
 plain = quantized = 0
 for _, module in root.named_modules():
  if isinstance(module, torch.ao.nn.quantized.dynamic.Linear):
   quantized += 1
  elif isinstance(module, torch.nn.Linear):
   plain += 1
 return {'plain': plain, 'quantized': quantized}


def install_a3():
 """A3 by replacement at the parent, with its own check that it happened.

 The hook fires for the outermost module of a forward pass first, so the whole
 subtree is converted before anything runs. A module already converted has no
 plain linear descendant left, so later calls find nothing to do.

 An earlier version of this function counted the linear layers a hook saw and
 called that "quantized", which would have produced the features of the
 unmodified release labelled as A3. The counts below are taken before and after
 the replacement, so the output says what changed rather than what was seen.
 """
 import torch
 # The protocol names the fbgemm engine for this path, and the default on this
 # build is x86, the unified backend. The engine is pinned here rather than
 # taken as it comes, because measuring on another engine in silence would give
 # figures for a path the protocol does not describe.
 supported = list(torch.backends.quantized.supported_engines)
 if 'fbgemm' not in supported:
  raise RuntimeError(
      f'A3 stops: the protocol names the fbgemm engine and this build supports '
      f'only {supported}. Measuring on another engine would not be the option '
      f'the protocol describes.')
 came_from = torch.backends.quantized.engine
 torch.backends.quantized.engine = 'fbgemm'
 seen = {'modules_converted': 0, 'layers_replaced': 0,
         'already_converted': 0,
         'linear_layers_named': 0, 'linear_layers_quantized': 0,
         'engine': torch.backends.quantized.engine,
         'engine_pinned_from': came_from,
         'engines_supported': supported,
         'before': None, 'after': None, 'first_names': []}

 def pre_hook(module, args):
  # `args` is required by the hook signature of PyTorch and is unused here.
  if isinstance(module, (torch.nn.Linear, torch.ao.nn.quantized.dynamic.Linear)):
   return None
  # Whether this module has been walked is kept on the module, not in a set of
  # id(module). A set of addresses was the first form here and in A1, and the
  # release path frees every encoder after every utterance: a new module lands
  # on the address of a freed one and is never converted, while the receipt
  # counts the skip as a success. A1 was measured 12 instances short of 760
  # that way on 18 November 2026. The flag below travels with the module, so a
  # freed address cannot speak for a module that is still there.
  if getattr(module, A3_DONE, False):
   seen['already_converted'] += 1
   return None
  replaced, before, after = quantize_in_place(module)
  setattr(module, A3_DONE, True)
  # Every visit is checked and not only the ones that replaced something. A
  # module whose linear layers are still plain is the failure this option can
  # have, and under the earlier form a module the hook skipped was never walked
  # at all, so nothing was checked for it. The check is cheap and it is the one
  # that would have caught the skipped modules.
  if after['plain']:
   raise ValueError(f'A3 left {after["plain"]} plain linear layers in '
                    f'{type(module).__name__} after replacing {len(replaced)} '
                    f'of the {before["plain"]} it names, so the option was only '
                    f'partly applied')
  if not replaced:
   return None
  seen['modules_converted'] += 1
  seen['layers_replaced'] += len(replaced)
  # The two totals the receipt has to carry: how many linear layers the option
  # named in what it was given, and how many came out quantized. They are
  # accumulated only on a visit that replaced something, because a later visit
  # to a child of an already converted module counts the same layers again.
  seen['linear_layers_named'] += before['plain']
  seen['linear_layers_quantized'] += after['quantized'] - before['quantized']
  if seen['before'] is None:
   seen['before'] = before
   seen['after'] = after
   seen['first_names'] = replaced[:5]
  return None

 handle = torch.nn.modules.module.register_module_forward_pre_hook(pre_hook)
 return handle, seen


def malloc_trimmer(enabled):
 """Returns freed glibc arenas to the kernel after each utterance.

 Taken from the test module, which measured why it is needed: the release call
 loads and deletes three encoders per utterance, PyTorch CPU tensors come from
 posix_memalign, and the freed weights stay in glibc arenas, so the resident set
 grows to roughly the sum of the three models. Trimming changes no value and
 only lowers the peak.
 """
 if not enabled:
  return lambda: None
 import ctypes
 try:
  libc = ctypes.CDLL('libc.so.6', use_errno=True)
  libc.malloc_trim.argtypes = [ctypes.c_size_t]
  libc.malloc_trim.restype = ctypes.c_int
  return lambda: libc.malloc_trim(0)
 except OSError:
  return lambda: None


def verify_once(enabled):
 """Hashes each asset once per process instead of once per utterance.

 Also taken from the test module, and for the reason its own cost note gives:
 the release call re-hashes the weights for every utterance, which is most of
 the time it spends. The key carries the resolved path, the device, the inode,
 the size and the modification time, so a file that changes under the process is
 hashed again.

 This is a deviation from the release behaviour in speed only, and the output
 records whether it was on.
 """
 stats = {'enabled': bool(enabled), 'calls': 0, 'misses': 0, 'bytes': 0}
 if not enabled:
  return stats
 import pronunciation.encoders as encoders
 import pronunciation.fusion as fusion
 original = encoders.sha256
 cache = {}

 def cached(path):
  q = Path(path)
  s = q.stat()
  key = (str(q.resolve()), s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns)
  stats['calls'] += 1
  if key not in cache:
   stats['misses'] += 1
   stats['bytes'] += s.st_size
   cache[key] = original(q)
  return cache[key]

 # Both modules resolve sha256 through the encoders module globals, so patching
 # these two names covers every caller, as the test module established.
 encoders.sha256 = cached
 fusion.sha256 = cached
 return stats


def build_scorer(extractor_json):
 """The scorer the release path uses, built as the test module builds it.

 `UnifiedScorer.__new__` leaves the instance without the fields the extraction
 reads, so they come from `configs/extractor.json`, which is also the file whose
 hash the test module records in its contract. Building it the same way is what
 makes a feature produced here comparable with the store that module wrote.
 """
 from pronunciation.fusion import UnifiedScorer
 meta = json.loads(Path(extractor_json).read_text())
 obj = UnifiedScorer.__new__(UnifiedScorer)
 obj.metadata = meta
 obj.blocks = meta['blocks']
 obj.widths = meta['block_widths']
 obj.width = sum(obj.widths[k] for k in obj.blocks)
 return obj, meta


def recheck_difference(stored, fresh):
 """Bit for bit, and the largest absolute difference when they are not equal.

 Returns 0.0 only for equality in every value. A tolerance here would defeat
 the purpose: the persistent path is claimed to change no feature, not to
 change it a little, and a drift that stayed under a tolerance is exactly the
 drift nobody would notice.
 """
 a = np.asarray(stored, dtype=np.float64)
 b = np.asarray(fresh, dtype=np.float64)
 if a.shape != b.shape:
  raise ValueError(f'a recheck compares one recording with itself and these have '
                   f'shapes {a.shape} and {b.shape}')
 return 0.0 if np.array_equal(a, b) else float(np.abs(a - b).max())


def self_check():
 """What this program can check of itself without a corpus: the recheck.

 The rest of the pass needs the models and the audio, so it is not checkable
 here. The recheck is the one control added for an option that leaves no block
 untouched, and a control that cannot report a difference is not a control.
 """
 rng = np.random.default_rng(0)
 v = rng.standard_normal(6161)
 if recheck_difference(v, v.copy()) != 0.0:
  raise AssertionError('two copies of one vector were read as different')
 moved = v.copy()
 moved[17] = np.nextafter(moved[17], np.inf)
 gap = recheck_difference(v, moved)
 if not gap > 0:
  raise AssertionError('a one bit difference read as no difference')
 # float32 is what the store holds, and a float32 one bit step has to be caught
 # too, since that is the width the vectors actually travel in.
 small = v.astype(np.float32)
 nudged = small.copy()
 nudged[3] = np.nextafter(nudged[3], np.float32(np.inf))
 if not recheck_difference(small, nudged) > 0:
  raise AssertionError('a one bit float32 difference read as no difference')
 try:
  recheck_difference(v, v[:-1])
 except ValueError:
  pass
 else:
  raise AssertionError('two lengths were compared without refusing')
 print(f'self-check ok: 4 cases, a one bit difference reads {gap:.3e} and two '
       f'lengths refuse')


def extract_one(scorer, audio, text, resources, expect_width=None):
 """One utterance, as a flat vector of the scorer width.

 The release call returns the vector with a leading batch dimension of one.
 Keeping that dimension made the comparison below broadcast every utterance
 against every other and report a difference of 33 where there was none, so the
 shape is flattened here and checked against the width the scorer declares.
 """
 vector, status = scorer.extract(str(audio), text, resources)
 # The dtype the release emits, not float32. The release concatenates the three
 # pooled blocks, which are float32, with the phone diagnostics, which
 # phone_features.phone_evidence computes and returns in float64, so numpy
 # promotes the whole vector to float64. Casting it to float32 here threw away
 # the extra precision of those 17 columns, and nothing else: the identity check
 # against the X4 store found the three encoder blocks equal to the bit and the
 # ipa block differing by up to 2.4e-07, which is half an ulp of float32 at that
 # scale. The store, rounded to float32, equalled this runner's output exactly.
 # So the difference was this cast and never the arithmetic.
 flat = np.asarray(vector, dtype=np.float64).reshape(-1)
 # `expect_width` is for a pass that computes one group of blocks at a time, by
 # restricting `scorer.blocks`. There the width is the group's and not the
 # scorer's, and defaulting to the scorer's would refuse every correct call.
 wanted = scorer.width if expect_width is None else int(expect_width)
 if flat.shape != (wanted,):
  raise ValueError(f'the release call returned {np.asarray(vector).shape}, which '
                   f'flattens to {flat.shape}, and the width expected here is '
                   f'{wanted}, from '
                   f'{"the scorer" if expect_width is None else "the block group"}')
 return flat, status


def install_e1_with_guard():
 """The release hook of this branch, plus a counter that proves it ran.

 Returns the two handles and the record. The record counts attention modules
 that still held a tensor in `attn` after the release hook had its turn, which
 has to be zero. The modules live only inside an extract call, so the count is
 taken during the pass rather than after it.
 """
 import torch
 from pronunciation.inference_memory import (install, ATTENTION_MODULES as E1_MODULES,
                                             ATTENTION_CLASSES as E1_CLASSES)
 e1 = install()
 seen = {'attention_forwards': 0, 'retained_after_e1': 0, 'hook': 'installed'}

 def counter(module, inputs, output):
  # `inputs` and `output` are required by the hook signature and unused here.
  if (type(module).__module__ in E1_MODULES
          and type(module).__name__ in E1_CLASSES):
   seen['attention_forwards'] += 1
   if isinstance(getattr(module, 'attn', None), torch.Tensor):
    seen['retained_after_e1'] += 1
  return None

 guard = torch.nn.modules.module.register_module_forward_hook(counter)
 return e1, guard, seen


def check_e1(seen, where):
 """Raises if any attention map survived, or if no attention ran at all."""
 if seen['attention_forwards'] == 0:
  raise ValueError(
      f'no attention module ran during {where}, so the E1 guard observed nothing '
      f'and cannot say whether the hook works. Either the module paths of this '
      f'build are not the ones E1 accepts, or no encoder was reached.')
 if seen['retained_after_e1']:
  raise ValueError(
      f"{seen['retained_after_e1']} of {seen['attention_forwards']} attention "
      f'modules still held a retained map after the release hook during {where}. '
      f'The protocol calls this the release with E1 applied, and it is not.')
 return {'attention_forwards': seen['attention_forwards'], 'retained_after_e1': 0,
         'e1_active': True}


def main():
 # Read before the parser is built, because the four required arguments are a
 # corpus and a store and the self-check needs none of them. Checking them first
 # would mean inventing paths to run a check about arithmetic.
 if '--self-check' in sys.argv[1:]:
  self_check()
  return 0
 ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
 ap.add_argument('--option', required=True)
 ap.add_argument('--manifest', type=Path, required=True)
 ap.add_argument('--corpus-root', default=None,
                 help='the work directory holding the corpus, when it cannot be '
                      'derived from the location of this file')
 ap.add_argument('--resources', type=Path, required=True)
 ap.add_argument('--output', type=Path, required=True)
 ap.add_argument('--limit', type=int, default=0)
 ap.add_argument('--threads', type=int, default=4)
 ap.add_argument('--extractor', type=Path, default=ROOT / 'configs/extractor.json',
                 help='The same pinned extraction metadata the test module uses')
 ap.add_argument('--verify-once', action='store_true',
                 help='Hash each asset once per process rather than once per utterance')
 ap.add_argument('--trim', action='store_true',
                 help='Call malloc_trim after each utterance to lower the resident peak')
 ap.add_argument('--compare', type=Path,
                 help='Store of the test module, to compare the features against')
 ap.add_argument('--window', type=float,
                 help='the window of arm A5, in seconds. Required for A5 and '
                      'refused for anything else')
 ap.add_argument('--inherit-shorter-than-the-window', action='store_true',
                 help='take the features of a recording no longer than the window '
                      'from the reference store instead of extracting them. They '
                      'are identical, which the GPU named on 13 November 2026 '
                      'records and which --prove-inheritance measures')
 ap.add_argument('--prove-inheritance', type=int, default=20,
                 help='how many short recordings to extract anyway and compare '
                      'with the store, to measure the inheritance rather than '
                      'assume it. Zero refuses to inherit at all')
 ap.add_argument('--reference-store', type=Path,
                 help='the X4 store, checked as the pass goes on the blocks this '
                      'option leaves alone. A difference stops the pass')
 ap.add_argument('--persistent', action='store_true',
                 help='hold the three encoders across calls instead of building '
                      'and discarding them inside each one. It changes no '
                      'feature, which results/persistent-identity.json proves, '
                      'and it needs --reference-store, which re-checks that as '
                      'the pass runs')
 ap.add_argument('--reference-every', type=int, default=200,
                 help='how often to make that check, in recordings')
 ap.add_argument('--reference-blocks', nargs='*',
                 help='override the blocks to check. Without it the blocks come '
                      'from the table in this module, which records why each '
                      'option leaves what it leaves')
 ap.add_argument('--cache', type=Path,
                 help='a directory holding one vector per recording, so a pass '
                      'interrupted after hours resumes instead of starting over. '
                      'Keyed by the option, the extractor and this source, and '
                      'refuses to mix a cache made by anything else')
 ap.add_argument('--release-attention', action='store_true',
                 help='apply A1 as the release implements it, reading '
                      'oollim_app/attention_runtime.py out of the committed '
                      'upstream tree, for comparing the two implementations. '
                      'Only with --option A1.')
 ap.add_argument('--not-a-measurement', metavar='REASON', default='',
                 help='run although the machine is shared, because the product '
                      'of the pass is wanted and its timing is not. Takes the '
                      'reason, which goes into the report, and marks the timings '
                      'as unusable so no projection can read them')
 ap.add_argument('--recheck-first-every', type=int, default=0, metavar='N',
                 help='the running control for an option that leaves no block '
                      'untouched: extract the first recording of the pass again '
                      'every N recordings, with the same held scorer, and stop '
                      'the pass if its vector is not bit for bit what it was. '
                      'It covers the whole vector rather than one block, and it '
                      'cannot see a difference constant from the second call on, '
                      'which is the question results/persistent-identity-by-option '
                      'answers')
 ap.add_argument('--self-check', action='store_true',
                 help='run the checks this program can make of itself and exit')
 ap.add_argument('--no-e1', action='store_true',
                 help='Leave the release memory hook out of this pass. Only for the '
                      'comparison that asks whether the hook changes the features, '
                      'never for a pass whose output is kept')
 a = ap.parse_args()
 # An argument contradiction, refused before anything is read from disk. The
 # identity of the persistent path is proved over twenty recordings and a pass
 # is of thousands, so the store is what re-checks it as the pass runs.
 if a.persistent and a.reference_store is None and not a.recheck_first_every:
  raise SystemExit('--persistent holds the three encoders across calls, and the '
                   'proof that it changes no feature is over twenty recordings. '
                   'A pass of thousands has to re-check it as it goes, by one of '
                   'two routes: --reference-store, which compares the blocks the '
                   'option leaves untouched against the release store, or '
                   '--recheck-first-every, which extracts the first recording of '
                   'the pass again and compares the whole vector with itself. An '
                   'option that leaves no block untouched has only the second, '
                   'and UNTOUCHED_BY is the table that says which is which.')
 if a.recheck_first_every and a.recheck_first_every < 1:
  raise SystemExit('--recheck-first-every counts recordings and %d is not a count'
                   % a.recheck_first_every)

 if a.option not in O.OPTIONS:
  raise ValueError(f'{a.option} is not an option of this module')
 spec = O.OPTIONS[a.option]
 if not spec.needs_extraction and a.option != 'A0':
  raise ValueError(f'{a.option} needs no new pass. Use refit.py for it.')

 # Judged before torch is imported and before any model is built, so a dirty
 # machine costs a tenth of a second instead of the setup of a pass it refuses.
 # The bypass is safe by construction rather than by discipline: it marks the
 # timings as not a measurement, and project_pass.py refuses to read a file so
 # marked, so a contaminated time cannot be used by accident.
 # Outside the bypass, because two runs of this module at once is a memory
 # problem whatever either of them is measuring. The first version of this put
 # the overlap guard inside the else, so a pass could still start beside
 # another pass, which is the very thing that drove the host to 106 MB free.
 machine.refuse_if_our_work_is_running('extract_option of ' + a.option)
 if a.not_a_measurement:
  print(f'the machine guard is bypassed: {a.not_a_measurement}', flush=True)
  print('the timings of this pass are not a measurement and are marked as such',
        flush=True)
 else:
  machine.refuse_unless_clean(f'the {a.option} pass')

 import torch
 torch.set_num_threads(a.threads)
 torch.set_num_interop_threads(a.threads)

 # Through manifests.py, which resolves a path written without a machine in it
 # and checks each file against the digest the manifest records. A committed
 # manifest carries the marker form and cannot be opened by a plain read.
 rows = manifests.load(a.manifest, a.corpus_root)
 rows = rows[:a.limit] if a.limit else rows

 # A3 is registered so that asking for it raises with the reason rather than
 # falling through to a generic message.
 installers = {'A0': install_a0, 'A1': install_a1, 'A3': install_a3}
 if a.release_attention:
  if a.option != 'A1':
   raise ValueError(f'--release-attention is the release implementation of A1 and '
                    f'{a.option} was asked for. The flag names an implementation '
                    f'of one option, not an option of its own.')
  installers['A1'] = install_a1_release
 if a.option == 'A5':
  if not a.window:
   raise ValueError('A5 is a window and needs --window in seconds. There is no '
                    'default, because a figure labelled A5 without a window says '
                    'nothing about which window produced it.')
  installers['A5'] = lambda: install_a5(a.window)
 elif a.window:
  raise ValueError(f'--window was given with {a.option}, which has no window. '
                   f'Either the option or the flag is wrong.')
 if a.option not in installers:
  raise ValueError(f'{a.option} is not applied by this script. '
                   f'Only {sorted(installers)} are.')
 handle, seen = installers[a.option]()
 e1_handle = e1_guard = e1_seen = None
 if not a.no_e1:
  e1_handle, e1_guard, e1_seen = install_e1_with_guard()

 hashing = verify_once(a.verify_once)
 trim = malloc_trimmer(a.trim)
 # The three encoders held across calls instead of built and discarded inside
 # every one of them. The release builds them per call on purpose, for an
 # application scoring one recording in 8 GB, and a pass is not that
 # application: the call split of this module measures the two builds at 2.96 s
 # and the phonetic one at 2.48 s, which a pass pays on every utterance for
 # nothing. persistent.py holds them and results/persistent-identity.json is the
 # proof that it changes no feature, over twenty recordings and every block,
 # with a one bit probe shown to be detected.
 #
 # Refused without a running re-check, because the proof above is of twenty
 # recordings and a pass is of 2,500. Two routes do it: the store, one recording
 # in every --reference-every, or the first recording of the pass extracted
 # again every --recheck-first-every, which is the only route open to an option
 # that leaves the store no untouched block to compare.
 persistent_state = persistent_close = persistent_record = None
 if a.persistent:
  import persistent as P
  persistent_state, persistent_close = P.install()
  # Which route re-checks it is read from the arguments rather than assumed to
  # be the store. The first version of this line printed the store's name
  # unconditionally, which raises for an option that has no store to use, and
  # that is exactly the case the second route exists for.
  how = []
  if a.reference_store is not None:
   how.append(f'against {a.reference_store.name} every {a.reference_every} '
              f'recordings')
  if a.recheck_first_every:
   how.append(f'by re-extracting the first recording every '
              f'{a.recheck_first_every}')
  print('the three encoders are held across calls, re-checked '
        + ' and '.join(how) + ' as the pass runs', flush=True)
 scorer, extractor_meta = build_scorer(a.extractor)
 print(f"scorer built from {a.extractor.name}, blocks {scorer.blocks}, "
       f"width {scorer.width}", flush=True)

 a.output.mkdir(parents=True, exist_ok=True)
 # A pass over the corpus is a time measurement, so the machine has to be clean
 # when it starts. The reading at the end is recorded and does not refuse.
 machine_before = (machine.conditions() if a.not_a_measurement
                   else machine.refuse_unless_clean(f'the {a.option} pass'))
 # The counters from the last check, not a level from the start of the pass.
 swap_counters = machine.swap_counters()
 pauses = []
 vectors, ids, failures, timings = [], [], [], []

 # A pass over 5,000 recordings takes about 29 hours at 21 s each, and it has to
 # stand aside for every measurement in the queue. Without a cache each
 # interruption would throw away everything done so far, so each vector is
 # written as it is produced and a later run skips what is already there.
 # The implementation belongs in the key, not only the option. A1 can now be
 # applied two ways, by this module's patch or by the released runtime, and both
 # run as --option A1 out of this same file. Without this field the two produce
 # an identical key, so pointing both at one cache would mix vectors from two
 # attention implementations and the comparison between them would read a
 # difference of zero: a figure proving equivalence by comparing a set against
 # itself. On 4 December 2026 that collision was only prevented by accident,
 # because adding the release installer changed runner_sha256; once both paths
 # ship in one file version the accident stops protecting anything.
 cache_key = {'option': a.option,
              'implementation': 'release' if a.release_attention else 'patch',
              'extractor_sha256': hashlib.sha256(
                  Path(a.extractor).read_bytes()).hexdigest(),
              'runner_sha256': hashlib.sha256(
                  Path(__file__).read_bytes()).hexdigest(),
              'e1_installed': not a.no_e1,
              'blocks': list(scorer.blocks), 'width': int(scorer.width)}
 cached_vectors = {}
 if a.cache:
  a.cache.mkdir(parents=True, exist_ok=True)
  key_path = a.cache / 'key.json'
  if key_path.exists():
   stored = json.loads(key_path.read_text())
   if stored != cache_key:
    differing = sorted(k for k in set(stored) | set(cache_key)
                       if stored.get(k) != cache_key.get(k))
    raise ValueError(
        f'the cache at {a.cache} was made under a different key, differing in '
        f'{differing}. Mixing vectors from two sources would produce a store '
        f'that no provenance describes, so the run refuses. Point --cache '
        f'somewhere else or delete it deliberately.')
  else:
   key_path.write_text(json.dumps(cache_key, indent=1, sort_keys=True) + '\n')
  for row in rows:
   one = a.cache / f"{row['recording_id']}.npz"
   if not one.exists():
    continue
   held = np.load(one, allow_pickle=False)
   if str(held['audio_sha256']) != row['audio_sha256']:
    raise ValueError(
        f"the cached vector of {row['recording_id']} was made from audio hashing "
        f"{str(held['audio_sha256'])[:12]} and the manifest says "
        f"{row['audio_sha256'][:12]}, so the cache and the corpus disagree")
   cached_vectors[row['recording_id']] = held['vector']
  if cached_vectors:
   print(f'{len(cached_vectors)} of {len(rows)} already in the cache, '
         f'{len(rows) - len(cached_vectors)} to do', flush=True)

 # The inheritance of arm A5, implemented and not only declared. These two
 # flags existed for several hours with no code behind them, which is worse than
 # their absence: a run asking to inherit would have extracted everything in
 # silence while its own help text said otherwise.
 inherit = {'enabled': bool(a.inherit_shorter_than_the_window),
            'window_seconds': a.window, 'inherited': [], 'proved': [],
            'extracted_because_longer': [], 'proof_differences': []}
 if inherit['enabled']:
  if not a.reference_store:
   raise ValueError('--inherit-shorter-than-the-window needs --reference-store, '
                    'since the features of a recording that is not extracted have '
                    'to come from somewhere')
  if not a.window:
   raise ValueError('--inherit-shorter-than-the-window needs --window, since '
                    'shorter than what is the whole question')
  if a.prove_inheritance <= 0:
   raise ValueError('--prove-inheritance 0 means inheriting without measuring '
                    'that the inheritance holds, which this runner refuses. The '
                    'GPU named on 13 November 2026 records the inheritance as '
                    'proved on twenty recordings per window.')
  without = [r['recording_id'] for r in rows if 'duration_s' not in r]
  if without:
   raise ValueError(f'{len(without)} rows carry no duration, for example '
                    f'{without[:3]}, so which of them are shorter than the '
                    f'window cannot be decided')
  short = [r for r in rows if r['duration_s'] <= a.window]
  if not short:
   raise ValueError(f'no recording of this manifest is at or under {a.window} s, '
                    f'so there is nothing to inherit and the flag is misleading')
  stride = max(1, len(short) // a.prove_inheritance)
  to_prove = {r['recording_id'] for r in short[::stride][:a.prove_inheritance]}
  inherit['proof_rule'] = (f'every {stride}th of the {len(short)} recordings at '
                           f'or under the window, first {a.prove_inheritance}')
  inherit['to_prove'] = sorted(to_prove)
  print(f"inheriting the {len(short) - len(to_prove)} recordings at or under "
        f"{a.window} s, extracting {len(to_prove)} of them to prove it, and "
        f"extracting the {len(rows) - len(short)} that are longer", flush=True)

 reference = None
 reference_checks = []
 if a.reference_store:
  blocks_to_check = tuple(a.reference_blocks) if a.reference_blocks is not None \
      else UNTOUCHED_BY.get(a.option, ())
  unknown = [b for b in blocks_to_check if b not in BLOCKS]
  if unknown:
   raise ValueError(f'{unknown} are not blocks of this scorer, which has {BLOCKS}')
  # The store serves two purposes and they are separated here: it is the source
  # the inheritance takes from, and it is what the periodic check compares the
  # untouched blocks against. A5 touches every block of a recording longer than
  # its window, so it has nothing to check periodically, and that must not stop
  # it from inheriting. The first version tied the two together and refused an
  # A5 pass that was otherwise correct.
  if not blocks_to_check and not inherit['enabled']:
   raise ValueError(
       f'{a.option} leaves no block exactly as the release computes it, by the '
       f'table in this module, and this pass inherits nothing, so the store has '
       f'no purpose here. Pass --reference-blocks explicitly if you mean to '
       f'check one anyway.')
  held = dict(np.load(a.reference_store / 'features.npz'))
  offsets, start = {}, 0
  for name in BLOCKS:
   offsets[name] = (start, start + held[name].shape[1])
   start += held[name].shape[1]
  reference = {'held': held, 'offsets': offsets,
               'order': {str(v): k for k, v in enumerate(held['recording_ids'])},
               'blocks': blocks_to_check}
  if blocks_to_check:
   print(f'checking {", ".join(blocks_to_check)} against '
         f'{a.reference_store.name} every {a.reference_every} recordings',
         flush=True)
  else:
   print(f'{a.reference_store.name} loaded as the source of the inheritance, '
         f'with no periodic check, since {a.option} leaves no block untouched',
         flush=True)

 started = time.time()
 first_again = None
 recheck_first = []
 seconds_rechecking = 0.0
 for i, r in enumerate(rows, 1):
  if r['recording_id'] in cached_vectors:
   vectors.append(cached_vectors[r['recording_id']])
   ids.append(r['recording_id'])
   continue
  if (inherit['enabled'] and r['duration_s'] <= a.window
          and r['recording_id'] not in inherit['to_prove']):
   # Taken from the store rather than computed. A recording no longer than the
   # window gives one window, so the windowing is the identity on it, which the
   # proof below measures on a sample of the same set.
   row_there = reference['order'].get(r['recording_id'])
   if row_there is None:
    raise ValueError(f"{r['recording_id']} is to be inherited and is not in the "
                     f'reference store')
   taken = np.concatenate([reference['held'][name][row_there]
                           for name in BLOCKS])
   if taken.shape != (scorer.width,):
    raise ValueError(f'the store gives {taken.shape} for '
                     f"{r['recording_id']} and the scorer is {scorer.width} wide")
   vectors.append(taken)
   ids.append(r['recording_id'])
   inherit['inherited'].append(r['recording_id'])
   continue
  # Timed per utterance and not only in total. A total divided by a count gives
  # a mean and no rate, so a projection from it cannot separate the fixed cost
  # of building and discarding three encoders from the cost of the audio, and
  # those two scale with different things over a corpus.
  one_started = time.perf_counter()
  try:
   vector, status = extract_one(scorer, r['audio_path'], r['reference_text'], a.resources)
  except Exception as exc:
   failures.append({'recording_id': r['recording_id'], 'error': repr(exc)})
   print(f"{i}/{len(rows)} {r['recording_id']} FAILED {exc!r}", flush=True)
   break
  elapsed = time.perf_counter() - one_started
  vectors.append(vector)
  ids.append(r['recording_id'])
  if a.cache:
   # Written before the next utterance starts, so an interruption costs one
   # utterance and never the hours before it.
   np.savez(a.cache / f"{r['recording_id']}.npz",
            vector=np.asarray(vector), audio_sha256=r['audio_sha256'])
  timings.append({'recording_id': r['recording_id'], 'seconds': elapsed,
                  'audio_seconds': r.get('duration_s'),
                  'position': i})
  # The running control for an option that leaves no block untouched. The
  # periodic check further down compares the untouched blocks against the
  # release store, and UNTOUCHED_BY gives A3 and A5 an empty tuple, so for them
  # that check has nothing to compare. What is still worth asking of a pass of
  # thousands is whether holding the encoders across all of them drifts
  # anything, and this asks it directly: the first recording of the pass is
  # extracted again by the same held scorer and has to come back bit for bit.
  #
  # Its limit, written here rather than discovered later: it cannot see a
  # difference that is constant from the second call onward, because it compares
  # a later call against the first call of the same process and not against a
  # fresh one. That is the persistent-against-per-call question, and it has its
  # own answer over twenty recordings with a one bit probe that detected, in
  # results/persistent-identity-by-option/.
  #
  # Its seconds are kept out of `timings`, because a recheck is not a recording
  # of the corpus and a rate that counted it would be the rate of neither.
  if a.recheck_first_every:
   if first_again is None:
    first_again = {'recording_id': r['recording_id'], 'row': r,
                   'vector': np.asarray(vector).copy()}
   if (i - 1) % a.recheck_first_every == 0 or i == len(rows):
    recheck_started = time.perf_counter()
    again, _ = extract_one(scorer, first_again['row']['audio_path'],
                           first_again['row']['reference_text'], a.resources)
    seconds_rechecking += time.perf_counter() - recheck_started
    gap = recheck_difference(first_again['vector'], again)
    recheck_first.append({'recording_id': first_again['recording_id'],
                          'at_position': i, 'max_abs_difference': gap})
    print(f'  recheck at {i}: {first_again["recording_id"]} differs by {gap:.3e}',
          flush=True)
    if gap > 0:
     raise ValueError(
         f'{first_again["recording_id"]} was extracted again at position {i} by '
         f'the same held scorer and its vector differs from the first reading by '
         f'{gap:.3e}. The persistent path is supposed to change no feature, so '
         f'the pass stops rather than write thousands of vectors from encoders '
         f'that have drifted.')
  # (i - 1) % every, not i % every. With every equal to one, i % 1 is always
  # zero and never one, so the condition fired only on the last recording: a
  # run asked to check every recording checked one, and I reported it as twenty.
  # The modulo-one case is where the "every Nth" idiom breaks.
  if inherit['enabled']:
   if r['recording_id'] in inherit['to_prove']:
    # Extracted although it could have been inherited, and compared with what it
    # would have inherited. This is the measurement the inheritance rests on.
    row_there = reference['order'][r['recording_id']]
    theirs = np.concatenate([reference['held'][name][row_there]
                             for name in BLOCKS])
    gap = float(np.abs(np.asarray(vector, dtype=np.float64)
                       - np.asarray(theirs, dtype=np.float64)).max())
    inherit['proved'].append(r['recording_id'])
    inherit['proof_differences'].append({'recording_id': r['recording_id'],
                                         'max_abs_difference': gap})
    if gap > 0:
     raise ValueError(
         f"{r['recording_id']} is {r['duration_s']:.2f} s, at or under the "
         f'window of {a.window} s, so the windowing should be the identity on '
         f'it, and it differs from the store by {gap:.3e}. Every inherited '
         f'recording of this pass rests on that being nil, so the pass stops.')
   elif r['duration_s'] > a.window:
    inherit['extracted_because_longer'].append(r['recording_id'])
  if (reference is not None and reference['blocks']
          and ((i - 1) % a.reference_every == 0 or i == len(rows))):
   row_there = reference['order'].get(r['recording_id'])
   if row_there is None:
    raise ValueError(f"{r['recording_id']} is not in the reference store, so the "
                     f'check cannot be made on it')
   for name in reference['blocks']:
    low, high = reference['offsets'][name]
    theirs = reference['held'][name][row_there]
    gap = float(np.abs(np.asarray(vector[low:high], dtype=np.float64)
                       - np.asarray(theirs, dtype=np.float64)).max())
    reference_checks.append({'recording_id': r['recording_id'], 'block': name,
                             'position': i, 'max_abs_difference': gap})
    if gap > 0:
     raise ValueError(
         f"the {name} block of {r['recording_id']} differs from the reference "
         f'store by {gap:.3e}, and {a.option} does not touch that block. Either '
         f'the option reaches further than the table in this module says, or the '
         f'store and this runner disagree. The pass stops here rather than '
         f'writing features nobody can place.')
  trim()
  # Between utterances and after the trim, which is where this process is small
  # enough that stepping aside actually returns memory to the machine.
  if a.not_a_measurement:
   swap_counters, paused = machine.stand_aside_if_needed(
       swap_counters, lambda message: print(f'  PAUSE: {message}', flush=True))
   if paused:
    paused['after_utterance'] = i
    pauses.append(paused)
  if i % 25 == 0 or i == len(rows):
   print(f"{i}/{len(rows)}  {(time.time()-started)/i:.2f} s per utterance  "
         f"instances touched {applied_count(a.option, seen)}", flush=True)
 handle.remove()
 if not a.no_e1:
  e1_guard.remove()
  e1_handle.remove()

 # The refusal cost_run.py has carried since the dead apply_option was found,
 # and phase_run.py gained later. This script is the one that produced the
 # committed features, and it did not have it: an option that never reached the
 # model writes the release's features under that option's name, and the only
 # trace would have been a zero in a field nobody reads.
 if a.option != 'A0' and ids:
  # The same table the progress line reads, so the two cannot disagree.
  field = TOUCHED_FIELD.get(a.option, 'missing')
  if field in (None, 'missing'):
   raise ValueError(f'there is no touched-count field for {a.option} in '
                    f'TOUCHED_FIELD, so this refusal cannot tell an applied '
                    f'option from an unapplied one. Add it before running it.')
  touched = int(seen.get(field, 0)) if field else 0
  if touched <= 0:
   raise ValueError(
       f'{a.option} reports {touched} for {field} after {len(ids)} utterances, '
       f'so it never reached the model and these features are the unmodified '
       f'release under another name. Record: '
       f'{ {k: v for k, v in seen.items() if not isinstance(v, set)} }')

 if persistent_close is not None:
  # The close refuses a pass that built nothing or avoided nothing, which is
  # right for a pass of thousands and wrong for one that extracted a single
  # recording, where there was nothing to reuse. So the refusal stands when
  # there was something to reuse and is recorded otherwise.
  extracted_here = len(ids) - len(inherit['inherited'])
  try:
   persistent_record = persistent_close()
  except ValueError as problem:
   if extracted_here > 1:
    raise
   persistent_record = {'not_exercised': str(problem),
                        'extracted_in_this_run': extracted_here}
  persistent_close = None

 features = np.stack(vectors) if vectors else np.zeros((0, 0), np.float64)
 report = {'schema_version': 'x2-option-features-v1', 'option': a.option,
           'title': spec.title,
           # spec.mechanism describes this module's patch, and a release pass is
           # a second implementation of the same option, not a ninth option, so
           # it has no spec of its own to read. Until 4 December 2026 the record
           # of a release pass therefore said the release had set a flag on our
           # vendored class and bound our replacement forward, which is our
           # mechanism and not the one that ran. The committed record is what
           # showed it.
           'mechanism': (
               "the release's own oollim_app/attention_runtime.py, read out of "
               "the committed upstream tree, checked against the blob the release "
               "validated, and entered as a context manager so its forward is "
               "bound over the attention classes it reaches. This module's patch "
               "is not applied, and the mechanism it would have used is the "
               "'mechanism' of option A1 in options.py"
               if a.release_attention else spec.mechanism),
           'implementation': 'release' if a.release_attention else 'patch',
           'manifest': str(a.manifest), 'utterances': len(ids),
           'failures': failures,
           # This note used to say the instance count undercounts by an
           # unknown amount, because the release call builds and discards the
           # three encoders per utterance and `id(module)` is reused after
           # collection. That was true and it was the wrong conclusion: the
           # undercount was not a counting problem, it was the option not
           # being applied to those instances. Both A1 and A3 asked a set of
           # addresses whether they had done their work, and both have been
           # changed to ask the module. The count is now a count.
           'applied': {k: (len(v) if isinstance(v, set) else v)
                       for k, v in seen.items()},
           'applied_note': 'the count is of instances the option reached, and the '
                           'already_patched and already_converted fields beside it '
                           'are instances that already carried the change, so a '
                           'figure that is short says so',
           'environment': O.environment(),
           'extractor_sha256': hashlib.sha256(Path(a.extractor).read_bytes()).hexdigest(),
           'verify_once': hashing, 'trim': bool(a.trim),
           'persistent': persistent_record,
           'machine_before': machine_before,
           'machine_after': machine.conditions(),
           'timings_are_not_a_measurement': bool(a.not_a_measurement),
           'not_a_measurement_reason': a.not_a_measurement or None,
           'cache': str(a.cache) if a.cache else None,
           'cache_key': cache_key,
           'inheritance': {k: (len(v) if isinstance(v, list) and k in
                                ('inherited', 'proved',
                                 'extracted_because_longer') else v)
                           for k, v in inherit.items()},
           'inheritance_detail': {'inherited': inherit['inherited'],
                                  'proof_differences': inherit['proof_differences']},
           'reference_store': str(a.reference_store) if a.reference_store else None,
           'reference_checks': reference_checks,
           # Counted over the recordings this run encoded and not over the
           # manifest. A resumed pass takes most of its vectors from the cache
           # and the periodic check only runs on a recording it encodes, so the
           # old count said 13 expected beside 1 performed and read like eleven
           # twelfths of a guard had gone missing. On the release pass of
           # 4 December 2026 it did exactly that, and the other twelve were
           # missing from the count. They were in the pass this one resumed, which
           # was stopped by a card swap before it wrote a record.
           'reference_checks_expected': (
               len(reference['blocks'])
               * (1 + (max(len(timings), 1) - 1) // a.reference_every)
               if reference else 0),
           'reference_checks_note': (
               'the periodic check runs only on a recording this run encoded, so '
               'the expected count is over those and not over the manifest. A '
               'recording taken from the cache was checked, if at all, by the run '
               'that encoded it. A non-zero gap raises and ends the pass, so a '
               'resumed pass that reached its end is evidence that the checks of '
               'the run before it found no difference, even where that run wrote '
               'no record'),
           'reference_blocks_checked': list(reference['blocks']) if reference else [],
           'taken_from_the_cache': len(cached_vectors),
           'extracted_in_this_run': len(timings),
           'pauses': pauses,
           'seconds_paused': sum(x['seconds'] for x in pauses),
           'recheck_first_every': a.recheck_first_every,
           'recheck_first': recheck_first,
           'seconds_rechecking': round(seconds_rechecking, 1),
           'recheck_first_note': (
               'the first recording of this run extracted again by the same held '
               'scorer, every N recordings and at the end, compared bit for bit '
               'with its first vector. It is the running control for an option '
               'that leaves no block for the store check to compare, and a '
               'non-zero difference ends the pass. It does not see a difference '
               'constant from the second call onward, which is what '
               'results/persistent-identity-by-option measures. Its seconds are '
               'not in the timings, so they are not in the rate'),
           'timings': timings,
           'seconds_per_utterance': (sum(x['seconds'] for x in timings)
                                     / len(timings)) if timings else None,
           'first_utterance_seconds': timings[0]['seconds'] if timings else None,
           'timing_note': ('the first utterance carries the cold page cache and '
                           'is reported separately rather than dropped, since '
                           'dropping it would be a choice made inside the data'),
           'e1': (check_e1(e1_seen, f'the feature pass of {a.option}')
                  if ids and not a.no_e1 else None),
           'e1_installed': not a.no_e1,
           'e1_absent_note': ('this pass ran with the release memory hook left out. '
                              'Its output exists to be compared against a pass that '
                              'had it and must not be used as features')
                             if a.no_e1 else None,
           'seconds': round(time.time() - started, 1)}

 if a.compare and len(ids):
  other = dict(np.load(a.compare / 'features.npz'))
  order = {str(v): k for k, v in enumerate(other['recording_ids'])}
  reference = np.concatenate([other[b] for b in BLOCKS], 1)
  rows_there = np.array([order[i] for i in ids])
  subset = reference[rows_there]
  if features.shape != subset.shape:
   raise ValueError(f'the option store is {features.shape} and the reference subset is '
                    f'{subset.shape}. Subtracting them would broadcast and compare '
                    f'different utterances.')
  gap = np.abs(features.astype(np.float64) - subset.astype(np.float64))
  # Per block as well as overall. A single maximum over 6,161 columns hides
  # which encoder differs, and the four blocks come from four different places,
  # so the answer to whether a store can stand in for a pass is per block.
  by_block, start = {}, 0
  for name in BLOCKS:
   width = other[name].shape[1]
   piece = gap[:, start:width + start]
   mine = features[:, start:width + start]
   theirs = subset[:, start:width + start]
   by_block[name] = {
       'width': int(width),
       'max_abs_difference': float(piece.max()),
       'bitwise_identical': bool(np.array_equal(mine, theirs)),
       'utterances_identical': int((piece.max(axis=1) == 0).sum()),
       'columns_that_differ': int((piece > 0).any(axis=0).sum())}
   start += width
  if start != features.shape[1]:
   raise ValueError(f'the blocks sum to {start} columns and the store holds '
                    f'{features.shape[1]}, so the split by block is wrong and '
                    f'every per-block figure would be attributed to the wrong '
                    f'encoder')
  report['comparison'] = {'store': str(a.compare), 'utterances': len(ids),
                          'max_abs_difference': float(gap.max()),
                          'bitwise_identical': bool(np.array_equal(
                              features, reference[rows_there])),
                          'utterances_identical': int((gap.max(axis=1) == 0).sum()),
                          'by_block': by_block,
                          'recording_ids': list(ids)}
  print(f"comparison against {a.compare.name}: max abs difference "
        f"{report['comparison']['max_abs_difference']:.3e}, "
        f"{report['comparison']['utterances_identical']} of {len(ids)} identical", flush=True)
  for name, row in by_block.items():
   print(f"  {name:14} width {row['width']:5d}  max {row['max_abs_difference']:.3e}  "
         f"identical {row['utterances_identical']}/{len(ids)}  "
         f"columns differing {row['columns_that_differ']}", flush=True)

 # Written in the shape of the X4 store as well as flat: one array per block,
 # which is what refit.py indexes and what makes an option store usable in
 # place of the release one. The flat array stays for the comparisons that
 # already read it.
 by_block, start = {}, 0
 for name in scorer.blocks:
  width = scorer.widths[name]
  by_block[name] = features[:, start:start + width]
  start += width
 if start != features.shape[1]:
  raise ValueError(f'the blocks sum to {start} columns and the store holds '
                   f'{features.shape[1]}, so splitting it by block would file '
                   f'each one under the wrong name')
 np.savez_compressed(a.output / f'features-{a.option}.npz',
                     recording_ids=np.array(ids), features=features, **by_block)
 (a.output / f'extract-{a.option}.json').write_text(
     json.dumps(report, indent=1, sort_keys=True, default=str) + '\n')
 print(f"\nwritten: {a.output / f'features-{a.option}.npz'}")


if __name__ == '__main__':
 main()
