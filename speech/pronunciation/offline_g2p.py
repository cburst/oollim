"""Greedy CPU inference for the g2p-en checkpoint. See g2p_data/NOTICE.txt."""
from functools import lru_cache
from pathlib import Path
import hashlib
import io
import re

SHA = 'b8af35e4596d8dd5836dfd3fe9b2ba4f97b9c311efe8879544cbcfcbd566d8c6'
VOCAB = ('_ ? <s> </s> AA0 AA1 AA2 AE0 AE1 AE2 AH0 AH1 AH2 AO0 AO1 AO2 '
         'AW0 AW1 AW2 AY0 AY1 AY2 B CH D DH EH0 EH1 EH2 ER0 ER1 ER2 EY0 EY1 '
         'EY2 F G HH IH0 IH1 IH2 IY0 IY1 IY2 JH K L M N NG OW0 OW1 OW2 OY0 '
         'OY1 OY2 P R S SH T TH UH0 UH1 UH2 UW UW0 UW1 UW2 V W Y Z ZH').split()


@lru_cache(maxsize=1)
def weights():
    import numpy as np
    data = (Path(__file__).parent/'g2p_data/checkpoint20.npz').read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA:
        raise ValueError('G2P checkpoint checksum mismatch')
    with np.load(io.BytesIO(data), allow_pickle=False) as archive:
        return dict(archive)


@lru_cache(maxsize=4096)
def predict(word):
    if not re.fullmatch('[a-z]{3,32}', word):
        return ()
    import numpy as np
    w = weights()

    def step(stage, idx, state):
        def project(key, vec):
            return w[stage+'_w_'+key] @ vec + w[stage+'_b_'+key]
        a = project('ih', w[stage+'_emb'][idx])
        b = project('hh', state)
        n = len(state)
        gates = 1 / (1 + np.exp(-(a[:2*n] + b[:2*n])))
        candidate = np.tanh(a[2*n:] + gates[:n]*b[2*n:])
        return gates[n:]*state + (1-gates[n:])*candidate

    state = np.zeros(w['enc_w_hh'].shape[1], dtype=np.float32)
    for letter in word:
        state = step('enc', ord(letter)-ord('a')+3, state)
    state = step('enc', 2, state)
    result = []
    idx = 2
    for _ in range(20):
        state = step('dec', idx, state)
        idx = int((w['fc_w'] @ state + w['fc_b']).argmax())
        if idx == 3:
            return tuple(result) if any(p.endswith('1') for p in result) else ()
        if idx < 4:
            return ()
        result.append(VOCAB[idx])
    return ()
