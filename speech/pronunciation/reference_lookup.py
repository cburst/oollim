"""Flexible inference only. Keep original character offsets and raw transcript."""
import re
import unicodedata
from .text_reference import text_to_phones
from .offline_g2p import predict, SHA

VERSION = 'flexible-en-v2'
TOKEN = re.compile(r"[0-9]+(?:,[0-9]{3})*(?:\.[0-9]+)?(?:[a-zA-Z]+)?%?(?![^\W_])|[^\W_]+(?:['’][^\W_]+)*")
SMALL = 'zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen'.split()
TENS = 'zero ten twenty thirty forty fifty sixty seventy eighty ninety'.split()
ORD = dict(zip('one two three four five six seven eight nine ten eleven twelve'.split(),
               'first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth'.split()))


def number(n):
    if n < 20:
        return [SMALL[n]]
    if n < 100:
        return [TENS[n//10]] + ([SMALL[n%10]] if n%10 else [])
    for value, label in ((1000000,'million'),(1000,'thousand'),(100,'hundred')):
        if n >= value:
            return number(n//value) + [label] + (number(n%value) if n%value else [])


def expand(word):
    match = re.fullmatch(r'([0-9]{1,9})(?:\.([0-9]+))?(st|nd|rd|th|s|k|%)?', word.replace(',', ''))
    if not match:
        return []
    digits, fraction, suffix = match.groups()
    n = int(digits)
    result = [SMALL[int(i)] for i in digits] if digits.startswith('0') else number(n)
    if fraction:
        if suffix not in (None,'%'):
            return []
        result += ['point'] + [SMALL[int(i)] for i in fraction]
    if suffix == '%':
        result.append('percent')
    elif suffix == 'k':
        result.append('thousand')
    elif suffix == 's':
        if not 20 <= n <= 90 or n%10:
            return []
        result[-1] = result[-1][:-1]+'ies'
    elif suffix:
        expected = 'th' if n%100 in (11,12,13) else {1:'st',2:'nd',3:'rd'}.get(n%10,'th')
        if suffix != expected:
            return []
        last = result[-1]
        result[-1] = ORD.get(last, last[:-1]+'ieth' if last.endswith('y') else last+'th')
    return result


def parts(word, dictionary):
    options = set()
    for i in range(2,len(word)-1):
        a,b = word[:i],word[i:]
        if a not in dictionary or b not in dictionary:
            continue
        if ((a in ('un','non','pre','mis','anti','over','under','re','dis') and len(b)>=4)
                or min(len(a),len(b))>=4):
            options.add((a,b))
    return next(iter(options)) if len(options)==1 else ()


def lookup(text, dictionary, strict=False):
    if strict:
        return text_to_phones(text,dictionary)
    if not isinstance(text,str) or not text.strip():
        raise ValueError('reference_text is required')
    evidence,unknown,phones = [],[],[]
    count = 0
    for m in TOKEN.finditer(text):
        count += 1
        raw = m.group()
        word = unicodedata.normalize('NFKC',raw).lower().replace('’',"'")
        if word in dictionary:
            phones.extend(dictionary[word])
            continue
        folded = ''.join(c for c in unicodedata.normalize('NFD',word) if not unicodedata.combining(c))
        tokens = expand(word)
        method = 'number'
        if not tokens and folded in dictionary:
            tokens,method = [folded],'accent_fold'
        if not tokens and re.fullmatch('[a-z]+',folded):
            tokens,method = list(parts(folded,dictionary)),'decomposition'
        seq = []
        if tokens and all(t in dictionary for t in tokens):
            seq = [p for t in tokens for p in dictionary[t]]
        elif word.endswith("'s") and word[:-2] in dictionary:
            stem = word[:-2]
            root = dictionary[stem]
            if root[-1] in ('S','Z','SH','ZH','CH','JH'):
                suffix = ['IH0','Z']
            elif root[-1] in ('P','T','K','F','TH'):
                suffix = ['S']
            else:
                suffix = ['Z']
            seq = list(root) + suffix
            method, tokens = 'possessive', [stem, "'s"]
        elif (not tokens and not re.fullmatch('x+|unk|inaudible|unintelligible',folded)
              and not (raw.isupper() and len(raw)<=5)):
            method = 'g2p'
            seq = list(predict(folded))
        if not seq:
            method = 'review'
            unknown.append(word)
            phones.append('<UNKNOWN:'+word+'>')
        else:
            phones.extend(seq)
        evidence.append(dict(start=m.start(),end=m.end(),word=raw,method=method,
                             parts=tokens,phones=seq))
    if not count:
        raise ValueError('reference_text has no words')
    return phones,dict(words=count,unknown_words=unknown,complete=not unknown,
                       normalization=VERSION,inferred=evidence,sensitivity_only=bool(evidence),
                       g2p_sha256=SHA if any(e['method']=='g2p' for e in evidence) else None)
