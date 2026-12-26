from speech.pronunciation.reference_lookup import lookup, expand, predict
from speech.pronunciation.text_reference import text_to_phones


def test_default_and_strict():
    d = {'un':['AH1','N'], 'smokers':['S','M','OW1','K','ER0','Z']}
    phones, info = lookup('Unsmokers',d)
    assert phones == d['un'] + d['smokers']
    assert info['sensitivity_only'] and info['inferred'][0]['parts']==['un','smokers']
    assert lookup('Unsmokers',d,strict=True)==text_to_phones('Unsmokers',d)
    d['unsmokers']=['AH0']
    assert lookup('Unsmokers',d)[0]==['AH0']


def test_numbers():
    assert expand('21st')==['twenty','first']
    assert expand('1,205.4%')=='one thousand two hundred five point four percent'.split()
    assert not expand('11st')


def test_suffixes_and_compounds():
    d={'box':['S'],'cat':['T'],'dog':['G'],'rain':['N'],'coat':['T']}
    assert lookup("box’s cat's dog's raincoat",d)[0]=='S IH0 Z T S G Z N T'.split()


def test_offline_prediction_and_review():
    assert predict('hello')==('HH','EH1','L','OW0')
    _,info=lookup('xenolinguistics xxx AP',{})
    assert info['inferred'][0]['method']=='g2p'
    assert not info['complete'] and info['unknown_words']==['xxx','ap']
