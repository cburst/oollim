import pytest
from oollim_app.ensemble import combine,open_scores

def test_scores(monkeypatch):
    import sys,types
    scores={'accuracy':40,'prosodic':0,'fluency':60}
    def assess(samples,text,**kwargs):
        assert kwargs==dict(lang='en',acoustic=False,transcription=False,prosody=False)
        return {'scores':scores}
    monkeypatch.setitem(sys.modules,'openpronounce',types.SimpleNamespace(__version__='1.1.0',assess=assess))
    o=dict(accuracy=10.2,prosody=3.55,fluency=4)
    paired=combine(o,open_scores([], 'sample')['scores'])
    assert paired['accuracy']['equal_mean']==71
    assert paired['prosody']['equal_mean']==17.75
    assert paired['fluency']['equal_mean']==50
    for bad in [None,True,float('nan'),float('inf')]:
        with pytest.raises(ValueError):
            combine(o,dict(scores,prosodic=bad))
