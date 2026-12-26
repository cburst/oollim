import sys
from types import SimpleNamespace
import pytest
from oollim_app.common import OollimError, platform_check
from oollim_app.cuda_runtime import require_cuda


def test_cuda_targets():
    platform_check('Linux', 'x86_64', cuda=True)
    platform_check('Windows', 'AMD64', cuda=True)
    with pytest.raises(OollimError):
        platform_check('Darwin', 'arm64', cuda=True)


def test_no_silent_cpu_fallback(monkeypatch):
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: False)))
    with pytest.raises(OollimError, match='CUDA device unavailable'):
        require_cuda()
