import pytest

from paleoast_agent.errors import AgentError
from paleoast_agent.jsoncodec import dumps_canonical, loads_strict


def test_strict_json_rejects_nonstandard_nan():
    with pytest.raises(AgentError) as caught:
        loads_strict('{"value": NaN}')
    assert caught.value.code == "invalid_json"


def test_strict_json_rejects_exponent_overflow():
    with pytest.raises(AgentError) as caught:
        loads_strict('{"value":1e400}')
    assert caught.value.code == "invalid_json"


def test_canonical_json_sorts_keys():
    assert dumps_canonical({"b": 1, "a": 2}) == '{"a":2,"b":1}'
