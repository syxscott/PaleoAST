from __future__ import annotations

import pickle

from paleoast_agent.errors import AgentError


def test_agent_error_pickle_round_trip_preserves_fields() -> None:
    original = AgentError(
        "registry_io_error",
        "Could not update registry",
        details={"path": "registry.json"},
        retryable=True,
        traceback="Traceback (most recent call last):\n...",
    )

    restored = pickle.loads(pickle.dumps(original))

    assert isinstance(restored, AgentError)
    assert restored.code == original.code
    assert restored.message == original.message
    assert restored.details == original.details
    assert restored.retryable is True
    assert restored.traceback == original.traceback
    assert str(restored) == str(original)
