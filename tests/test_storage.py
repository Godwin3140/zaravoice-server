import pytest

from conftest import make_preset, make_voice
from server.errors import ApiError
from server.storage import Store


def test_paths_are_per_user(tmp_path):
    s = Store(tmp_path)
    assert s.voice_dir("alice", "v1") == tmp_path / "users" / "alice" / "voices" / "v1"
    for bad in ("..", "../bob", "a/b", "", "a b", "x" * 65):
        with pytest.raises(ApiError):
            s.user_dir(bad)
        with pytest.raises(ApiError):
            s.voice_dir("alice", bad)


def test_live_voice_ownership(tmp_path):
    s = Store(tmp_path)
    make_voice(tmp_path, "alice", "v1")
    make_preset(tmp_path, "test_preset")
    key, d, _ = s.live_voice("alice", "v1")
    assert key == "u/alice/v1" and d == tmp_path / "users" / "alice" / "voices" / "v1"
    with pytest.raises(ApiError) as e:
        s.live_voice("bob", "v1")                    # another user's voice: does not exist for bob
    assert e.value.code == "VOICE_NOT_FOUND"
    key, _, m = s.live_voice("bob", "test_preset")    # presets are for everyone
    assert key == "p/test_preset" and m["test"]


def test_not_ready(tmp_path):
    s = Store(tmp_path)
    make_voice(tmp_path, "alice", "v2", status="processing")
    with pytest.raises(ApiError) as e:
        s.live_voice("alice", "v2")
    assert e.value.code == "VOICE_NOT_READY"


def test_delete_removes_model_and_sample(tmp_path):
    s = Store(tmp_path)
    d = make_voice(tmp_path, "alice", "v1")
    assert s.delete_voice("bob", "v1") is False and d.exists()   # bob cannot delete alice's voice
    assert s.delete_voice("alice", "v1") is True
    assert not d.exists()
    assert s.list_voices("alice") == []


def test_list_only_own(tmp_path):
    s = Store(tmp_path)
    make_voice(tmp_path, "alice", "v1")
    make_voice(tmp_path, "bob", "v9")
    assert [m["voice_id"] for m in s.list_voices("alice")] == ["v1"]
    assert s.list_voices("carol") == []
