# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
import importlib
import json

import pytest

import dace
from dace import data as dt

replace_utils = importlib.import_module("dace.sdfg.replace")


def test_nonmaterial_and_token_defaults():
    for desc in (dt.NonMaterial(), dt.Token()):
        assert isinstance(desc, dt.NonMaterial)
        assert isinstance(desc, dt.Data)
        assert desc.shape == (1,)
        assert desc.transient is True
        assert desc.total_size == 0
        assert desc.total_size_in_bytes == 0
        assert desc.strides == []
        assert desc.offset == [0]
        assert desc.start_offset == 0
        assert desc.alignment == 0
        assert desc.optional is False
        assert desc.pool is False
        assert desc.may_alias is False
        assert desc.sizes() is None

    token = dt.Token()
    assert token.of is None
    assert token.reason is dt.TokenReason.SIDE_EFFECT
    assert [reason.name for reason in dt.TokenReason] == ["SIDE_EFFECT", "WAR", "WAW"]


def test_invalid_construction_and_signature_arguments():
    with pytest.raises(TypeError):
        dt.Token(transient=False)
    with pytest.raises(TypeError):
        dt.Token(of=1)
    with pytest.raises(TypeError):
        dt.Token(reason="WAR")

    wrong_type = dt.Scalar(dace.int32).to_json()
    with pytest.raises(TypeError):
        dt.NonMaterial.from_json(wrong_type)
    with pytest.raises(TypeError):
        dt.Token.from_json(wrong_type)

    token = dt.Token()
    with pytest.raises(NotImplementedError):
        token.as_arg(name="token")
    with pytest.raises(NotImplementedError):
        token.as_python_arg(name="token")


def test_clone_and_equivalence():
    token = dt.Token(
        of="A",
        reason=dt.TokenReason.WAR,
        dtype=dace.float64,
        storage=dace.StorageType.CPU_Heap,
        location={"rank": "1"},
        lifetime=dace.AllocationLifetime.Persistent,
    )
    cloned = token.clone()
    assert cloned is not token
    assert cloned.of == "A"
    assert cloned.reason is dt.TokenReason.WAR
    assert cloned.dtype == dace.float64
    assert cloned.storage is dace.StorageType.CPU_Heap
    assert cloned.location == {"rank": "1"}
    assert cloned.lifetime is dace.AllocationLifetime.Persistent
    assert cloned.transient is True
    assert cloned.total_size == 0
    assert token.is_equivalent(cloned)
    assert cloned.is_equivalent(token)
    assert not token.is_equivalent(dt.Token(of="B", reason=dt.TokenReason.WAR, dtype=dace.float64))
    assert not token.is_equivalent(dt.Token(of="A", reason=dt.TokenReason.WAW, dtype=dace.float64))
    assert not token.is_equivalent(dt.NonMaterial(dtype=dace.float64))

    nonmaterial = dt.NonMaterial(location={"rank": "2"})
    nonmaterial_clone = nonmaterial.clone()
    assert nonmaterial_clone is not nonmaterial
    assert nonmaterial.is_equivalent(nonmaterial_clone)
    assert nonmaterial_clone.location == {"rank": "2"}


def test_add_datadesc_excludes_token_from_signature():
    sdfg = dace.SDFG("token_descriptor_registration")
    sdfg.add_array("A", [1], dace.int32)
    token = dt.Token(of="A", reason=dt.TokenReason.WAR)

    assert sdfg.add_datadesc("ordering", token) == "ordering"
    assert sdfg.arrays["ordering"] is token
    assert "ordering" not in sdfg.arglist()
    assert list(sdfg.arglist()) == ["A"]


def test_sdfg_json_roundtrip_preserves_token_metadata():
    sdfg = dace.SDFG("token_descriptor_json")
    sdfg.add_array("A", [1], dace.float64)
    sdfg.add_datadesc("write_after_write", dt.Token(of="A", reason=dt.TokenReason.WAW, dtype=dace.float64))
    sdfg.add_datadesc("side_effect", dt.Token())
    sdfg.add_state("state", is_start_block=True)

    serialized = json.loads(json.dumps(sdfg.to_json()))
    restored = dace.SDFG.from_json(serialized)

    token = restored.arrays["write_after_write"]
    assert type(token) is dt.Token
    assert token.of == "A"
    assert token.reason is dt.TokenReason.WAW
    assert token.dtype == dace.float64
    assert token.transient is True
    assert token.shape == (1,)
    assert token.total_size == 0

    side_effect = restored.arrays["side_effect"]
    assert type(side_effect) is dt.Token
    assert side_effect.of is None
    assert side_effect.reason is dt.TokenReason.SIDE_EFFECT


def test_container_rename_updates_only_token_references():
    sdfg = dace.SDFG("token_descriptor_rename")
    sdfg.add_array("A", [1], dace.int32)
    token = dt.Token(of="A", reason=dt.TokenReason.WAR)
    structure = dt.Structure({}, name="A")
    sdfg.add_datadesc("ordering", token)
    sdfg.add_datadesc("unrelated_structure", structure)

    sdfg.replace("A", "renamed_A")
    assert token.of == "renamed_A"
    assert structure.name == "A"

    sdfg.replace_dict({"renamed_A": "final_A"})
    assert token.of == "final_A"
    assert structure.name == "A"

    replace_utils.replace_datadesc_names(sdfg, {"final_A": "last_A"})
    assert token.of == "last_A"
    assert structure.name == "A"
    assert "last_A" in sdfg.arrays


if __name__ == "__main__":
    test_nonmaterial_and_token_defaults()
    test_invalid_construction_and_signature_arguments()
    test_clone_and_equivalence()
    test_add_datadesc_excludes_token_from_signature()
    test_sdfg_json_roundtrip_preserves_token_metadata()
    test_container_rename_updates_only_token_references()
