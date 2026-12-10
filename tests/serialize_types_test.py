# Copyright 2019-2021 ETH Zurich and the DaCe authors. All rights reserved.
import json
import warnings

import numpy as np

import dace
from dace.properties import ListProperty, Property, make_properties
from dace.serialize import all_properties_to_json, set_properties_from_json


@make_properties
class MyObject:
    float_prop = Property(dtype=float, default=0.0)

    def __init__(self, p: float):
        super().__init__()
        self.float_prop = p

    def to_json(self):
        return all_properties_to_json(self)

    @staticmethod
    def from_json(json_obj, context=None):
        ret = MyObject(0.0)
        set_properties_from_json(ret, json_obj, context=context)
        return ret


@make_properties
class MyListObject:
    list_prop = ListProperty(element_type=int)

    def __init__(self, p):
        super().__init__()
        self.list_prop = p

    def to_json(self):
        return all_properties_to_json(self)

    @staticmethod
    def from_json(json_obj, context=None):
        ret = MyListObject([])
        set_properties_from_json(ret, json_obj, context=context)
        return ret


def test_serialize_int_float():
    obj = MyObject(1.0)
    assert obj.float_prop == 1.0
    json_obj = obj.to_json()
    # Force casting to int
    json_obj["float_prop"] = int(json_obj["float_prop"])
    obj = MyObject.from_json(json_obj)
    assert obj.float_prop == 1.0


def test_serialize_list_int64():
    obj = MyListObject([])
    obj.list_prop.append(np.int64(2))
    assert obj.list_prop == [2]
    json_obj = obj.to_json()

    obj = MyListObject.from_json(json.loads(json.dumps(json_obj)))
    assert obj.list_prop == [2]


def test_serialize_infinity():

    @dace.program
    def reduction_infinity_1(a: dace.float64[3]):
        return a.max()

    sdfg = reduction_infinity_1.to_sdfg()
    json_string = json.dumps(sdfg.to_json())
    assert json_string.find("Infinity") == -1

    @dace.program
    def reduction_infinity_2(a: dace.float64[3]):
        return np.max(a)

    sdfg = reduction_infinity_1.to_sdfg()
    json_string = json.dumps(sdfg.to_json())
    assert json_string.find("Infinity") == -1


def test_keys_no_property_consumes_are_reported_unless_ignored_or_metadata():
    loaded = MyObject(0.0)
    json_obj = {"float_prop": 1.5, "stray": 1, "_meta_note": "editor", "skipped": 2}

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        set_properties_from_json(loaded, json_obj, ignore_properties={"skipped"})

    assert [str(w.message) for w in caught] == ["Unused properties: stray"]
    assert loaded.float_prop == 1.5


def test_tasklets_missing_a_code_property_do_not_share_its_default():
    json_obj = {"type": "Tasklet", "label": "t", "attributes": {"label": "t", "code": {"string_data": "b = a"}}}
    default = dace.sdfg.nodes.Tasklet.__properties__["code_global"].default

    first = dace.serialize.from_json(json_obj)
    second = dace.serialize.from_json(json_obj)

    assert first.code_global is not second.code_global
    assert first.code_global is not default and second.code_global is not default
    assert first.code_global.as_string == default.as_string
    assert first.code_global.language == dace.dtypes.Language.CPP


def test_legacy_dependency_serialization_is_fixed_point():
    sdfg = dace.SDFG("legacy_dependency_roundtrip")
    state = sdfg.add_state()
    producer = state.add_tasklet("producer", {}, {}, "pass")
    consumer = state.add_tasklet("consumer", {}, {}, "pass")
    state.add_nedge(producer, consumer, dace.Memlet())

    first_save = sdfg.to_json()
    second_save = dace.SDFG.from_json(first_save).to_json()

    assert json.dumps(first_save, sort_keys=True) == json.dumps(second_save, sort_keys=True)


def test_dependency_roundtrip_keeps_an_ordering_only_tasklet_inside_its_map():
    sdfg = dace.SDFG("map_dependency_roundtrip")
    sdfg.add_array("A", [4], dace.float64)
    state = sdfg.add_state()
    second, entry, exit_node = state.add_mapped_tasklet(
        "second", {"i": "0:4"}, {}, "out = 2.0", {"out": dace.Memlet("A[i]")}, external_edges=True
    )
    first = state.add_tasklet("first", {}, {}, "pass")
    order = state.add_tasklet("order", {}, {}, "pass")
    state.add_nedge(entry, first, dace.Memlet())
    state.add_nedge(first, order, dace.Memlet())
    state.add_nedge(order, second, dace.Memlet())

    first_save = sdfg.to_json()
    loaded = dace.SDFG.from_json(first_save)
    second_save = loaded.to_json()

    assert json.dumps(first_save, sort_keys=True) == json.dumps(second_save, sort_keys=True)
    loaded.validate()


if __name__ == "__main__":
    test_serialize_int_float()
    test_serialize_list_int64()
    test_serialize_infinity()
    test_keys_no_property_consumes_are_reported_unless_ignored_or_metadata()
    test_tasklets_missing_a_code_property_do_not_share_its_default()
    test_legacy_dependency_serialization_is_fixed_point()
    test_dependency_roundtrip_keeps_an_ordering_only_tasklet_inside_its_map()
