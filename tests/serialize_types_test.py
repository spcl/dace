# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
import json
import tempfile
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


def test_plain_dace_load_tolerates_frozen_signature():
    source = dace.SDFG("frozen_signature").to_json()
    source["attributes"]["_frozen_signature"] = {"schema_version": 1, "args": []}
    with tempfile.TemporaryDirectory() as tmp_path:
        path = f"{tmp_path}/frozen_signature.sdfg"
        with open(path, "w") as handle:
            json.dump(source, handle)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            restored = dace.SDFG.from_file(path)

    assert "Unused properties: _frozen_signature" in {str(item.message) for item in caught}
    serialized = restored.to_json()
    assert "_frozen_signature" not in serialized["attributes"]
    json.dumps(serialized)


if __name__ == "__main__":
    test_serialize_int_float()
    test_serialize_list_int64()
    test_serialize_infinity()
    test_plain_dace_load_tolerates_frozen_signature()
