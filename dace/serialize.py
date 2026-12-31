# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
import copy
import enum
import json
import pydoc
import warnings
from dataclasses import is_dataclass

import numpy as np
import sympy

import dace.dtypes
from dace import attr_enum, config
from dace.utils import until


class SerializableObject:
    json_obj = {}
    typename = None

    def __init__(self, json_obj={}, typename=None):
        self.json_obj = json_obj
        self.typename = typename

    def to_json(self):
        retval = self.json_obj
        retval["dace_unregistered"] = True
        return retval

    @staticmethod
    def from_json(json_obj, context=None, typename=None):
        return SerializableObject(json_obj, typename)


class NumpySerializer:
    """Helper class to load/store numpy arrays from JSON."""

    @staticmethod
    def from_json(json_obj, context=None):
        if json_obj is None:
            return None
        if json_obj["type"] != "ndarray":
            raise TypeError("Object is not a numpy ndarray")

        if "dtype" in json_obj:
            return np.array(json_obj["data"], dtype=json_obj["dtype"])

        return np.array(json_obj["data"])

    @staticmethod
    def to_json(obj):
        if obj is None:
            return None

        try:
            dtype_json = dace.dtypes.dtype_to_typeclass(obj.dtype.type).to_json()
        except KeyError:
            dtype_json = str(obj.dtype)

        return {"type": "ndarray", "data": obj.tolist(), "dtype": dtype_json}


_DACE_SERIALIZE_TYPES = {
    # Define these manually, so dtypes can stay independent
    "opaque": dace.dtypes.opaque,
    "pointer": dace.dtypes.pointer,
    "vector": dace.dtypes.vector,
    "callback": dace.dtypes.callback,
    "struct": dace.dtypes.struct,
    "ndarray": NumpySerializer,
    "DebugInfo": dace.dtypes.DebugInfo,
    "string": dace.dtypes.string,
    "bool_": dace.dtypes.bool,
    "pyobject": dace.dtypes.pyobject,
    # All classes annotated with the make_properties decorator will register
    # themselves here.
}


def get_serializer(type_name):
    type_name = until(type_name, ".")
    if type_name in _DACE_SERIALIZE_TYPES:
        return _DACE_SERIALIZE_TYPES[type_name]

    # Also try each of the basic types
    basic_dtypes = {v.to_string(): v for v in dace.dtypes.dtype_to_typeclass().values()}
    if type_name in basic_dtypes:
        return basic_dtypes[type_name]

    raise KeyError(
        f'Serializer for type "{type_name}" was not found. Object type does not support serialization. '
        "Please implement serialization by decorating the class with ``@serializable``."
    )


# Decorator for objects that should be serializable, but don't call
# make_properties
def serializable(cls):
    _DACE_SERIALIZE_TYPES[cls.__name__] = cls
    return cls


def to_json(obj):
    if obj is None:
        return None
    elif hasattr(obj, "to_json"):
        # If the object knows how to convert itself, let it. By calling the
        # method directly on the type, this works for both static and
        # non-static implementations of to_json.
        return type(obj).to_json(obj)
    elif type(obj) in {bool, int, float, list, dict, str}:
        # Some types are natively understood by JSON
        return obj
    elif isinstance(obj, np.ndarray):
        # Special case for external structures (numpy arrays)
        return NumpySerializer.to_json(obj)
    elif type(obj).__name__ == "SymExpr":
        from dace import symbolic

        return symbolic.serialize_symbolic(obj)
    elif isinstance(obj, sympy.Basic):
        from dace import symbolic

        return symbolic.serialize_symbolic(obj)
    elif is_dataclass(obj):
        # Serialize dataclass as a dictionary
        retval = {"type": type(obj).__name__}
        for field in obj.__dataclass_fields__.values():
            value = getattr(obj, field.name)
            # A frozen dataclass holds sequences as (hashable) tuples, which JSON stores as lists
            retval[field.name] = [to_json(v) for v in value] if isinstance(value, tuple) else to_json(value)
        return retval
    elif isinstance(obj, attr_enum.ExtensibleAttributeEnum):
        if obj._is_template:
            # Store the full dataclass representation for templates
            return {"type": f"{obj.__class__.__name__}.{obj._name_}"}
        elif is_dataclass(obj._value_):
            # Store the full dataclass representation for instances
            retval = to_json(obj._value_)
            retval["type"] = f"{obj.__class__.__name__}.{obj._name_}"
            return retval
        else:
            # Store just the name of this key
            return obj._name_
    elif isinstance(obj, enum.Enum):
        # Store just the name of this key
        return obj._name_
    else:
        # If not available, go for the default str() representation
        return str(obj)


def _resolve_serializer(typename, obj):
    """
    Finds the class that can deserialize ``obj``. A type that is not registered yet, because its
    module was not imported, is imported from the ``classpath`` field of ``obj`` if there is one
    (as for library nodes).

    :param typename: The value of the object's ``type`` field.
    :param obj: The serialized object, consulted for a ``classpath`` fallback.
    :return: The registered serializer.
    :raises KeyError: If the type is unknown and no importable ``classpath`` names it.
    """
    try:
        return get_serializer(typename)
    except KeyError:
        classpath = obj.get("classpath") if isinstance(obj, dict) else None
        if not classpath:
            raise
        located = pydoc.locate(classpath)
        if located is None:
            raise
        # Importing the module registered the type
        return get_serializer(typename)


def from_json(obj, context=None, known_type=None):
    if not isinstance(obj, dict):
        if known_type is not None:
            # For enums, resolve using the type if known
            if issubclass(known_type, enum.Enum) and isinstance(obj, str):
                return known_type[obj]
            if issubclass(known_type, attr_enum.ExtensibleAttributeEnum) and isinstance(obj, str):
                return known_type[obj]
            # If we can, convert from string
            if isinstance(obj, str):
                if hasattr(known_type, "from_string"):
                    return known_type.from_string(obj)
        if isinstance(obj, list):
            return [from_json(o, context) for o in obj]
        # Otherwise we don't know what to do with this
        return obj
    attr_type = None
    if "attributes" in obj:
        tmp = obj["attributes"]
        if isinstance(tmp, dict):
            if "type" in tmp:
                attr_type = tmp["type"]
        else:
            # The object was consumed previously
            try:
                obj["type"]
            except KeyError:
                return tmp
            # If a type is available, the parent element must also be parsed accordingly

    try:
        t = obj["type"]
    except KeyError:
        t = attr_type

    if known_type is not None and t is not None and t != known_type.__name__:
        raise TypeError("Type mismatch in JSON, found " + t + ", expected " + known_type.__name__)

    if t:
        # Two failures used to share one handler, which is what made a bad parse surface as nonsense
        # far away: an unparsable shape became a placeholder, the Subset holding it became one too,
        # then the Memlet, then the whole block, and the load finally died on "Expected
        # ControlFlowBlock, got SerializableObject" -- naming neither the real error nor where it was.
        try:
            serializer = _resolve_serializer(t, obj)
        except KeyError as ex:
            # UNREGISTERED type: exactly what the placeholder is for (see the ``deserialize_exception``
            # config text -- "e.g., due to missing library node"). Keeping the raw JSON lets an SDFG
            # carrying a third-party node still round-trip through a build that never defined it.
            if config.Config.get_bool("testing", "deserialize_exception"):
                raise
            warnings.warn(f"Failed to deserialize element, {type(ex).__name__}: {ex}")
            return SerializableObject.from_json(obj, context=context, typename=t)

        # REGISTERED type: this build knows how to read it, so a raised exception is a genuine parse
        # failure on data we understand. Substituting a placeholder here is silent corruption, so
        # report it where it happened, with the type that failed and the original error chained.
        try:
            if is_dataclass(serializer):
                # Special case for dataclasses
                field_values = {}
                for field in serializer.__dataclass_fields__.values():
                    if field.name in obj:
                        field_values[field.name] = from_json(obj[field.name], context, known_type=field.type)
                return serializer(**field_values)
            return serializer.from_json(obj, context=context)
        except Exception as ex:
            # A note rather than a rewrap: reconstructing the type would break every exception whose
            # constructor takes more than a message (InvalidSDFGError wants the SDFG and a block id),
            # and callers already catch these by type. Not ``add_note``: that is 3.11+, and on 3.10 it
            # raised an AttributeError here that replaced the parse failure it was annotating.
            ex.__dict__.setdefault("__notes__", []).append(f"while deserializing a {t}")
            raise

    # No type was found, so treat this as a regular dictionary
    return {from_json(k, context): from_json(v, context) for k, v in obj.items()}


def loads(*args, context=None, **kwargs):
    loaded = json.loads(*args, **kwargs)
    return from_json(loaded, context)


def dumps(*args, readable=False, **kwargs):
    if readable:
        return json.dumps(*args, default=to_json, indent=2, **kwargs)
    return json.dumps(*args, default=to_json, indent=None, separators=(",", ":"), **kwargs)


def load(*args, context=None, **kwargs):
    loaded = json.load(*args, **kwargs)
    return from_json(loaded, context)


def dump(obj, fp, *args, readable=False, **kwargs):
    # One write of ``dumps``' text, the same characters ``json.dump`` streams: ``json.dump`` always encodes with the
    # pure-Python encoder, one ``fp.write`` per token (millions for a large SDFG, each through gzip), while ``dumps``
    # uses the C encoder when there is no indent.
    fp.write(dumps(obj, *args, readable=readable, **kwargs))


def all_properties_to_json(object_with_properties):
    save_all_fields = config.Config.get_bool("testing", "serialize_all_fields")
    retdict = {}
    for x, v in object_with_properties.properties():
        if not save_all_fields:
            is_default = v == x.default
            if isinstance(is_default, np.ndarray):
                is_default = np.all(is_default)
            if is_default:  # Skip default fields
                continue
        if not x.serialize_if(object_with_properties):
            continue
        retdict[x.attr_name] = x.to_json(v)

    return retdict


def deepcopy_returns_itself(value) -> bool:
    """True where ``copy.deepcopy(value) is value``, so the copy can be skipped."""
    return value is None or type(value) in (bool, int, float, str)


def set_properties_from_json(object_with_properties, json_obj, context=None, ignore_properties=None):
    ignore_properties = ignore_properties or set()
    try:
        attrs = json_obj["attributes"]
    except KeyError:
        attrs = json_obj

    # Membership, not a raised KeyError per absent property: a Tasklet leaves most of its ~20 unwritten.
    properties = object_with_properties.__properties__
    unknown_names = [name for name in attrs if name not in properties]
    for prop_name, prop in properties.items():
        if prop_name in ignore_properties:
            continue

        if prop_name in attrs:
            val = attrs[prop_name]
            if isinstance(val, dict):
                val = prop.from_json(val, context)
            else:
                try:
                    val = prop.from_json(val, context)
                except TypeError as err:
                    # TODO: This seems to be called both from places where the
                    # dictionary has been fully deserialized, and on raw json
                    # objects. In the interest of time, we're not failing here, but
                    # should untangle this eventually
                    warnings.warn(
                        f"Failed to parse object {val} for property {prop_name} of type {prop}. Error was: {err}"
                    )
                    raise
        else:
            # Allow a property to not be set if it has a default value
            # TODO: is this really the job of serialize?
            default = prop.default
            if default is not None:
                # Prevent shared mutable defaults from being aliased across deserialized objects.
                val = default if deepcopy_returns_itself(default) else copy.deepcopy(default)
            elif prop.allow_none:
                val = None
            else:
                raise KeyError(
                    "Missing property for object of type " + type(object_with_properties).__name__ + ": " + prop_name
                )

        setattr(object_with_properties, prop_name, val)

    # Ignore all metadata "properties" saved for editing
    remaining_properties = {
        name for name in unknown_names if name not in ignore_properties and not name.startswith("_meta")
    }
    if len(remaining_properties) > 0:
        # TODO: elevate to error once #28 is fixed.
        warnings.warn("Unused properties: {}".format(", ".join(sorted(remaining_properties))))
