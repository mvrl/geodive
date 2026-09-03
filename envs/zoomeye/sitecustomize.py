"""Provide the Python compatibility hook required by the vLLM subprocess."""

import array


if not hasattr(array.array, "__class_getitem__"):
    _BaseArray = array.array

    class _GenericArray(_BaseArray):
        @classmethod
        def __class_getitem__(cls, item):
            return cls

    array.array = _GenericArray

