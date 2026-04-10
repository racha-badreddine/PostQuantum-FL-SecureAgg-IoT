# SecAgg Python bindings package.
# Import the ctypes wrapper; it will silently set is_available()=False
# if the shared library has not been built yet.
from SecAgg.python_bindings.secagg_ctypes import SecAggSimulator, is_available

__all__ = ["SecAggSimulator", "is_available"]
