"""anndata read-compatibility shims.

`scanpy.pp.log1p` records `adata.uns["log1p"]["base"] = None`, which newer
anndata serialises to `.h5ad` with `encoding-type: "null"`. anndata < 0.12
(the newest release installable on Python 3.11) has no reader registered for
that spec and raises `IORegistryError` on `read_h5ad`. Importing this module
registers a no-op reader so those files load; it is a no-op when anndata
already knows the spec.
"""
from __future__ import annotations


def patch_null_reader() -> None:
    try:
        import h5py
        from anndata._io.specs import IOSpec
        from anndata._io.specs.registry import _REGISTRY
    except Exception:
        return

    null_spec = IOSpec("null", "0.1.0")
    if any(spec == null_spec for (_t, spec, _m) in _REGISTRY.read):
        return

    try:
        @_REGISTRY.register_read(h5py.Dataset, null_spec)
        def _read_null(_elem, _reader):  # noqa: ANN001
            return None
    except Exception:
        pass


patch_null_reader()
