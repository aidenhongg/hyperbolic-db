hdb_index Python bindings

This crate provides Python bindings for the `hdb_index` Rust crate via PyO3/maturin.

Build and install (recommended using `maturin`):

```bash
cd crates/hdb_index-python
maturin develop --release
```

Then in Python:

```py
import hdb_index
idx = hdb_index.PyHdbIndex()
idx.add([0.1, 0.2, 0.3])
```
