use pyo3::prelude::*;
use std::sync::Arc;

use ::hdb_index::HdbIndex;
use ::hdb_index::search::HnswAdapter;

/// Python wrapper around `HdbIndex`.
#[pyclass]
pub struct PyHdbIndex {
    inner: Arc<HdbIndex>,
}

#[pymethods]
impl PyHdbIndex {
    #[new]
    fn new() -> Self {
        Self { inner: Arc::new(HdbIndex::new()) }
    }

    fn add(&self, spatial: Vec<f32>) -> PyResult<usize> {
        let v = lorentz_vec::LorentzVec::<f32>::from_spatial(&spatial);
        Ok(self.inner.add(v))
    }

    fn remove(&self, id: usize) -> PyResult<()> {
        self.inner.remove(id).map_err(|e| pyo3::exceptions::PyValueError::new_err(e))
    }

    fn search_exact(&self, spatial: Vec<f32>, k: usize) -> PyResult<Vec<(usize, f64)>> {
        let q = lorentz_vec::LorentzVec::<f32>::from_spatial(&spatial);
        let res = self.inner.search_exact(&q, k);
        Ok(res.into_iter().map(|r|(r.id, r.distance)).collect())
    }

    fn attach_adapter(&self, adapter: &PyHnswAdapter) {
        self.inner.attach_adapter(adapter.inner.clone());
    }
}

/// Python wrapper around `HnswAdapter`.
#[pyclass]
pub struct PyHnswAdapter {
    inner: Arc<HnswAdapter>,
}

#[pymethods]
impl PyHnswAdapter {
    #[new]
    fn new() -> Self {
        Self { inner: Arc::new(HnswAdapter::new()) }
    }

    fn build(&self, idx: &PyHdbIndex) -> PyResult<()> {
        self.inner.build(&idx.inner).map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(format!("{}", e)))
    }

    fn search(&self, spatial: Vec<f32>, k: usize) -> PyResult<Vec<(usize, f64)>> {
        let q = lorentz_vec::LorentzVec::<f32>::from_spatial(&spatial);
        let res = self.inner.search(&q, k).map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(format!("{}", e)))?;
        Ok(res.into_iter().map(|r|(r.id, r.distance)).collect())
    }

    fn save_graph(&self, dir: &str, basename: &str) -> PyResult<()> {
        let p = std::path::Path::new(dir);
        self.inner.save_graph(p, basename).map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(format!("{}", e)))
    }
}

/// Python module definition
#[pymodule]
fn hdb_index(_py: Python, m: &PyModule) -> PyResult<()> {
    m.add_class::<PyHdbIndex>()?;
    m.add_class::<PyHnswAdapter>()?;
    Ok(())
}
