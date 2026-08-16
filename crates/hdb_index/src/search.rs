use crate::{HdbIndex, SearchResult};
use lorentz_vec::LorentzVec;
use lorentz_vec::{distance_exact, distance_fast, LorentzVecRef};
use std::sync::{Arc, RwLock};
use std::path::Path;
use hnsw_rs::api::AnnT;
// (no prelude import needed)

#[derive(Default, Copy, Clone)]
struct DistFast;

impl hnsw_rs::prelude::Distance<f32> for DistFast {
    fn eval(&self, va: &[f32], vb: &[f32]) -> f32 {
        // Interpret slices as full Lorentz vectors: [time, spatial...]
        let a = LorentzVecRef::from_slice_unchecked(va);
        let b = LorentzVecRef::from_slice_unchecked(vb);
        let u = distance_fast(a, b);
        // downcast to f32 for hnsw API
        u as f32
    }
}
use std::error::Error;

struct HnswBackend {
    hnsw: hnsw_rs::hnsw::Hnsw<'static, f32, DistFast>,
}

impl HnswBackend {
    fn with_capacity(max_elements: usize) -> Self {
        // sensible defaults for HNSW construction parameters
        let max_nb_connection = 16usize;
        let max_layer = 16usize;
        let ef_construction = 200usize;
        let f = DistFast::default();
        let hnsw = hnsw_rs::hnsw::Hnsw::new(
            max_nb_connection,
            max_elements,
            max_layer,
            ef_construction,
            f,
        );
        Self { hnsw }
    }

    fn insert_point(&mut self, point: Vec<f32>, id: usize) {
        self.hnsw.insert((&point[..], id));
    }

    fn search_points(&self, q: &Vec<f32>, k: usize) -> Vec<usize> {
        // hnsw_rs search returns a vector of Neighbour; map to origin id
        let ef = self.hnsw.get_ef_construction();
        let neighs = self.hnsw.search(&q[..], k, ef);
        neighs.into_iter().map(|n| n.d_id).collect()
    }

    fn file_dump(&self, dir: &Path, basename: &str) -> Result<(), Box<dyn Error>> {
        // Delegate to hnsw_rs file_dump method if available
        // The method returns anyhow::Result<i32>; map error to Box<dyn Error>
        let _ = self.hnsw.file_dump(dir, basename)?;
        Ok(())
    }
}

pub struct HnswAdapter {
    backend: Arc<RwLock<Option<HnswBackend>>>,
    vectors: Arc<RwLock<Vec<Option<LorentzVec<f32>>>>>,
}

impl HnswAdapter {
    pub fn new() -> Self {
        Self { backend: Arc::new(RwLock::new(None)), vectors: Arc::new(RwLock::new(Vec::new())) }
    }

    pub fn build(&self, idx: &HdbIndex) -> Result<(), Box<dyn Error>> {
        // read snapshot from the index
        let idx_vecs = idx.vectors.read().unwrap();
        let mut backend = HnswBackend::with_capacity(idx_vecs.len());
        let mut local_vecs: Vec<Option<LorentzVec<f32>>> = Vec::with_capacity(idx_vecs.len());
        for (id, maybe_v) in idx_vecs.iter().enumerate() {
            if let Some(v) = maybe_v {
                let p = lorentzvec_to_vec(v);
                let mut full = Vec::with_capacity(1 + p.len());
                full.push(v.time());
                full.extend_from_slice(&p);
                backend.insert_point(full, id);
                local_vecs.push(Some(v.clone()));
            } else {
                local_vecs.push(None);
            }
        }
        // install new backend and vectors atomically
        {
            let mut be = self.backend.write().unwrap();
            *be = Some(backend);
        }
        let mut vecs_lock = self.vectors.write().unwrap();
        *vecs_lock = local_vecs;
        Ok(())
    }

    /// Convenience alias to rebuild the HNSW graph from the current index snapshot.
    pub fn rebuild_from_index(&self, idx: &HdbIndex) -> Result<(), Box<dyn Error>> {
        // same as build
        self.build(idx)
    }

    pub fn search(&self, query: &LorentzVec<f32>, k: usize) -> Result<Vec<SearchResult>, Box<dyn Error>> {
        let backend_arc = self.backend.read().unwrap();
        let backend_ref = match &*backend_arc {
            Some(b) => b,
            None => return Err("HNSW adapter not built".into()),
        };

        // Query HNSW backend (which uses `DistFast`) to get candidate ids.
        let mut q_full = Vec::with_capacity(1 + query.spatial().len());
        q_full.push(query.time());
        q_full.extend_from_slice(query.spatial());
        let candidate_ids = backend_ref.search_points(&q_full, k);

        let vecs_lock = self.vectors.read().unwrap();
        let mut results: Vec<SearchResult> = candidate_ids.into_iter().filter_map(|id| {
            match &vecs_lock[id] {
                Some(v) => {
                    let d = distance_exact(query.view(), v.view());
                    Some(SearchResult { id, distance: d })
                }
                None => None,
            }
        }).collect();

        results.sort_by(|a, b| a.distance.partial_cmp(&b.distance).unwrap());
        if results.len() > k { results.truncate(k); }
        Ok(results)
    }

    /// Insert the vector with the given `id` from `idx` into the HNSW backend.
    /// This is append-only from the HNSW perspective and acquires a write lock
    /// on the HNSW structure while inserting. It also updates the adapter's
    /// local vector slot so reranking can find the exact vector.
    pub fn insert_from_index(&self, idx: &HdbIndex, id: usize) -> Result<(), Box<dyn Error>> {
        let idx_vecs = idx.vectors.read().unwrap();
        if id >= idx_vecs.len() { return Err("id out of range".into()); }
        let v = match &idx_vecs[id] {
            Some(x) => x.clone(),
            None => return Err("slot empty".into()),
        };
        let p = lorentzvec_to_vec(&v);
        let mut full = Vec::with_capacity(1 + p.len());
        full.push(v.time());
        full.extend_from_slice(&p);

        let mut be = self.backend.write().unwrap();
        match be.as_mut() {
            Some(backend) => {
                backend.insert_point(full, id);
            }
            None => return Err("HNSW adapter not built".into()),
        }
        // update local vectors
        let mut vecs_lock = self.vectors.write().unwrap();
        if id >= vecs_lock.len() { vecs_lock.resize(id + 1, None); }
        vecs_lock[id] = Some(v);
        Ok(())
    }

    /// Rebuild from a provided snapshot of optional vectors. This allows
    /// callers to perform rebuilds asynchronously without holding references
    /// to the original `HdbIndex`.
    pub fn rebuild_from_snapshot(&self, snapshot: Vec<Option<LorentzVec<f32>>>) -> Result<(), Box<dyn Error>> {
        let mut backend = HnswBackend::with_capacity(snapshot.len());
        let mut local_vecs: Vec<Option<LorentzVec<f32>>> = Vec::with_capacity(snapshot.len());
        for (id, maybe_v) in snapshot.iter().enumerate() {
            if let Some(v) = maybe_v {
                let p = lorentzvec_to_vec(v);
                let mut full = Vec::with_capacity(1 + p.len());
                full.push(v.time());
                full.extend_from_slice(&p);
                backend.insert_point(full, id);
                local_vecs.push(Some(v.clone()));
            } else {
                local_vecs.push(None);
            }
        }

        // swap in new backend and vectors
        {
            let mut be = self.backend.write().unwrap();
            *be = Some(backend);
        }
        let mut vecs_lock = self.vectors.write().unwrap();
        *vecs_lock = local_vecs;
        Ok(())
    }

    /// Save the HNSW graph and data to files using `hnsw_rs` dump.
    pub fn save_graph(&self, dir: &Path, basename: &str) -> Result<(), Box<dyn Error>> {
        let be = self.backend.read().unwrap();
        let backend = match &*be {
            Some(b) => b,
            None => return Err("HNSW adapter not built".into()),
        };
        // call file_dump on the underlying Hnsw
        let _ = backend.file_dump(dir, basename)?;
        Ok(())
    }

    /// Load an HNSW graph from disk into the adapter using `HnswIo` loader.
    pub fn load_graph(&self, dir: &Path, basename: &str) -> Result<(), Box<dyn Error>> {
        // We cannot safely load a Hnsw with a shorter lifetime into our 'static backend
        // without complex lifetime handling. Instead, treat load as a rebuild from the
        // provided index: callers should pass their index and call `rebuild_from_index`.
        Err("load_graph not supported directly; call HnswAdapter::rebuild_from_index with your index instead".into())
    }
}


#[allow(dead_code)]
fn lorentzvec_to_vec(v: &LorentzVec<f32>) -> Vec<f32> {
    v.spatial().iter().copied().collect()
}