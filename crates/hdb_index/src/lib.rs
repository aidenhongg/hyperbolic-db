pub mod index;
pub mod search;

use std::path::Path;
use std::fs::File;
use std::io::{BufWriter, BufReader, Read, Write};
use std::error::Error;

use std::sync::{Arc, RwLock, Mutex, atomic::{AtomicBool, Ordering, AtomicUsize}};
use crate::search::HnswAdapter;

pub struct HdbIndex {
    vectors: Arc<RwLock<Vec<Option<lorentz_vec::LorentzVec<f32>>>>>,
    free_list: Mutex<Vec<usize>>,
    dirty: AtomicBool,
    adapter: Mutex<Option<Arc<HnswAdapter>>>,
    deleted_count: AtomicUsize,
    rebuild_threshold: RwLock<f32>,
}

pub struct SearchResult {
    pub id: usize,
    pub distance: f64,
}

impl HdbIndex {
    pub fn new() -> Self {
        Self { vectors: Arc::new(RwLock::new(Vec::new())), free_list: Mutex::new(Vec::new()), dirty: AtomicBool::new(false), adapter: Mutex::new(None), deleted_count: AtomicUsize::new(0), rebuild_threshold: RwLock::new(0.2) }
    }
    /// Add a vector, returning its assigned id.
    pub fn add(&self, vec: lorentz_vec::LorentzVec<f32>) -> usize {
        // try reuse free slot
        if let Some(id) = self.free_list.lock().unwrap().pop() {
            let mut v = self.vectors.write().unwrap();
            v[id] = Some(vec);
            self.dirty.store(true, Ordering::SeqCst);
            // propagate to adapter if present
            if let Some(adapter) = self.adapter.lock().unwrap().clone() {
                let _ = adapter.insert_from_index(self, id);
            }
            id
        } else {
            let mut v = self.vectors.write().unwrap();
            let id = v.len();
            v.push(Some(vec));
            self.dirty.store(true, Ordering::SeqCst);
            // propagate to adapter if present
            if let Some(adapter) = self.adapter.lock().unwrap().clone() {
                let _ = adapter.insert_from_index(self, id);
            }
            id
        }
    }

    /// Remove a vector by id.
    pub fn remove(&self, id: usize) -> Result<(), String> {
        let mut v = self.vectors.write().unwrap();
        if id >= v.len() {
            return Err("id out of range".into());
        }
        if v[id].is_none() {
            return Err("id already removed".into());
        }
        v[id] = None;
        self.free_list.lock().unwrap().push(id);
        self.dirty.store(true, Ordering::SeqCst);
        // increment delete counter and possibly trigger rebuild
        let del = self.deleted_count.fetch_add(1, Ordering::SeqCst) + 1;
        let total = v.len();
        if total > 0 {
            let ratio = (del as f32) / (total as f32);
            if ratio >= *self.rebuild_threshold.read().unwrap() {
                if let Some(adapter) = self.adapter.lock().unwrap().clone() {
                    // perform an asynchronous rebuild from a snapshot so we don't block callers
                    let snapshot = {
                        // clone the current vector slots for rebuild
                        let v = self.vectors.read().unwrap();
                        v.clone()
                    };
                    // reset the deleted counter immediately to avoid repeated rebuilds
                    self.deleted_count.store(0, Ordering::SeqCst);
                    std::thread::spawn(move || {
                        let _ = adapter.rebuild_from_snapshot(snapshot);
                    });
                }
            }
        }
        Ok(())
    }

    /// Attach an `HnswAdapter` so incremental operations propagate to it.
    pub fn attach_adapter(&self, adapter: Arc<HnswAdapter>) {
        let mut guard = self.adapter.lock().unwrap();
        *guard = Some(adapter);
    }

    /// Detach any attached HNSW adapter.
    pub fn detach_adapter(&self) {
        let mut guard = self.adapter.lock().unwrap();
        *guard = None;
    }

    /// Set the fractional rebuild threshold in (0.0, 1.0]. Default is 0.2.
    pub fn set_rebuild_threshold(&self, ratio: f32) {
        let mut guard = self.rebuild_threshold.write().unwrap();
        *guard = ratio.max(0.0).min(1.0);
    }

    pub fn search_exact(
        &self,
        query: &lorentz_vec::LorentzVec<f32>,
        k: usize,
    ) -> Vec<SearchResult> {
        let mut results: Vec<SearchResult> = Vec::new();
        let v = self.vectors.read().unwrap();
        for (idx, maybe_vec) in v.iter().enumerate() {
            if let Some(vec) = maybe_vec {
                let dist = lorentz_vec::distance_exact(query.view(), vec.view());
                results.push(SearchResult { id: idx, distance: dist });
            }
        }

        results.sort_by(|a, b| a.distance.partial_cmp(&b.distance).unwrap());
        results.truncate(k);
        results
    }

    /// Save vectors to a binary dump. Format:
    /// [u32 version=1][u64 count][for each vector: u32 spatial_dim][f32 time][f32 spatial...]
    pub fn save_to_dir(&self, dir: &Path, basename: &str) -> Result<(), Box<dyn Error>> {
        let mut path = dir.to_path_buf();
        path.push(format!("{}.hdbvec", basename));
        let f = File::create(path)?;
        let mut w = BufWriter::new(f);
        w.write_all(&1u32.to_le_bytes())?; // version
        let v = self.vectors.read().unwrap();
        let total = v.len() as u64;
        w.write_all(&(total.to_le_bytes()))?;
        // For each slot write a presence byte then the vector data if present
        for slot in v.iter() {
            if let Some(vec) = slot {
                w.write_all(&[1u8])?;
                let dim = vec.dim() as u32;
                w.write_all(&dim.to_le_bytes())?;
                w.write_all(&vec.time().to_le_bytes())?;
                for &s in vec.spatial() {
                    w.write_all(&s.to_le_bytes())?;
                }
            } else {
                w.write_all(&[0u8])?;
            }
        }
        w.flush()?;
        Ok(())
    }

    /// Load vectors from a binary dump created by `save_to_dir`.
    pub fn load_from_dir(dir: &Path, basename: &str) -> Result<Self, Box<dyn Error>> {
        let mut path = dir.to_path_buf();
        path.push(format!("{}.hdbvec", basename));
        let f = File::open(path)?;
        let mut r = BufReader::new(f);
        let mut buf4 = [0u8; 4];
        r.read_exact(&mut buf4)?;
        let _version = u32::from_le_bytes(buf4);
        let mut buf8 = [0u8; 8];
        r.read_exact(&mut buf8)?;
        let count = u64::from_le_bytes(buf8) as usize;
        let mut slots: Vec<Option<lorentz_vec::LorentzVec<f32>>> = Vec::with_capacity(count);
        for _ in 0..count {
            let mut flag = [0u8;1];
            r.read_exact(&mut flag)?;
            if flag[0] == 1u8 {
                r.read_exact(&mut buf4)?;
                let dim = u32::from_le_bytes(buf4) as usize;
                r.read_exact(&mut buf4)?;
                let t = f32::from_le_bytes(buf4);
                let mut data: Vec<f32> = Vec::with_capacity(1 + dim);
                data.push(t);
                for _ in 0..dim {
                    r.read_exact(&mut buf4)?;
                    data.push(f32::from_le_bytes(buf4));
                }
                let v = lorentz_vec::LorentzVec::<f32>::from_slice_unchecked(&data);
                slots.push(Some(v));
            } else {
                slots.push(None);
            }
        }
        Ok(Self { vectors: Arc::new(RwLock::new(slots)), free_list: Mutex::new(Vec::new()), dirty: AtomicBool::new(false), adapter: Mutex::new(None), deleted_count: AtomicUsize::new(0), rebuild_threshold: RwLock::new(0.2) })
    }

}


#[cfg(test)]
mod tests {
    use super::*;
    use lorentz_vec::LorentzVec;
    use crate::search::HnswAdapter;

    #[test]
    fn hyperbolic_search() {
        let q = LorentzVec::<f32>::from_spatial(&[10.0_f32, 0.0]);
        let v1 = LorentzVec::<f32>::from_spatial(&[9.0_f32, 1.0]);
        let v2 = LorentzVec::<f32>::from_spatial(&[20.0_f32, 0.0]);
        
        let mut idx = HdbIndex::new();
        idx.add(v1);
        idx.add(v2);

        let res = idx.search_exact(&q, 2);
        assert_eq!(res.len(), 2);
        assert_eq!(res[0].id, 1);
    }

    #[test]
    fn ann_matches_exact_top1() {
        let q = LorentzVec::<f32>::from_spatial(&[10.0_f32, 0.0]);
        let v1 = LorentzVec::<f32>::from_spatial(&[9.0_f32, 1.0]);
        let v2 = LorentzVec::<f32>::from_spatial(&[20.0_f32, 0.0]);
        let mut idx = HdbIndex::new();
        idx.add(v1);
        idx.add(v2);

        let mut adapter = HnswAdapter::new();
        adapter.build(&idx).unwrap();

        let exact = idx.search_exact(&q, 1);
        let ann = adapter.search(&q, 1).unwrap();
        assert_eq!(exact[0].id, ann[0].id);
    }

}