use hdb_index::HdbIndex;
use lorentz_vec::LorentzVec;
use hdb_index::search::HnswAdapter;

// NOTE: tests in this crate should use the crate's public API; we'll import HnswAdapter from the crate's module path

use rand::{Rng, SeedableRng};
use rand::rngs::StdRng;

#[test]
fn ann_randomized_topk_agreement() {
    // deterministic RNG
    let mut rng = StdRng::seed_from_u64(12345);
    let n = 200usize;
    let dim = 8usize;
    let qn = 20usize;
    let k = 5usize;

    let idx = HdbIndex::new();
    // add vectors
    for _ in 0..n {
        let mut spatial = vec![0f32; dim];
        for s in spatial.iter_mut() {
            *s = rng.gen_range(-1.0..1.0);
        }
        let v = LorentzVec::<f32>::from_spatial(&spatial);
        idx.add(v);
    }

    // build adapter
    let mut adapter = hdb_index::search::HnswAdapter::new();
    adapter.build(&idx).unwrap();

    // sample queries and compute overlap
    let mut total_overlap = 0usize;
    for _ in 0..qn {
        let mut spatial = vec![0f32; dim];
        for s in spatial.iter_mut() { *s = rng.gen_range(-1.0..1.0); }
        let q = LorentzVec::<f32>::from_spatial(&spatial);
        let exact = idx.search_exact(&q, k);
        let ann = adapter.search(&q, k).unwrap();
        let exact_ids: Vec<usize> = exact.into_iter().map(|r| r.id).collect();
        let ann_ids: Vec<usize> = ann.into_iter().map(|r| r.id).collect();
        let overlap = exact_ids.iter().filter(|id| ann_ids.contains(id)).count();
        total_overlap += overlap;
    }
    let avg_overlap = (total_overlap as f64) / (qn as f64 * k as f64);
    // expect reasonably high overlap since DistFast is monotone and we rerank
    assert!(avg_overlap >= 0.7, "avg overlap too low: {}", avg_overlap);
}
