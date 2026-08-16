use hdb_index::HdbIndex;
use hdb_index::search::HnswAdapter;
use lorentz_vec::LorentzVec;
use rand::{Rng, SeedableRng};
use rand::rngs::StdRng;
use std::time::Instant;
use std::env;

fn main() {
    let mut rng = StdRng::seed_from_u64(42);
    let n = env::var("SIMPLE_BENCH_N").ok().and_then(|s| s.parse().ok()).unwrap_or(2000usize);
    let dim = env::var("SIMPLE_BENCH_DIM").ok().and_then(|s| s.parse().ok()).unwrap_or(8usize);
    let qn = env::var("SIMPLE_BENCH_QN").ok().and_then(|s| s.parse().ok()).unwrap_or(100usize);
    let k = 10usize;

    println!("Building index with {} vectors (dim={})...", n, dim);
    let idx = HdbIndex::new();
    for _ in 0..n {
        let mut spatial = vec![0f32; dim];
        for s in spatial.iter_mut() { *s = rng.gen_range(-1.0..1.0); }
        let v = LorentzVec::<f32>::from_spatial(&spatial);
        idx.add(v);
    }

    println!("Building HNSW adapter...");
    let adapter = HnswAdapter::new();
    adapter.build(&idx).unwrap();

    println!("Generating {} queries...", qn);
    let mut queries = Vec::with_capacity(qn);
    for _ in 0..qn {
        let mut spatial = vec![0f32; dim];
        for s in spatial.iter_mut() { *s = rng.gen_range(-1.0..1.0); }
        queries.push(LorentzVec::<f32>::from_spatial(&spatial));
    }

    // Warmup
    for q in &queries {
        let _ = idx.search_exact(q, k);
        let _ = adapter.search(q, k).unwrap();
    }

    // Exact bench
    let t0 = Instant::now();
    for q in &queries {
        let _ = idx.search_exact(q, k);
    }
    let exact_elapsed = t0.elapsed();
    let exact_per_q = exact_elapsed.as_secs_f64() / (qn as f64);

    // ANN bench
    let t1 = Instant::now();
    for q in &queries {
        let _ = adapter.search(q, k).unwrap();
    }
    let ann_elapsed = t1.elapsed();
    let ann_per_q = ann_elapsed.as_secs_f64() / (qn as f64);

    println!("Exact total: {:.3}s, per query: {:.3}ms", exact_elapsed.as_secs_f64(), exact_per_q*1000.0);
    println!("ANN total:   {:.3}s, per query: {:.3}ms", ann_elapsed.as_secs_f64(), ann_per_q*1000.0);
}
