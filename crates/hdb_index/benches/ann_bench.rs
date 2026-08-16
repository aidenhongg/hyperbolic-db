use criterion::{criterion_group, criterion_main, Criterion};
use hdb_index::HdbIndex;
use lorentz_vec::LorentzVec;
use hdb_index::search::HnswAdapter;
use rand::{Rng, SeedableRng};
use rand::rngs::StdRng;

fn make_index(n: usize, dim: usize, seed: u64) -> (HdbIndex, Vec<LorentzVec<f32>>) {
    let mut rng = StdRng::seed_from_u64(seed);
    let idx = HdbIndex::new();
    let mut queries = Vec::new();
    for _ in 0..n {
        let mut spatial = vec![0f32; dim];
        for s in spatial.iter_mut() { *s = rng.gen_range(-1.0..1.0); }
        let v = LorentzVec::<f32>::from_spatial(&spatial);
        idx.add(v);
    }
    for _ in 0..100 {
        let mut spatial = vec![0f32; dim];
        for s in spatial.iter_mut() { *s = rng.gen_range(-1.0..1.0); }
        queries.push(LorentzVec::<f32>::from_spatial(&spatial));
    }
    (idx, queries)
}

fn bench_ann_vs_exact(c: &mut Criterion) {
    let (idx, queries) = make_index(2000, 8, 42);
    let mut adapter = HnswAdapter::new();
    adapter.build(&idx).unwrap();
    let mut group = c.benchmark_group("ann_vs_exact");
    group.bench_function("exact_search", |b| {
        b.iter(|| {
            for q in &queries {
                let _ = idx.search_exact(q, 10);
            }
        })
    });
    group.bench_function("hnsw_search", |b| {
        b.iter(|| {
            for q in &queries {
                let _ = adapter.search(q, 10).unwrap();
            }
        })
    });
    group.finish();
}

criterion_group!(benches, bench_ann_vs_exact);
criterion_main!(benches);
