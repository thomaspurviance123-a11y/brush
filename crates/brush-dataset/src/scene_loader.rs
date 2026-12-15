// Modified by ViewerStudio (2026). Changes: see the git history at https://github.com/thomaspurviance123-a11y/brush
use std::sync::Arc;

use brush_async::Actor;
use burn::tensor::TensorData;
use rand::{SeedableRng, seq::SliceRandom};
use tokio::sync::{Mutex, mpsc};

use crate::{
    config::LoadDatasetConfig,
    scene::{Scene, SceneBatch, view_to_packed_data},
};

/// Shared cache of GPU-ready scene batches. Each slot holds at most one
/// batch; once the running total passes `budget_bytes`, new batches bypass
/// the cache and just get re-decoded + re-packed on every visit.
///
/// Caching the packed batch (instead of the decoded `DynamicImage`) skips
/// the per-hit decode → premultiply → repack work. Cached buffers are put
/// behind a refcount first (see `share_packed`), so a hit doesn't copy the
/// pixels either: it hands out a view of the same allocation.
struct BatchCache {
    slots: Vec<Option<Arc<SceneBatch>>>,
    used_bytes: u64,
    budget_bytes: u64,
}

impl BatchCache {
    fn new(n_views: usize, budget_bytes: u64) -> Self {
        Self {
            slots: vec![None; n_views],
            used_bytes: 0,
            budget_bytes,
        }
    }

    fn get(&self, index: usize) -> Option<Arc<SceneBatch>> {
        self.slots[index].clone()
    }

    /// Whether `insert` would take this batch: nothing cached for the view
    /// yet, and it still fits the budget. Checked before caching so the
    /// packed bytes only get shared when they're actually going to be kept.
    ///
    /// Tracks exact bytes: rounding to whole MB let sub-MB images slip in
    /// for free and bypass the budget entirely.
    fn admits(&self, index: usize, batch: &SceneBatch) -> bool {
        self.slots[index].is_none() && self.used_bytes + batch.packed_bytes() < self.budget_bytes
    }

    fn insert(&mut self, index: usize, batch: Arc<SceneBatch>) {
        if !self.admits(index, &batch) {
            return;
        }
        self.used_bytes += batch.packed_bytes();
        self.slots[index] = Some(batch);
    }

    /// Drop a view (it now lives on the GPU), freeing room for others.
    fn remove(&mut self, index: usize) {
        if let Some(batch) = self.slots[index].take() {
            self.used_bytes = self.used_bytes.saturating_sub(batch.packed_bytes());
        }
    }
}

/// Train views whose packed image the trainer keeps on the GPU. The loader
/// skips decoding these and sends only the camera; the trainer reuses its copy.
/// Shared between one `SceneLoader` and one trainer; make a new one whenever
/// either is rebuilt.
pub struct GpuResident {
    views: std::sync::Mutex<Vec<Option<([usize; 2], bool)>>>,
}

impl GpuResident {
    pub fn new(n_views: usize) -> Arc<Self> {
        Arc::new(Self {
            views: std::sync::Mutex::new(vec![None; n_views]),
        })
    }

    /// Size and alpha flag of a resident view.
    pub fn get(&self, index: usize) -> Option<([usize; 2], bool)> {
        self.views.lock().ok()?.get(index).copied().flatten()
    }

    /// Record that the trainer now holds this view on the GPU.
    pub fn mark(&self, index: usize, size: [usize; 2], has_alpha: bool) {
        if let Ok(mut views) = self.views.lock()
            && let Some(slot) = views.get_mut(index)
        {
            *slot = Some((size, has_alpha));
        }
    }
}

pub struct SceneLoader {
    rx: mpsc::Receiver<SceneBatch>,
    // Owns the loader actor threads. Dropping cancels them; their
    // senders then drop, the channel closes, and `next_batch` returns.
    _actors: Vec<Actor>,
}

impl SceneLoader {
    pub fn new(scene: &Scene, seed: u64, config: &LoadDatasetConfig) -> Self {
        Self::with_resident(scene, seed, config, None)
    }

    /// Like `new`, but views marked in `resident` are not decoded again: the
    /// trainer already holds them on the GPU.
    pub fn with_resident(
        scene: &Scene,
        seed: u64,
        config: &LoadDatasetConfig,
        resident: Option<Arc<GpuResident>>,
    ) -> Self {
        // Prefetch buffer: at most 4 batches ahead of the trainer.
        // Two tasks per actor share this buffer so one task's I/O can
        // overlap with the other's decode + GPU upload.
        let (tx, rx) = mpsc::channel(4);

        // Fan out only as many loaders as we have real parallelism.
        // Wasm shares one JS event loop, so extra actors just add
        // contention without overlapping I/O.
        let n_actors = if cfg!(target_family = "wasm") {
            1
        } else {
            std::thread::available_parallelism().map_or(8, |p| p.get())
        };
        // On wasm the browser decodes images off the main thread, so a few
        // more tasks keep several decodes in flight at once.
        let tasks_per_actor: usize = if cfg!(target_family = "wasm") { 4 } else { 2 };

        let views = scene.views.clone();
        let cache = Arc::new(Mutex::new(BatchCache::new(
            views.len(),
            config.max_scene_batch_cache_size,
        )));

        let mut task_idx: u64 = 0;
        let actors: Vec<Actor> = (0..n_actors)
            .map(|i| {
                let actor = Actor::new(&format!("dataloader-{i}"));
                for _ in 0..tasks_per_actor {
                    let views = views.clone();
                    let cache = cache.clone();
                    let tx = tx.clone();
                    let resident = resident.clone();
                    let task_seed = seed.wrapping_add(task_idx);
                    task_idx += 1;
                    actor
                        .run(move || run_loader(views, cache, tx, task_seed, resident))
                        .detach();
                }
                actor
            })
            .collect();

        Self {
            rx,
            _actors: actors,
        }
    }

    pub async fn next_batch(&mut self) -> SceneBatch {
        self.rx
            .recv()
            .await
            .expect("Scene loader channel closed unexpectedly")
    }
}

async fn run_loader(
    views: Arc<Vec<crate::scene::SceneView>>,
    cache: Arc<Mutex<BatchCache>>,
    tx: mpsc::Sender<SceneBatch>,
    seed: u64,
    resident: Option<Arc<GpuResident>>,
) {
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    let mut shuffled: Vec<usize> = Vec::new();

    loop {
        if shuffled.is_empty() {
            shuffled = (0..views.len()).collect();
            shuffled.shuffle(&mut rng);
        }
        let index = shuffled.pop().expect("Need at least one view in dataset");
        let view = &views[index];

        // Already on the GPU: send just the camera, and free its CPU copy.
        if let Some((size, has_alpha)) = resident.as_ref().and_then(|r| r.get(index)) {
            cache.lock().await.remove(index);
            let batch = SceneBatch {
                img_packed: TensorData::new(Vec::<i32>::new(), [0, 0]),
                has_alpha,
                alpha_mode: view.image.alpha_mode(),
                camera: view.camera,
                view_index: Some(index),
                resident_size: Some(size),
            };
            if tx.send(batch).await.is_err() {
                break;
            }
            brush_async::yield_now().await;
            continue;
        }

        let cached = cache.lock().await.get(index);

        let batch = if let Some(batch) = cached {
            // The cached buffer is refcounted, so this is a pointer bump
            // rather than a copy of the whole image.
            batch.as_ref().clone()
        } else {
            let raw = view
                .image
                .load()
                .await
                .expect("Scene loader failed to load an image");
            let (img_packed, has_alpha) = view_to_packed_data(raw, view.image.alpha_mode());
            let mut batch = SceneBatch {
                img_packed,
                has_alpha,
                alpha_mode: view.image.alpha_mode(),
                camera: view.camera,
                view_index: Some(index),
                resident_size: None,
            };

            let mut cache = cache.lock().await;
            if cache.admits(index, &batch) {
                // Share the pixels before caching: this hand-off and every
                // later hit then costs a refcount instead of a full copy.
                batch.img_packed = share_packed(batch.img_packed);
                cache.insert(index, Arc::new(batch.clone()));
            }
            batch
        };

        if tx.send(batch).await.is_err() {
            break;
        }
        brush_async::yield_now().await;
    }
}

/// Move the packed pixels behind a refcount, so cloning the batch out of the
/// cache doesn't copy them. Uploading to the GPU is unaffected: that copies
/// into a staging buffer either way.
fn share_packed(data: TensorData) -> TensorData {
    let (bytes, shape, dtype) = data.into_parts();
    TensorData::from_bytes(bytes.shared(), shape, dtype)
}
