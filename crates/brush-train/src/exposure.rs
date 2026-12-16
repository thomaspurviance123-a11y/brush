// Modified by ViewerStudio (2026). Changes: see the git history at https://github.com/thomaspurviance123-a11y/brush
//! Exposure compensation per training view.
//!
//! Phones and action cameras change exposure and white balance while
//! filming. Without a correction, the splats have to show the same wall or
//! window brighter in one photo and darker in the next, and turn into fog. Each
//! view gets a gain and an offset per color channel that the rendered image is
//! multiplied by before the loss; the splats keep one color, the exposure goes
//! into these six numbers. They are only used in training, never exported.
//! The result is clamped to 0–1 like the photo, so a window that is pure white
//! in an overexposed photo only asks the splats to be at least that bright.

use burn::tensor::{Device, Tensor};
use hashbrown::HashMap;

const BETA_1: f32 = 0.9;
/// Each view is updated once per pass over the photos (see `pose.rs`).
const BETA_2: f32 = 0.99;
const MAX_PENDING: usize = 64;
/// Steps before exposures start changing, so they don't chase the unformed splats.
pub const EXPOSURE_START_STEP: u32 = 1000;
/// Learning rate at the end of training, relative to the start.
const FINAL_LR_FRAC: f32 = 0.05;
/// Pull of every view back to no correction (Adam scales gradients, so this competes with the loss).
const PULL: f32 = 0.0;

/// Log gain (3) and offset (3) of one view, with Adam state.
#[derive(Clone, Copy, Debug, Default)]
struct ExposureState {
    params: [f32; 6],
    moment_1: [f32; 6],
    moment_2: [f32; 6],
    updates: i32,
}

impl ExposureState {
    fn update(&mut self, grad: &[f32], lr: f32) {
        if grad.iter().any(|g| !g.is_finite()) {
            return;
        }
        self.updates += 1;
        let fix_1 = 1.0 - BETA_1.powi(self.updates);
        let fix_2 = 1.0 - BETA_2.powi(self.updates);
        for i in 0..6 {
            let g = grad[i] + PULL * self.params[i];
            self.moment_1[i] = BETA_1 * self.moment_1[i] + (1.0 - BETA_1) * g;
            self.moment_2[i] = BETA_2 * self.moment_2[i] + (1.0 - BETA_2) * g * g;
            self.params[i] -=
                lr * (self.moment_1[i] / fix_1) / ((self.moment_2[i] / fix_2).sqrt() + 1e-12);
        }
        // Gains between 1/4 and 4, offsets within ±0.3.
        for i in 0..3 {
            self.params[i] = self.params[i].clamp(-1.386, 1.386);
            self.params[3 + i] = self.params[3 + i].clamp(-0.3, 0.3);
        }
    }
}

struct Pending {
    view: usize,
    lr: f32,
    grad: Tensor<1>,
}

/// The exposure of every training view.
pub struct ExposureRefiner {
    lr: f32,
    total_steps: u32,
    views: HashMap<usize, ExposureState>,
    pending: Vec<Pending>,
}

impl ExposureRefiner {
    pub fn new(lr: f32, total_steps: u32) -> Self {
        Self {
            lr,
            total_steps,
            views: HashMap::new(),
            pending: Vec::new(),
        }
    }

    /// The parameters of `view` as a tracked tensor: `[log gain (3), offset (3)]`.
    pub async fn params(&mut self, view: usize, device: &Device) -> Tensor<1> {
        if self.pending.len() >= MAX_PENDING || self.pending.iter().any(|p| p.view == view) {
            self.flush().await;
        }
        let p = self.views.entry(view).or_default().params;
        Tensor::<1>::from_floats(p, device).require_grad()
    }

    /// `rgba` `[H, W, 4]` with the exposure `params` applied to its color.
    pub fn apply(rgba: Tensor<3>, params: Tensor<1>) -> Tensor<3> {
        let [h, w, _] = rgba.dims();
        let gain = params.clone().slice([0..3]).exp().reshape([1, 1, 3]);
        let offset = params.slice([3..6]).reshape([1, 1, 3]);
        let rgb = rgba.clone().slice([0..h, 0..w, 0..3]);
        let alpha = rgba.slice([0..h, 0..w, 3..4]);
        Tensor::cat(vec![(rgb * gain + offset).clamp(0.0, 1.0), alpha], 2)
    }

    /// Queue this step's gradient of `view`'s parameters.
    pub fn push(&mut self, view: usize, grad: Tensor<1>, step: u32) {
        let progress = (step as f32 / self.total_steps.max(1) as f32).min(1.0);
        let lr = self.lr * FINAL_LR_FRAC.powf(progress);
        self.pending.push(Pending { view, lr, grad });
    }

    pub async fn flush(&mut self) {
        if self.pending.is_empty() {
            return;
        }
        let pending = std::mem::take(&mut self.pending);
        let grads = Tensor::cat(pending.iter().map(|p| p.grad.clone()).collect(), 0);
        let grads: Vec<f32> = grads
            .into_data_async()
            .await
            .expect("Failed to read exposure gradients")
            .try_into_vec()
            .expect("Failed to convert exposure gradients");
        for (p, g) in pending.iter().zip(grads.as_chunks::<6>().0) {
            self.views.entry(p.view).or_default().update(g, p.lr);
        }
    }

    /// Median and largest gain change of the views so far, in stops.
    pub fn summary(&self) -> Option<(f32, f32)> {
        if self.views.is_empty() {
            return None;
        }
        let mut stops: Vec<f32> = self
            .views
            .values()
            .map(|s| (s.params[0] + s.params[1] + s.params[2]) / 3.0 / std::f32::consts::LN_2)
            .map(f32::abs)
            .collect();
        stops.sort_by(f32::total_cmp);
        Some((stops[stops.len() / 2], stops[stops.len() - 1]))
    }
}
