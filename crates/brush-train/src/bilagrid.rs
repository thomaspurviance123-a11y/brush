// Modified by ViewerStudio (2026). Changes: see the git history at https://github.com/thomaspurviance123-a11y/brush
//! A bilateral grid per training view, after "Bilateral Guided Radiance Field
//! Processing" (Wang et al., SIGGRAPH 2024).
//!
//! Cameras change exposure and white balance while filming, and not evenly:
//! a bright window can be blown out in one frame and show the trees outside in
//! the next, while the wall next to it barely changes. Each view gets a small
//! grid of color transforms (3x4 affine) over image position and brightness;
//! the rendered image is passed through it before the loss. The splats keep one
//! look, the differences between photos go into the grids. A smoothness term
//! keeps the grids from taking over detail. Used in training only.

use burn::tensor::{
    Int, Tensor,
    module::{CoordinateTransformMode, InterpolateMode, InterpolateOptions, interpolate},
    s,
};
use hashbrown::HashMap;

const GX: usize = 16;
const GY: usize = 16;
const GZ: usize = 8;
const CELLS: usize = GX * GY * GZ;
/// The grid lookup runs on an image this many times smaller.
const LOW: usize = 4;

/// Steps before the grids start changing, so they don't chase the unformed splats.
pub const GRID_START_STEP: u32 = 1000;
const FINAL_LR_FRAC: f32 = 0.01;
/// Weight of the smoothness (total variation) of each grid.
pub const TV_WEIGHT: f32 = 10.0;
const BETA_1: f32 = 0.9;
/// Each view is updated once per pass over the photos (see `pose.rs`).
const BETA_2: f32 = 0.99;

struct GridState {
    /// `CELLS * 12` values: per cell a 3x4 affine color transform, row major.
    grid: Vec<f32>,
    moment_1: Vec<f32>,
    moment_2: Vec<f32>,
    updates: i32,
}

struct Pending {
    view: usize,
    lr: f32,
    grad: Tensor<2>,
}

/// Read pending gradients back in groups, so most steps don't wait on the GPU.
const MAX_PENDING: usize = 32;

/// The grids of all training views.
pub struct BilateralGrids {
    lr: f32,
    total_steps: u32,
    grids: HashMap<usize, GridState>,
    pending: Vec<Pending>,
}

impl BilateralGrids {
    pub fn new(lr: f32, total_steps: u32) -> Self {
        Self {
            lr,
            total_steps,
            grids: HashMap::new(),
            pending: Vec::new(),
        }
    }

    /// The grid of `view` as a tracked tensor `[CELLS, 12]`. `device` is the inner device.
    pub async fn params(&mut self, view: usize, device: &burn::tensor::Device) -> Tensor<2> {
        if self.pending.len() >= MAX_PENDING || self.pending.iter().any(|p| p.view == view) {
            self.flush().await;
        }
        let state = self.grids.entry(view).or_insert_with(|| {
            let identity = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];
            GridState {
                grid: identity.repeat(CELLS),
                moment_1: vec![0.0; CELLS * 12],
                moment_2: vec![0.0; CELLS * 12],
                updates: 0,
            }
        });
        let data = burn::tensor::TensorData::new(state.grid.clone(), [CELLS, 12]);
        Tensor::from_inner(Tensor::<2>::from_data(data, device)).require_grad()
    }

    /// `rgba` `[H, W, 4]` passed through `grid`, looked up by pixel position
    /// and the brightness of the rendered pixel. The lookup runs on an image
    /// `LOW` times smaller; the change it makes is scaled up to full size.
    pub fn apply(rgba: Tensor<3>, grid: &Tensor<2>) -> Tensor<3> {
        let [h, w, _] = rgba.dims();
        let (lh, lw) = (h.div_ceil(LOW).max(2), w.div_ceil(LOW).max(2));
        let p = lh * lw;
        let rgb = rgba.clone().slice(s![.., .., 0..3]);
        let alpha = rgba.slice(s![.., .., 3..4]);

        let bilinear = |size: [usize; 2]| {
            InterpolateOptions::new(InterpolateMode::Bilinear {
                coordinate_transform: CoordinateTransformMode::HalfPixel,
            })
            .with_output_size(size)
        };
        // The small image `[p, 3]`, with gradient.
        let small = interpolate(
            rgb.clone().permute([2, 0, 1]).unsqueeze_dim(0),
            bilinear([lh, lw]),
        )
        .reshape([3, p])
        .transpose();

        // Lookup positions and weights carry no gradient.
        let small_inner = small.clone().inner();
        let device = small_inner.device();
        let lum = (small_inner * Tensor::<2>::from_floats([[0.299, 0.587, 0.114]], &device))
            .sum_dim(1)
            .reshape([p]);
        let lum = lum.clone().mask_fill(lum.is_nan(), 0.0).clamp(0.0, 1.0) * (GZ - 1) as f32;
        let axis = |n: usize, cells: usize| {
            Tensor::<1, Int>::arange(0..n as i64, &device)
                .float()
                .add_scalar(0.5)
                .mul_scalar((cells - 1) as f32 / n as f32)
        };
        let x = axis(lw, GX).reshape([1, lw]).expand([lh, lw]).reshape([p]);
        let y = axis(lh, GY).reshape([lh, 1]).expand([lh, lw]).reshape([p]);
        let split = |v: Tensor<1>, cells: usize| {
            let i0 = v.clone().floor().clamp(0.0, (cells - 2) as f32);
            let frac = (v - i0.clone()).clamp(0.0, 1.0);
            (i0.int().clamp(0, cells as i64 - 2), frac)
        };
        let (ix, fx) = split(x, GX);
        let (iy, fy) = split(y, GY);
        let (iz, fz) = split(lum, GZ);

        let mut coef: Option<Tensor<2>> = None;
        for dz in 0..2 {
            for dy in 0..2 {
                for dx in 0..2 {
                    let idx = (iz.clone().add_scalar(dz as i64)).mul_scalar((GY * GX) as i64)
                        + (iy.clone().add_scalar(dy as i64)).mul_scalar(GX as i64)
                        + ix.clone().add_scalar(dx as i64);
                    let pick = |f: &Tensor<1>, d: usize| {
                        if d == 1 {
                            f.clone()
                        } else {
                            f.clone().neg().add_scalar(1.0)
                        }
                    };
                    let weight = pick(&fx, dx) * pick(&fy, dy) * pick(&fz, dz);
                    let term = grid.clone().select(0, idx)
                        * Tensor::<2>::from_inner(weight.reshape([p, 1]));
                    coef = Some(match coef {
                        Some(c) => c + term,
                        None => term,
                    });
                }
            }
        }
        // Correct the small image, then add the change, scaled up, to the full
        // one: only a small image's worth of memory for the transforms.
        let coef = coef.expect("8 corners").reshape([p, 3, 4]);
        let ones = Tensor::<2>::from_inner(Tensor::ones([p, 1], &device));
        let small1 = Tensor::cat(vec![small.clone(), ones], 1).reshape([p, 1, 4]);
        let change = (coef * small1).sum_dim(2).reshape([p, 3]) - small;
        let change = interpolate(change.transpose().reshape([1, 3, lh, lw]), bilinear([h, w]))
            .reshape([3, h, w])
            .permute([1, 2, 0]);
        Tensor::cat(vec![rgb + change, alpha], 2)
    }

    /// Smoothness of `grid` (mean squared difference of neighbouring cells).
    pub fn total_variation(grid: Tensor<2>) -> Tensor<1> {
        let g = grid.reshape([GZ, GY, GX, 12]);
        let dx = g.clone().slice(s![.., .., 1.., ..]) - g.clone().slice(s![.., .., ..GX - 1, ..]);
        let dy = g.clone().slice(s![.., 1.., .., ..]) - g.clone().slice(s![.., ..GY - 1, .., ..]);
        let dz = g.clone().slice(s![1.., .., .., ..]) - g.slice(s![..GZ - 1, .., .., ..]);
        (dx.powi_scalar(2).mean() + dy.powi_scalar(2).mean() + dz.powi_scalar(2).mean())
            .reshape([1])
    }

    /// Queue this step's gradient of `view`'s grid (inner).
    pub fn push(&mut self, view: usize, grad: Tensor<2>, step: u32) {
        let progress = (step as f32 / self.total_steps.max(1) as f32).min(1.0);
        let lr = self.lr * FINAL_LR_FRAC.powf(progress);
        self.pending.push(Pending { view, lr, grad });
    }

    /// Read the queued gradients back and take one Adam step for each.
    pub async fn flush(&mut self) {
        if self.pending.is_empty() {
            return;
        }
        let pending = std::mem::take(&mut self.pending);
        let grads = Tensor::cat(pending.iter().map(|p| p.grad.clone()).collect(), 0);
        let grads: Vec<f32> = grads
            .into_data_async()
            .await
            .expect("Failed to read grid gradients")
            .try_into_vec()
            .expect("Failed to convert grid gradients");
        for (p, grad) in pending.iter().zip(grads.as_chunks::<{ CELLS * 12 }>().0) {
            let Some(state) = self.grids.get_mut(&p.view) else {
                continue;
            };
            if grad.iter().any(|g| !g.is_finite()) {
                continue;
            }
            state.updates += 1;
            let fix_1 = 1.0 - BETA_1.powi(state.updates);
            let fix_2 = 1.0 - BETA_2.powi(state.updates);
            for i in 0..CELLS * 12 {
                let g = grad[i];
                state.moment_1[i] = BETA_1 * state.moment_1[i] + (1.0 - BETA_1) * g;
                state.moment_2[i] = BETA_2 * state.moment_2[i] + (1.0 - BETA_2) * g * g;
                state.grid[i] -= p.lr * (state.moment_1[i] / fix_1)
                    / ((state.moment_2[i] / fix_2).sqrt() + 1e-15);
            }
        }
    }
}
