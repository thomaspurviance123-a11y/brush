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

use burn::tensor::{Tensor, s};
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
    ///
    /// Every resampling is a matrix product: a gather with a scatter-add
    /// backward needs float atomics, which WebGPU doesn't have.
    pub fn apply(rgba: Tensor<3>, grid: &Tensor<2>) -> Tensor<3> {
        let [h, w, _] = rgba.dims();
        let (lh, lw) = (h.div_ceil(LOW).max(2), w.div_ceil(LOW).max(2));
        let p = lh * lw;
        let rgb = rgba.clone().slice(s![.., .., 0..3]);
        let alpha = rgba.slice(s![.., .., 3..4]);
        let device = rgb.clone().inner().device();
        // `[rows, cols]` matrix, repeated `n` times along a new first axis.
        let batch = |m: Vec<f32>, rows: usize, cols: usize, n: usize| {
            Tensor::<3>::from_inner(
                Tensor::<2>::from_data(burn::tensor::TensorData::new(m, [rows, cols]), &device)
                    .unsqueeze_dim::<3>(0)
                    .repeat_dim(0, n),
            )
        };

        // The small image `[3, lh, lw]` (box filter), with gradient.
        let small = down(rgb.clone().permute([2, 0, 1]), lh, lw);

        // Weight of each brightness level per pixel, `[GZ, 1, p]`, no gradient.
        let small_inner = small.clone().inner();
        let lum = (small_inner
            * Tensor::<3>::from_floats([[[0.299]], [[0.587]], [[0.114]]], &device))
        .sum_dim(0)
        .reshape([p]);
        let lum = lum.clone().mask_fill(lum.is_nan(), 0.0).clamp(0.0, 1.0) * (GZ - 1) as f32;
        let levels = (0..GZ)
            .map(|k| {
                (lum.clone().sub_scalar(k as f32).abs().neg().add_scalar(1.0))
                    .clamp_min(0.0)
                    .reshape([1, 1, p])
            })
            .collect();
        let levels = Tensor::<3>::from_inner(Tensor::cat(levels, 0));

        // Each level of the grid scaled up to the small image: `[GZ, 12, p]`.
        let planes = grid
            .clone()
            .reshape([GZ, GY, GX, 12])
            .permute([0, 3, 1, 2])
            .reshape([GZ * 12, GY, GX]);
        let along_x = tent_rows(lw, GX, |i| (i as f32 + 0.5) * (GX - 1) as f32 / lw as f32);
        let along_y = tent_rows(lh, GY, |i| (i as f32 + 0.5) * (GY - 1) as f32 / lh as f32);
        let planes = batch(along_y, lh, GY, GZ * 12)
            .matmul(planes.matmul(batch(transpose(&along_x, lw, GX), GX, lw, GZ * 12)))
            .reshape([GZ, 12, p]);
        let coef = (planes * levels).sum_dim(0).reshape([3, 4, p]);

        // Correct the small image, then add the change, scaled up, to the full
        // one: only a small image's worth of memory for the transforms.
        let small = small.reshape([3, p]);
        let ones = Tensor::<2>::from_inner(Tensor::ones([1, p], &device));
        let small1 = Tensor::cat(vec![small.clone(), ones], 0).reshape([1, 4, p]);
        let change = ((coef * small1).sum_dim(1).reshape([3, p]) - small).reshape([3, lh, lw]);
        let change = up(up(change, 1), 2)
            .slice(s![.., 0..h, 0..w])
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

/// `[C, H, W]` averaged over `LOW` x `LOW` blocks to `[C, lh, lw]`; the
/// last row and column repeat where `H` or `W` don't divide evenly.
fn down(x: Tensor<3>, lh: usize, lw: usize) -> Tensor<3> {
    let [c, h, w] = x.dims();
    let x = pad_end(x, 1, lh * LOW - h);
    let x = pad_end(x, 2, lw * LOW - w);
    x.reshape([c, lh, LOW, lw, LOW])
        .mean_dim(4)
        .mean_dim(2)
        .reshape([c, lh, lw])
}

fn pad_end(x: Tensor<3>, axis: usize, n: usize) -> Tensor<3> {
    if n == 0 {
        return x;
    }
    let len = x.dims()[axis];
    let last = x.clone().narrow(axis, len - 1, 1).repeat_dim(axis, n);
    Tensor::cat(vec![x, last], axis)
}

/// `x` scaled up `LOW` (4) times along `axis` with linear interpolation at
/// pixel centers, the edge samples repeated outward. Slices only, no gather.
fn up(x: Tensor<3>, axis: usize) -> Tensor<3> {
    const _: () = assert!(LOW == 4, "the phase weights below are for 4x");
    let n = x.dims()[axis];
    let first = x.clone().narrow(axis, 0, 1);
    let last = x.clone().narrow(axis, n - 1, 1);
    let prev = Tensor::cat(vec![first, x.clone().narrow(axis, 0, n - 1)], axis);
    let next = Tensor::cat(vec![x.clone().narrow(axis, 1, n - 1), last], axis);
    let phases = vec![
        prev.clone() * 0.375 + x.clone() * 0.625,
        prev * 0.125 + x.clone() * 0.875,
        x.clone() * 0.875 + next.clone() * 0.125,
        x * 0.625 + next * 0.375,
    ];
    let mut dims = phases[0].dims();
    let stacked: Tensor<4> = Tensor::stack(phases, axis + 1);
    dims[axis] *= 4;
    stacked.reshape(dims)
}

/// `[rows, cols]` matrix of linear interpolation weights; row `r` samples at `pos(r)`.
fn tent_rows(rows: usize, cols: usize, pos: impl Fn(usize) -> f32) -> Vec<f32> {
    let mut m = vec![0.0; rows * cols];
    for r in 0..rows {
        let x = pos(r).clamp(0.0, (cols - 1) as f32);
        let i = (x.floor() as usize).min(cols - 1);
        let f = x - i as f32;
        m[r * cols + i] += 1.0 - f;
        if i + 1 < cols {
            m[r * cols + i + 1] += f;
        }
    }
    m
}

fn transpose(m: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut t = vec![0.0; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            t[c * rows + r] = m[r * cols + c];
        }
    }
    t
}
