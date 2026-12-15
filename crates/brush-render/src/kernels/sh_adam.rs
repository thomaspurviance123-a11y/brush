// Modified by ViewerStudio (2026). Changes: see the git history at https://github.com/thomaspurviance123-a11y/brush
//! Adam step for the SH coefficients, in place (see [`crate::sh_adam`]).
//!
//! Two passes: one thread per splat reduces its gradient into the second
//! moment, then one thread per float updates parameter and first moment.
//! Neighbouring threads of the second write neighbouring floats; a single pass
//! with a loop over each splat's floats scatters those writes and runs several
//! times slower.

use burn::cubecl;
use burn::cubecl::cube;
use burn::cubecl::prelude::*;

pub const WG_SIZE: u32 = 256;

#[cube(launch)]
pub fn sh_adam_moment_2_kernel(
    moment_2: &mut Tensor<f32>,
    compact_grad: &Tensor<f32>,
    compact_from_global: &Tensor<u32>,
    num_splats: u32,
    floats: u32,
    beta_2: f32,
) {
    let splat = ABSOLUTE_POS as u32;
    if splat >= num_splats {
        terminate!();
    }
    // Row 0 of the compact gradient is all zeros and stands for culled splats.
    let row = compact_from_global[splat as usize];
    let mut sq = 0.0f32;
    if row > 0u32 {
        for i in 0..floats {
            let g = compact_grad[(row * floats + i) as usize];
            sq += g * g;
        }
    }
    moment_2[splat as usize] =
        moment_2[splat as usize] * beta_2 + sq / f32::cast_from(floats) * (1.0f32 - beta_2);
}

#[cube(launch)]
#[allow(clippy::too_many_arguments)]
pub fn sh_adam_update_kernel(
    param: &mut Tensor<f32>,
    moment_1: &mut Tensor<f32>,
    moment_2: &Tensor<f32>,
    compact_grad: &Tensor<f32>,
    compact_from_global: &Tensor<u32>,
    num_splats: u32,
    floats: u32,
    beta_1: f32,
    epsilon: f32,
    correction_1: f32,
    correction_2: f32,
    lr_dc: f32,
    lr_rest: f32,
) {
    let at = ABSOLUTE_POS as u32;
    if at >= num_splats * floats {
        terminate!();
    }
    let splat = at / floats;
    let i = at - splat * floats;
    let g = compact_grad[(compact_from_global[splat as usize] * floats + i) as usize];
    let m1 = moment_1[at as usize] * beta_1 + g * (1.0f32 - beta_1);
    moment_1[at as usize] = m1;
    let denom = f32::sqrt(moment_2[splat as usize] / correction_2) + epsilon;
    let lr = select(i < 3u32, lr_dc, lr_rest);
    param[at as usize] -= m1 / correction_1 / denom * lr;
}
