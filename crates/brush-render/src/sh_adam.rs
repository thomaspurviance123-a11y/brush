// Modified by ViewerStudio (2026). Changes: see the git history at https://github.com/thomaspurviance123-a11y/brush
//! One Adam step for the SH coefficients, written back into the buffers they
//! came from.
//!
//! The SH table is by far the largest tensor in training (48 of 59 floats per
//! splat). Run as tensor ops, the step needs a dense gradient and fresh outputs
//! next to the old parameter and momentum. Updating in place from the compact
//! gradient keeps just the parameter and its momentum.

use brush_cube::CubeTensor;
use burn::cubecl::{CubeDim, calculate_cube_count_elemwise};
use burn::tensor::{Int, Tensor};

use crate::burn_glue::{resolve_to_cube_float, resolve_to_cube_int};
use crate::kernels;

/// Scalars of one step. `correction_*` are Adam's bias corrections `1 - beta^t`.
#[derive(Clone, Copy, Debug)]
pub struct ShAdamStep {
    pub beta_1: f32,
    pub beta_2: f32,
    pub epsilon: f32,
    pub correction_1: f32,
    pub correction_2: f32,
    /// Learning rate of band 0.
    pub lr_dc: f32,
    /// Learning rate of the higher bands.
    pub lr_rest: f32,
}

fn in_place<const D: usize>(t: &Tensor<D>) -> CubeTensor {
    let t = resolve_to_cube_float(t.clone());
    assert!(
        t.is_contiguous(),
        "in-place update needs a contiguous tensor"
    );
    t
}

/// Updates `param` `[N, C, 3]`, `moment_1` (same shape) and `moment_2`
/// `[N, 1, 1]` in place. Every other handle to those buffers sees the new values.
///
/// `compact_grad` is `[visible + 1, C, 3]` with a zero row in front, and
/// `compact_from_global` `[N]` names each splat's row in it.
/// All tensors live on the inner (non-autodiff) backend.
pub fn step_in_place(
    param: &Tensor<3>,
    moment_1: &Tensor<3>,
    moment_2: &Tensor<3>,
    compact_grad: Tensor<3>,
    compact_from_global: Tensor<1, Int>,
    step: ShAdamStep,
) {
    let [num_splats, coeffs, channels] = param.dims();
    assert_eq!(moment_1.dims(), param.dims());
    assert_eq!(moment_2.dims(), [num_splats, 1, 1]);
    assert_eq!(compact_grad.dims()[1..], [coeffs, channels]);
    assert_eq!(compact_from_global.dims(), [num_splats]);

    let (param, moment_1) = (in_place(param), in_place(moment_1));
    let moment_2 = in_place(moment_2);
    let compact_grad = resolve_to_cube_float(compact_grad);
    let compact_from_global = resolve_to_cube_int(compact_from_global);
    let client = param.client.clone();
    let cube_dim = CubeDim::new_1d(kernels::sh_adam::WG_SIZE);
    let floats = coeffs * channels;
    kernels::sh_adam::sh_adam_moment_2_kernel::launch(
        &client,
        calculate_cube_count_elemwise(&client, num_splats, cube_dim),
        cube_dim,
        moment_2.clone().into_tensor_arg(),
        compact_grad.clone().into_tensor_arg(),
        compact_from_global.clone().into_tensor_arg(),
        num_splats as u32,
        floats as u32,
        step.beta_2,
    );
    kernels::sh_adam::sh_adam_update_kernel::launch(
        &client,
        calculate_cube_count_elemwise(&client, num_splats * floats, cube_dim),
        cube_dim,
        param.into_tensor_arg(),
        moment_1.into_tensor_arg(),
        moment_2.into_tensor_arg(),
        compact_grad.into_tensor_arg(),
        compact_from_global.into_tensor_arg(),
        num_splats as u32,
        floats as u32,
        step.beta_1,
        step.epsilon,
        step.correction_1,
        step.correction_2,
        step.lr_dc,
        step.lr_rest,
    );
}
