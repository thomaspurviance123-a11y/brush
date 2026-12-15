// Modified by ViewerStudio (2026). Changes: see the git history at https://github.com/thomaspurviance123-a11y/brush
use brush_render::sh_adam::{self, ShAdamStep};
use burn::tensor::{ElementConversion, Int, Tensor};

/// Adam with per-component learning-rate scaling (via [`AdamState::scaling`])
/// and an in-place step for the SH coefficients
/// ([`AdamScaled::step_sh_in_place`]).
///
/// Hand-rolled rather than built on burn's `Adam`, which has neither. The
/// trainer also edits momentum tensors in place during refine (split/prune)
/// and swaps the transforms LR scaling every step; burn's low-level
/// `Optimizer` trait does now hand back live `Tensor` state rather than only
/// serialized records, so that part is no longer a blocker.
#[derive(Clone)]
pub(crate) struct AdamScaled {
    beta_1: f32,
    beta_2: f32,
    epsilon: f32,
}

/// Per-parameter momentum state. The SH coefficients share one second moment
/// per splat, so their `moment_2` has size 1 in trailing dims;
/// [`AdamState::map_momentum`] callers must stay shape-agnostic along those.
#[derive(Clone)]
pub(crate) struct MomentumState<const D: usize> {
    pub moment_1: Tensor<D>,
    pub moment_2: Tensor<D>,
    pub time: usize,
}

/// Per-parameter optimizer state.
#[derive(Clone)]
pub(crate) struct AdamState<const D: usize> {
    pub momentum: Option<MomentumState<D>>,
    /// Per-component learning rate scaling (e.g. different LR for means vs
    /// rotations vs scales within the transforms tensor).
    pub scaling: Option<Tensor<D>>,
}

impl<const D: usize> AdamState<D> {
    pub fn new() -> Self {
        Self {
            momentum: None,
            scaling: None,
        }
    }

    pub fn with_momentum(momentum: MomentumState<D>) -> Self {
        Self {
            momentum: Some(momentum),
            scaling: None,
        }
    }

    /// Apply `map_fn` to both momentum tensors (no-op before the first step).
    /// `map_fn` must be shape-agnostic along trailing dims since `moment_2`
    /// may have size-1 trailing dims (see [`MomentumState`]).
    pub fn map_momentum(&mut self, map_fn: impl Fn(Tensor<D>) -> Tensor<D>) {
        self.momentum = self.momentum.take().map(|mut moment| {
            moment.moment_1 = map_fn(moment.moment_1);
            moment.moment_2 = map_fn(moment.moment_2);
            moment
        });
    }
}

impl AdamScaled {
    pub fn new(epsilon: f32) -> Self {
        Self {
            beta_1: 0.9,
            beta_2: 0.999,
            epsilon,
        }
    }

    /// One Adam step for a single parameter. `tensor` and `grad` live on the
    /// inner (non-autodiff) backend; `state` is updated in place.
    pub fn step<const D: usize>(
        &self,
        lr: f64,
        tensor: Tensor<D>,
        grad: &Tensor<D>,
        state: &mut AdamState<D>,
    ) -> Tensor<D> {
        let (grad, momentum) = self.transform(grad, state.momentum.take());
        state.momentum = Some(momentum);

        let delta = if let Some(scale) = &state.scaling {
            grad * (scale.clone() * lr).unsqueeze()
        } else {
            grad * lr
        };
        tensor - delta
    }

    /// One Adam step for the SH coefficients `[N, C, 3]`, with one second moment
    /// per splat: the mean square of its gradient. Writes into `param` and the
    /// momentum directly; see [`sh_adam`] for why and for the gradient's layout.
    pub fn step_sh_in_place(
        &self,
        [lr_dc, lr_rest]: [f32; 2],
        param: &Tensor<3>,
        compact_grad: Tensor<3>,
        compact_from_global: Tensor<1, Int>,
        state: &mut AdamState<3>,
    ) {
        let momentum = state.momentum.as_mut().expect("SH momentum starts at zero");
        momentum.time += 1;
        let time = momentum.time as i32;
        sh_adam::step_in_place(
            param,
            &momentum.moment_1,
            &momentum.moment_2,
            compact_grad,
            compact_from_global,
            ShAdamStep {
                beta_1: self.beta_1,
                beta_2: self.beta_2,
                epsilon: self.epsilon,
                correction_1: 1.0 - self.beta_1.powi(time),
                correction_2: 1.0 - self.beta_2.powi(time),
                lr_dc,
                lr_rest,
            },
        );
    }

    fn transform<const D: usize>(
        &self,
        grad: &Tensor<D>,
        momentum_state: Option<MomentumState<D>>,
    ) -> (Tensor<D>, MomentumState<D>) {
        let grad_sq_for_moment = grad.clone().powi_scalar(2);

        let state = if let Some(mut state) = momentum_state {
            let factor = 1.0 - self.beta_1;
            state.moment_1 = state
                .moment_1
                .mul_scalar(self.beta_1)
                .add(grad.clone().mul_scalar(factor));

            let factor = 1.0 - self.beta_2;
            state.moment_2 = state
                .moment_2
                .mul_scalar(self.beta_2)
                .add(grad_sq_for_moment.mul_scalar(factor));

            state.time += 1;
            state
        } else {
            let factor = 1.0 - self.beta_1;
            let moment_1 = grad.clone().mul_scalar(factor);

            let factor = 1.0 - self.beta_2;
            let moment_2 = grad_sq_for_moment.mul_scalar(factor);

            MomentumState {
                moment_1,
                moment_2,
                time: 1,
            }
        };

        let time = (state.time as i32).elem();
        let moment_1_corrected = state
            .moment_1
            .clone()
            .mul_scalar(1f32 / (1f32 - self.beta_1.powi(time)));
        let moment_2_corrected = state
            .moment_2
            .clone()
            .mul_scalar(1f32 / (1f32 - self.beta_2.powi(time)));
        let grad = moment_1_corrected.div(moment_2_corrected.sqrt().add_scalar(self.epsilon));
        (grad, state)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::Distribution;

    /// The in-place SH step must do what the same step does as tensor ops.
    #[tokio::test]
    async fn sh_step_in_place_matches_tensor_ops() {
        let device = burn::tensor::Device::from(brush_cube::test_helpers::test_device().await);
        let (n, c, visible) = (1000, 16, 300);
        let uniform = |shape: [usize; 3]| {
            Tensor::<3>::random(shape, Distribution::Uniform(-1.0, 1.0), &device)
        };
        let adam = AdamScaled::new(1e-15);
        let [lr_dc, lr_rest] = [0.002f32, 0.0001];
        let param = uniform([n, c, 3]);
        // A buffer of its own: `param` must keep the old values.
        let in_place = param.clone() + 0.0;
        let mut state = AdamState::with_momentum(MomentumState {
            moment_1: Tensor::zeros([n, c, 3], &device),
            moment_2: Tensor::zeros([n, 1, 1], &device),
            time: 0,
        });
        // Every third splat is visible, the others read the zero row.
        let rows: Vec<i32> = (0..n)
            .map(|i| {
                if i % 3 == 0 && i / 3 < visible {
                    (i / 3 + 1) as i32
                } else {
                    0
                }
            })
            .collect();
        let inv = Tensor::<1, Int>::from_data(rows.as_slice(), &device);
        let lr = Tensor::<3>::full([1, 1, 1], lr_dc, &device);
        let lr = Tensor::cat(vec![lr, Tensor::full([1, c - 1, 1], lr_rest, &device)], 1);

        let mut expected = param;
        let mut m1 = Tensor::<3>::zeros([n, c, 3], &device);
        let mut m2 = Tensor::<3>::zeros([n, 1, 1], &device);
        for t in 1..=3 {
            let grad = uniform([visible, c, 3]) * 1e-4;
            let grad = Tensor::cat(vec![Tensor::zeros([1, c, 3], &device), grad], 0);
            let dense = grad.clone().select(0, inv.clone());
            let sq = dense.clone().powi_scalar(2).sum_dims(&[1, 2]) / (c * 3) as f32;
            m1 = m1 * 0.9 + dense * (1.0f32 - 0.9);
            m2 = m2 * 0.999 + sq * (1.0f32 - 0.999);
            let denom = (m2.clone() / (1.0f32 - 0.999f32.powi(t))).sqrt() + 1e-15;
            expected = expected - m1.clone() / (1.0f32 - 0.9f32.powi(t)) / denom * lr.clone();
            adam.step_sh_in_place([lr_dc, lr_rest], &in_place, grad, inv.clone(), &mut state);
        }
        let diff = (in_place - expected).abs().max();
        let diff = diff.into_scalar_async::<f32>().await.unwrap();
        assert!(diff < 1e-6, "largest difference {diff}");
    }
}
