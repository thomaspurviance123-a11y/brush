// Modified by ViewerStudio (2026). Changes: see the git history at https://github.com/thomaspurviance123-a11y/brush
//! Camera pose refinement.
//!
//! Moving a camera looks the same as moving every splat the opposite way, so
//! the gradient of the camera pose is a sum over the splat gradients the
//! backward pass already produced. No extra render is needed.

use brush_render::camera::Camera;
use burn::tensor::{Tensor, s};
use glam::{Quat, Vec3};
use hashbrown::HashMap;

const BETA_1: f32 = 0.9;
/// Each view only gets one update per pass over the photos, so the second
/// moment has to settle faster than Adam's usual 0.999.
const BETA_2: f32 = 0.99;

/// Read pending gradients back in groups, so most steps don't wait on the GPU.
const MAX_PENDING: usize = 64;

/// Steps before poses start moving, so they don't chase the unformed splats.
pub const POSE_START_STEP: u32 = 500;

/// Pose learning rate at the end of training, relative to the start.
const FINAL_LR_FRAC: f32 = 0.05;

/// Gradient of the loss with regard to the camera, in world axes:
/// `[position (3), rotation about the camera center (3)]`.
///
/// `transforms` and `grad` are `[N, 10]` on the inner backend. Rotating the
/// camera in place doesn't change the view directions, while the splat
/// gradient includes their effect on the color. That part is left in: it is
/// smaller than the projection's by about the focal length in pixels.
pub fn pose_gradient(transforms: Tensor<2>, grad: Tensor<2>, camera_pos: Vec3) -> Tensor<1> {
    let device = transforms.device();
    let pos = Tensor::<1>::from_floats([camera_pos.x, camera_pos.y, camera_pos.z], &device)
        .reshape([1, 3]);
    let arm = transforms.clone().slice(s![.., 0..3]) - pos;
    let quat_w = transforms.clone().slice(s![.., 3..4]);
    let quat_v = transforms.slice(s![.., 4..7]);

    let g_mean = grad.clone().slice(s![.., 0..3]);
    let g_quat_w = grad.clone().slice(s![.., 3..4]);
    let g_quat_v = grad.slice(s![.., 4..7]);

    // Turning a splat by a small angle `a` moves its mean by `a x arm` and
    // its quaternion by `0.5 * (0, a) * q`.
    let turn_mean = cross(arm, g_mean.clone());
    let turn_quat = quat_w * g_quat_v.clone() - g_quat_w * quat_v.clone() + cross(quat_v, g_quat_v);
    let turn = turn_mean + turn_quat * 0.5;

    Tensor::cat(vec![g_mean, turn], 1)
        .sum_dim(0)
        .neg()
        .reshape([6])
}

fn cross(a: Tensor<2>, b: Tensor<2>) -> Tensor<2> {
    let axis = |t: &Tensor<2>, i: usize| t.clone().slice(s![.., i..i + 1]);
    let (ax, ay, az) = (axis(&a, 0), axis(&a, 1), axis(&a, 2));
    let (bx, by, bz) = (axis(&b, 0), axis(&b, 1), axis(&b, 2));
    Tensor::cat(
        vec![
            ay.clone() * bz.clone() - az.clone() * by.clone(),
            az * bx.clone() - ax.clone() * bz,
            ax * by - ay * bx,
        ],
        1,
    )
}

/// Angle between two nearly equal rotations. `Quat::angle_between` goes through
/// the cosine, which can't resolve turns below about 0.04 degrees in f32.
pub fn turn_degrees(a: Quat, b: Quat) -> f32 {
    (2.0 * (a.inverse() * b).xyz().length().min(1.0).asin()).to_degrees()
}

/// One camera pose and its Adam state.
#[derive(Clone, Copy, Debug)]
pub struct PoseState {
    pub position: Vec3,
    pub rotation: Quat,
    moment_1: [f32; 6],
    moment_2: [f32; 6],
    updates: i32,
}

impl PoseState {
    pub fn new(camera: &Camera) -> Self {
        Self {
            position: camera.position,
            rotation: camera.rotation,
            moment_1: [0.0; 6],
            moment_2: [0.0; 6],
            updates: 0,
        }
    }

    pub fn apply_to(&self, camera: Camera) -> Camera {
        Camera {
            position: self.position,
            rotation: self.rotation,
            ..camera
        }
    }

    /// One Adam step in the camera's own axes. `angle_step` (radians) and
    /// `move_step` (world units) are the step sizes.
    pub fn update(&mut self, grad: [f32; 6], angle_step: f32, move_step: f32) {
        if grad.iter().any(|g| !g.is_finite()) {
            return;
        }
        let to_local = self.rotation.inverse();
        let g_move = to_local * Vec3::new(grad[0], grad[1], grad[2]);
        let g_turn = to_local * Vec3::new(grad[3], grad[4], grad[5]);
        let local = [g_move.x, g_move.y, g_move.z, g_turn.x, g_turn.y, g_turn.z];

        self.updates += 1;
        let fix_1 = 1.0 - BETA_1.powi(self.updates);
        let fix_2 = 1.0 - BETA_2.powi(self.updates);
        let mut step = [0.0f32; 6];
        for (i, g) in local.into_iter().enumerate() {
            self.moment_1[i] = BETA_1 * self.moment_1[i] + (1.0 - BETA_1) * g;
            self.moment_2[i] = BETA_2 * self.moment_2[i] + (1.0 - BETA_2) * g * g;
            step[i] = -(self.moment_1[i] / fix_1) / ((self.moment_2[i] / fix_2).sqrt() + 1e-15);
        }
        self.position += self.rotation * (Vec3::new(step[0], step[1], step[2]) * move_step);
        let turn = Vec3::new(step[3], step[4], step[5]) * angle_step;
        self.rotation = (self.rotation * Quat::from_scaled_axis(turn)).normalize();
    }
}

/// How far an update of one pixel turns or moves a camera:
/// `(radians, world units)`. `depth` is the typical distance to the subject.
pub fn pixel_steps(camera: &Camera, img_size: glam::UVec2, depth: f32) -> (f32, f32) {
    let angle = 1.0 / camera.focal(img_size).x.max(1.0);
    (angle, angle * depth)
}

struct PendingGrad {
    view: usize,
    grad: Tensor<1>,
    angle_step: f32,
    move_step: f32,
}

/// Refines the pose of every training view.
pub struct PoseRefiner {
    lr: f32,
    total_steps: u32,
    views: HashMap<usize, (Camera, PoseState)>,
    pending: Vec<PendingGrad>,
}

impl PoseRefiner {
    /// `lr` is the size of the first updates in pixels of the training image.
    pub fn new(lr: f32, total_steps: u32) -> Self {
        Self {
            lr,
            total_steps,
            views: HashMap::new(),
            pending: Vec::new(),
        }
    }

    /// The current pose for `view`, which starts out as `camera`.
    pub async fn camera(&mut self, view: usize, camera: Camera) -> Camera {
        if self.pending.len() >= MAX_PENDING || self.pending.iter().any(|p| p.view == view) {
            self.flush().await;
        }
        let (_, pose) = self
            .views
            .entry(view)
            .or_insert_with(|| (camera, PoseState::new(&camera)));
        pose.apply_to(camera)
    }

    /// Queue this step's pose gradient; `(angle, move)` come from [`pixel_steps`].
    pub fn push(&mut self, view: usize, grad: Tensor<1>, step: u32, (angle, shift): (f32, f32)) {
        let progress = (step as f32 / self.total_steps.max(1) as f32).min(1.0);
        let lr = self.lr * FINAL_LR_FRAC.powf(progress);
        self.pending.push(PendingGrad {
            view,
            grad,
            angle_step: lr * angle,
            move_step: lr * shift,
        });
    }

    /// Read the queued gradients back and apply them.
    pub async fn flush(&mut self) {
        if self.pending.is_empty() {
            return;
        }
        let pending = std::mem::take(&mut self.pending);
        let grads = Tensor::cat(pending.iter().map(|p| p.grad.clone()).collect(), 0);
        let grads: Vec<f32> = grads
            .into_data_async()
            .await
            .expect("Failed to read pose gradients")
            .try_into_vec()
            .expect("Failed to convert pose gradients");
        for (p, grad) in pending.iter().zip(grads.chunks_exact(6)) {
            if let Some((_, pose)) = self.views.get_mut(&p.view) {
                let grad = grad.try_into().expect("Pose gradients have 6 values");
                pose.update(grad, p.angle_step, p.move_step);
            }
        }
    }

    /// Median turn (degrees) and move (world units) of the views so far, and
    /// the move all views share (drift of the whole scene).
    pub fn summary(&self) -> Option<(f32, f32, f32)> {
        if self.views.is_empty() {
            return None;
        }
        let mut turns = Vec::with_capacity(self.views.len());
        let mut moves = Vec::with_capacity(self.views.len());
        let mut shared = Vec3::ZERO;
        for (start, pose) in self.views.values() {
            turns.push(turn_degrees(start.rotation, pose.rotation));
            moves.push(start.position.distance(pose.position));
            shared += pose.position - start.position;
        }
        turns.sort_by(f32::total_cmp);
        moves.sort_by(f32::total_cmp);
        Some((
            turns[turns.len() / 2],
            moves[moves.len() / 2],
            shared.length() / self.views.len() as f32,
        ))
    }
}
