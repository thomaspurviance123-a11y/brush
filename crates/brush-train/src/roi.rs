// Added by ViewerStudio (2026).
//! Focus area (region of interest): an oriented box where training spends its
//! splats and effort. Splats whose ray from the current camera misses the box
//! only fill background pixels; they learn slower, and new splats go mostly
//! into the box. The box can change while training runs ([`set_live`]).

use std::sync::RwLock;

use burn::tensor::{Tensor, TensorData};
use glam::{Mat3, Quat, Vec3};

/// Share of new splats placed inside the box when the config says "auto".
pub const AUTO_GROWTH_INSIDE: f32 = 0.9;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RoiBox {
    pub center: Vec3,
    pub rotation: Quat,
    /// Half the box size along its own axes.
    pub half: Vec3,
}

impl RoiBox {
    /// From `[cx, cy, cz, qx, qy, qz, qw, sx, sy, sz]` (s = full size), as in the config.
    pub fn from_slice(v: &[f32]) -> Option<Self> {
        let [cx, cy, cz, qx, qy, qz, qw, sx, sy, sz] = *v else {
            return None;
        };
        let rotation = Quat::from_xyzw(qx, qy, qz, qw);
        let half = Vec3::new(sx, sy, sz) * 0.5;
        (v.iter().all(|x| x.is_finite()) && rotation.length() > 1e-6 && half.min_element() > 0.0)
            .then(|| Self {
                center: Vec3::new(cx, cy, cz),
                rotation: rotation.normalize(),
                half,
            })
    }

    /// The 8 corners, for drawing.
    pub fn corners(&self) -> [Vec3; 8] {
        std::array::from_fn(|i| {
            let s = Vec3::new(
                if i & 1 == 0 { -1.0 } else { 1.0 },
                if i & 2 == 0 { -1.0 } else { 1.0 },
                if i & 4 == 0 { -1.0 } else { 1.0 },
            );
            self.center + self.rotation * (s * self.half)
        })
    }

    fn to_local(self, p: Vec3) -> Vec3 {
        self.rotation.inverse() * (p - self.center)
    }

    /// `[N, 3]` means → box coordinates scaled so the box is `[-1, 1]³`.
    fn local_means(&self, means: Tensor<2>) -> Tensor<2> {
        let device = means.device();
        // Row vectors: local_i = (p - c) · axis_i / half_i, axis_i = column i of R.
        let r = Mat3::from_quat(self.rotation);
        let mut cols = [0.0f32; 9];
        for i in 0..3 {
            let axis = r.col(i) / self.half[i];
            for j in 0..3 {
                cols[j * 3 + i] = axis[j];
            }
        }
        let mat = Tensor::<2>::from_data(TensorData::new(cols.to_vec(), [3, 3]), &device);
        let center = Tensor::<1>::from_floats(self.center.to_array(), &device).reshape([1, 3]);
        (means - center).matmul(mat)
    }

    /// Per splat: is its mean inside the box? `[N]` as 0/1.
    pub fn inside(&self, means: Tensor<2>) -> Tensor<1> {
        let local = self.local_means(means);
        local
            .abs()
            .max_dim(1)
            .squeeze_dim::<1>(1)
            .lower_equal_elem(1.0)
            .float()
    }

    /// Per splat: does the ray from `camera` through its mean (and beyond) hit
    /// the box? `[N]` as 0/1. Splats inside the box always hit.
    pub fn ray_hits(&self, means: Tensor<2>, camera: Vec3) -> Tensor<1> {
        let device = means.device();
        let origin = self.to_local(camera) / self.half;
        let local = self.local_means(means);
        let o = Tensor::<1>::from_floats(origin.to_array(), &device).reshape([1, 3]);
        let dir = local - o.clone();
        // Keep away from 0 so the slab distances stay finite.
        let tiny = dir.clone().abs().lower_elem(1e-12).float() * 1e-12;
        let dir = dir + tiny;
        let t1 = (o.clone().neg() - 1.0) / dir.clone();
        let t2 = (o.neg() + 1.0) / dir;
        let near = t1
            .clone()
            .min_pair(t2.clone())
            .max_dim(1)
            .squeeze_dim::<1>(1);
        let far = t1.max_pair(t2).min_dim(1).squeeze_dim::<1>(1);
        far.clone()
            .greater_equal(near.clamp_min(0.0))
            .bool_and(far.greater_equal_elem(0.0))
            .float()
    }
}

static LIVE: RwLock<Option<RoiBox>> = RwLock::new(None);

/// Set (or clear) the box the running training uses; takes effect on the next step.
pub fn set_live(roi: Option<RoiBox>) {
    if let Ok(mut live) = LIVE.write() {
        *live = roi;
    }
}

pub fn live() -> Option<RoiBox> {
    LIVE.read().ok().and_then(|r| *r)
}
