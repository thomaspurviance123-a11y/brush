// Modified by ViewerStudio (2026). Changes: see the git history at https://github.com/thomaspurviance123-a11y/brush
#![recursion_limit = "256"]

pub mod config;
pub mod load_image;
pub mod scene;
pub mod scene_loader;

mod formats;

pub use formats::{DatasetLoadResult, load_dataset};

use glam::{Quat, Vec3};
use scene::Scene;
use scene::SceneView;

#[derive(Clone)]
pub struct Dataset {
    pub train: Scene,
    pub eval: Option<Scene>,
}

impl Dataset {
    pub fn empty() -> Self {
        Self {
            train: Scene::new(vec![]),
            eval: None,
        }
    }

    pub fn from_views(train_views: Vec<SceneView>, eval_views: Vec<SceneView>) -> Self {
        Self {
            train: Scene::new(train_views),
            eval: if eval_views.is_empty() {
                None
            } else {
                Some(Scene::new(eval_views))
            },
        }
    }

    /// The vertical axis from the photographer holding the camera level: the
    /// direction at right angles to the horizon of all views. The layout of the
    /// camera positions says little here, around an object they spread about
    /// equally in every direction.
    ///
    /// Like the PLY "Vertical axis" comment, the result is the axis that -Y is
    /// turned onto to level the scene: the up direction with x and z negated.
    pub fn estimate_up(&self) -> Vec3 {
        let eval_views = self.eval.iter().flat_map(|e| e.views.as_slice());
        let views = self.train.views.iter().chain(eval_views);
        vertical_axis(views.map(|v| v.camera.rotation))
    }
}

fn vertical_axis(rotations: impl Iterator<Item = Quat>) -> Vec3 {
    /// Pull towards the average "up", for views that all look the same way.
    const MEAN_UP_WEIGHT: f32 = 0.02;

    let rotations: Vec<_> = rotations.collect();
    let mean_up: Vec3 = rotations.iter().map(|&r| r * Vec3::NEG_Y).sum();
    let Some(mean_up) = mean_up.try_normalize() else {
        return Vec3::NEG_Y;
    };
    // Minimize sum((right . up)^2) / n - weight * (mean_up . up)^2. The average
    // alone leans over when the photos look down from one side only.
    let mut up = mean_up;
    for _ in 0..300 {
        let horizon: Vec3 = rotations
            .iter()
            .map(|&r| r * Vec3::X)
            .map(|right| right * right.dot(up))
            .sum();
        let slope = horizon / rotations.len() as f32 - mean_up * (MEAN_UP_WEIGHT * mean_up.dot(up));
        up = (up - slope).normalize();
    }
    Vec3::new(-up.x, up.y, -up.z)
}

#[cfg(test)]
mod tests {
    use super::vertical_axis;
    use core::f32::consts::TAU;
    use glam::{Quat, Vec3};
    use wasm_bindgen_test::wasm_bindgen_test;

    #[wasm_bindgen_test(unsupported = test)]
    fn vertical_axis_levels_a_tilted_orbit() {
        let tilts = [
            Quat::IDENTITY,
            Quat::from_rotation_x(0.8),
            Quat::from_rotation_z(-0.6),
            Quat::from_rotation_x(1.2) * Quat::from_rotation_z(0.9),
        ];
        for tilt in tilts {
            // Level cameras looking down, all around and from one side only.
            for part in [1.0, 0.25] {
                let cams = (0..12).map(|i| {
                    tilt * Quat::from_rotation_y(i as f32 / 12.0 * TAU * part)
                        * Quat::from_rotation_x(-0.6)
                });
                // As the viewer applies it.
                let level = Quat::from_rotation_arc(Vec3::NEG_Y, vertical_axis(cams));
                let up = level * tilt * Vec3::NEG_Y;
                assert!(up.distance(Vec3::NEG_Y) < 0.07, "up is {up}");
            }
        }
    }
}
