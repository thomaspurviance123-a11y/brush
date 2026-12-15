// Modified by ViewerStudio (2026). Changes: see the git history at https://github.com/thomaspurviance123-a11y/brush
//! Camera pose refinement: the gradient against finite differences, and
//! recovery of a camera that was moved on purpose.

use brush_render::bwd::render_splats_with_pass;
use brush_render::gaussian_splats::{RasterPass, SplatRenderMode, Splats};
use brush_render::{
    AlphaMode, TextureMode, camera::Camera, kernels::camera_model::CameraModel, render_splats,
};
use brush_train::eval::align_camera;
use brush_train::pose::pose_gradient;
use burn::tensor::{Device, Tensor, s};
use glam::{Quat, Vec3};

const IMG: glam::UVec2 = glam::uvec2(64, 48);

async fn device() -> Device {
    Device::from(brush_cube::test_helpers::test_device().await).autodiff()
}

/// A rotated, off-center camera, so every axis of the pose is exercised.
fn camera() -> Camera {
    let rotation = Quat::from_euler(glam::EulerRot::XYZ, 0.3, -0.4, 0.2);
    Camera::new(
        rotation * Vec3::new(0.1, -0.05, -3.0),
        rotation,
        0.6,
        0.5,
        glam::vec2(0.52, 0.47),
        CameraModel::Pinhole,
    )
}

/// Splats of different color, shape and depth around the origin.
fn splats(n: usize, log_scale: f32, device: &Device) -> Splats {
    let wave = |i: usize, k: f32| (i as f32 * k + k).sin();
    let mut data = (vec![], vec![], vec![], vec![], vec![]);
    for i in 0..n {
        data.0
            .extend([0.55 * wave(i, 1.7), 0.4 * wave(i, 2.9), 0.5 * wave(i, 4.1)]);
        // Not normalized on purpose, like during training.
        data.1
            .extend([0.9, wave(i, 0.7), 0.6 * wave(i, 1.3), 0.4 * wave(i, 2.3)]);
        data.2
            .extend([log_scale, log_scale - 0.7, log_scale - 0.3 * wave(i, 3.1)]);
        data.3
            .extend([wave(i, 0.9), wave(i, 1.9), wave(i, 3.3)].map(|v| 0.6 + 0.8 * v));
        data.4.push(1.5 + wave(i, 5.3));
    }
    Splats::from_raw(
        data.0,
        data.1,
        data.2,
        data.3,
        data.4,
        SplatRenderMode::Default,
        device,
    )
}

/// A loss that changes with every direction the picture can move in.
async fn loss(splats: Splats, camera: &Camera, device: &Device) -> Tensor<1> {
    let out = render_splats_with_pass(
        splats,
        camera,
        IMG,
        Vec3::ZERO,
        RasterPass::BackwardSmoothCutoff,
    )
    .await;
    let weights: Vec<f32> = (0..IMG.y * IMG.x)
        .map(|i| {
            let (x, y) = ((i % IMG.x) as f32, (i / IMG.x) as f32);
            (0.11 * x + 0.5).sin() + (0.17 * y).cos() + 0.02 * x * (0.1 * y).sin()
        })
        .collect();
    let weights = Tensor::<1>::from_floats(weights.as_slice(), device).reshape([
        IMG.y as i32,
        IMG.x as i32,
        1,
    ]);
    (out.img.slice(s![.., .., 0..3]) * weights).mean()
}

#[tokio::test]
async fn pose_gradient_matches_finite_difference() {
    let device = device().await;
    let cam = camera();
    let splats = splats(12, -1.5, &device);

    let grads = loss(splats.clone(), &cam, &device).await.backward();
    let grad = splats.transforms.grad(&grads).expect("transforms gradient");
    let analytic: Vec<f32> = pose_gradient(splats.transforms.val().inner(), grad, cam.position)
        .into_data_async()
        .await
        .expect("readback")
        .try_into_vec()
        .expect("vec");

    let largest = analytic.iter().fold(0.0f32, |m, g| m.max(g.abs()));
    assert!(largest > 1e-3, "test loss doesn't depend on the pose");
    for (i, an) in analytic.iter().enumerate() {
        let mut best = f32::MAX;
        for eps in [1e-2f32, 3e-3, 1e-3] {
            let mut sides = [0.0f32; 2];
            for (side, sign) in sides.iter_mut().zip([1.0f32, -1.0]) {
                let mut offset = [0.0f32; 3];
                offset[i % 3] = eps * sign;
                let offset = Vec3::from(offset);
                let mut moved = cam;
                if i < 3 {
                    moved.position += offset;
                } else {
                    moved.rotation = (Quat::from_scaled_axis(offset) * cam.rotation).normalize();
                }
                *side = loss(splats.clone(), &moved, &device)
                    .await
                    .into_scalar_async::<f32>()
                    .await
                    .expect("loss");
            }
            let num = (sides[0] - sides[1]) / (2.0 * eps);
            if (num - an).abs() < (best - an).abs() {
                best = num;
            }
        }
        println!("pose[{i}]: numeric {best:.6}, analytic {an:.6}");
        assert!(
            (best - an).abs() < 0.03 * largest,
            "pose[{i}]: numeric {best} vs analytic {an}"
        );
    }
}

#[tokio::test]
async fn align_recovers_a_moved_camera() {
    let device = device().await;
    let truth = camera();
    let size = glam::uvec2(192, 144);
    let splats = splats(60, -2.6, &device);
    let (img, _) = render_splats(
        splats.clone(),
        &truth,
        size,
        Vec3::ZERO,
        None,
        TextureMode::Float,
    )
    .await;
    let photo: Vec<f32> = img
        .slice(s![.., .., 0..3])
        .into_data_async()
        .await
        .expect("readback")
        .try_into_vec()
        .expect("vec");
    let photo = image::DynamicImage::from(
        image::Rgb32FImage::from_raw(size.x, size.y, photo).expect("image size"),
    )
    .into_rgb8();

    // About three pixels off.
    let pixel = 1.0 / truth.focal(size).x;
    let mut moved = truth;
    moved.position += Vec3::new(1.5, -1.0, 2.0) * pixel * 3.0;
    moved.rotation =
        (Quat::from_scaled_axis(Vec3::new(2.0, 1.5, -2.0) * pixel) * moved.rotation).normalize();

    // Screen error over points of the scene: pose errors that cancel out in
    // the picture don't count.
    let error = |cam: &Camera| {
        let focal = cam.focal(size);
        let project = |cam: &Camera, p: Vec3| {
            let p = cam.world_to_local().transform_point3(p);
            glam::vec2(p.x * focal.x, p.y * focal.y) / p.z
        };
        let points = (0..27).map(|i| {
            let axis = |d: i32| (i / d % 3 - 1) as f32 * 0.4;
            Vec3::new(axis(1), axis(3), axis(9))
        });
        points
            .map(|p| project(cam, p).distance(project(&truth, p)))
            .sum::<f32>()
            / 27.0
    };
    let aligned = align_camera(
        &splats,
        moved,
        photo.into(),
        AlphaMode::Transparent,
        3.0,
        150,
        &device,
    )
    .await
    .expect("align");
    println!(
        "screen error {:.3} px -> {:.3} px",
        error(&moved),
        error(&aligned)
    );
    assert!(error(&moved) > 1.0, "test camera isn't off enough");
    assert!(error(&aligned) < 0.1, "still {} px off", error(&aligned));
}
