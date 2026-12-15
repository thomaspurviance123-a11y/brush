// Modified by ViewerStudio (2026). Changes: see the git history at https://github.com/thomaspurviance123-a11y/brush
#[cfg(not(target_family = "wasm"))]
use std::path::Path;

use crate::pose::{PoseState, pixel_steps, pose_gradient};
use anyhow::Result;
use brush_dataset::scene::view_to_packed_data;
use brush_loss::{ImageLossConfig, image_loss, image_loss_eval, psnr_from_mse};
use brush_render::bwd;
use brush_render::camera::Camera;
use brush_render::gaussian_splats::Splats;
use brush_render::{AlphaMode, RenderAux, TextureMode, render_splats};
use burn::module::Module;
use burn::tensor::{Device, Int, Tensor, s};
use glam::Vec3;
use image::DynamicImage;

pub struct EvalSample {
    pub gt_img: DynamicImage,
    pub rendered: Tensor<3>,
    pub psnr: Tensor<1>,
    pub ssim: Tensor<1>,
    pub render_aux: RenderAux,
}

pub async fn eval_stats(
    splats: Splats,
    gt_cam: &Camera,
    gt_img: DynamicImage,
    alpha_mode: AlphaMode,
    device: &Device,
) -> Result<EvalSample> {
    let res = glam::uvec2(gt_img.width(), gt_img.height());

    let (gt_packed_data, _has_alpha) = view_to_packed_data(gt_img.clone(), alpha_mode);
    let gt_packed: Tensor<2, Int> = Tensor::from_data(gt_packed_data, device);

    // Render on reference black background.
    let (img, render_aux) =
        render_splats(splats, gt_cam, res, Vec3::ZERO, None, TextureMode::Float).await;
    let render_rgb = img.slice(s![.., .., 0..3]);

    // Simulate an 8-bit roundtrip for fair comparison.
    let render_rgb = (render_rgb * 255.0).round() / 255.0;

    let cfg = |l1, ssim| ImageLossConfig {
        l1_weight: l1,
        ssim_weight: ssim,
        composite_bg: None,
        mask: false,
        alpha_weight: 0.0,
    };
    // MSE = mean(L1^2) since |a - b|^2 == (a - b)^2.
    let mse = image_loss_eval(render_rgb.clone(), gt_packed.clone(), cfg(1.0, 0.0))
        .powi_scalar(2)
        .mean();
    let psnr = psnr_from_mse(mse);
    let ssim = image_loss_eval(render_rgb.clone(), gt_packed, cfg(0.0, 1.0)).mean();

    Ok(EvalSample {
        gt_img,
        psnr,
        ssim,
        rendered: render_rgb,
        render_aux,
    })
}

/// Move `camera` to where `splats` match the photo best. Only the pose changes,
/// so the score afterwards measures the splats and not the camera's error.
/// `depth` is the typical distance to the subject.
pub async fn align_camera(
    splats: &Splats,
    camera: Camera,
    gt_img: DynamicImage,
    alpha_mode: AlphaMode,
    depth: f32,
    steps: u32,
    device: &Device,
) -> Result<Camera> {
    // A coarse pass first: at full size a camera that is a few pixels off can get
    // stuck where the background fits and the subject doesn't.
    let coarse = gt_img.width().min(gt_img.height()) / 4;
    let mut camera = camera;
    if coarse >= 256 {
        let small = gt_img.resize_exact(
            gt_img.width() / 4,
            gt_img.height() / 4,
            image::imageops::FilterType::Triangle,
        );
        camera = align_at_size(splats, camera, small, alpha_mode, depth, steps, device).await?;
    }
    align_at_size(splats, camera, gt_img, alpha_mode, depth, steps, device).await
}

async fn align_at_size(
    splats: &Splats,
    camera: Camera,
    gt_img: DynamicImage,
    alpha_mode: AlphaMode,
    depth: f32,
    steps: u32,
    device: &Device,
) -> Result<Camera> {
    const START_PX: f32 = 0.2;
    const END_PX: f32 = 0.01;

    let res = glam::uvec2(gt_img.width(), gt_img.height());
    let (gt_packed, _has_alpha) = view_to_packed_data(gt_img, alpha_mode);
    let gt_packed: Tensor<2, Int> = Tensor::from_data(gt_packed, &device.clone().inner());
    let mut pose = PoseState::new(&camera);

    for step in 0..steps {
        let camera = pose.apply_to(camera);
        let diff_splats = splats.clone().train();
        let out = bwd::render_splats(diff_splats.clone(), &camera, res, Vec3::ZERO).await;
        let cfg = ImageLossConfig {
            l1_weight: 0.8,
            ssim_weight: -0.2,
            composite_bg: None,
            mask: false,
            alpha_weight: 0.0,
        };
        let grads = image_loss(out.img, gt_packed.clone(), cfg).backward();
        let Some(grad) = diff_splats.transforms.grad(&grads) else {
            break;
        };
        let transforms = diff_splats.transforms.val().inner();
        let grad: Vec<f32> = pose_gradient(transforms, grad, camera.position)
            .into_data_async()
            .await?
            .try_into_vec()?;
        let px = START_PX * (END_PX / START_PX).powf(step as f32 / steps as f32);
        let (angle, shift) = pixel_steps(&camera, res, depth);
        let grad = grad.as_slice().try_into()?;
        pose.update(grad, px * angle, px * shift);
    }
    Ok(pose.apply_to(camera))
}

impl EvalSample {
    #[cfg(not(target_family = "wasm"))]
    pub async fn save_to_disk(&self, path: &Path) -> anyhow::Result<()> {
        use image::Rgb32FImage;
        log::info!("Saving eval image to disk.");
        let img = self.rendered.clone();
        let [h, w, _] = [img.dims()[0], img.dims()[1], img.dims()[2]];
        let data = img.clone().into_data_async().await?.try_into_vec::<f32>()?;
        let img: image::DynamicImage = Rgb32FImage::from_raw(w as u32, h as u32, data)
            .expect("Failed to create image from tensor")
            .into();
        let img: image::DynamicImage = img.into_rgb8().into();
        let parent = path.parent().expect("Eval must have a filename");
        tokio::fs::create_dir_all(parent).await?;
        log::info!("Saving eval view to {path:?}");
        img.save(path)?;
        Ok(())
    }
}
