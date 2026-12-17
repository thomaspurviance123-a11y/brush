// Modified by ViewerStudio (2026). Changes: see the git history at https://github.com/thomaspurviance123-a11y/brush
use brush_process::DataSource;
use brush_process::create_process;
use glam::{EulerRot, Quat, Vec3};
use wasm_bindgen::prelude::*;

use crate::ui::UiMode;
use crate::ui::app::App;

// Run the static constructors (inventory/pliron registrations) once at
// startup. Without an explicit call, the wasm linker treats the module as
// "command-style" and re-runs every constructor at the start of *each*
// exported function, i.e. on every JS -> wasm callback. That made each
// training step spend most of its time re-registering pliron types.
unsafe extern "C" {
    fn __wasm_call_ctors();
}

#[wasm_bindgen(start)]
pub fn wasm_start() {
    // SAFETY: called exactly once, by wasm-bindgen, right after instantiation.
    unsafe { __wasm_call_ctors() };
}

// THREE.js Vector3 bindings.
#[wasm_bindgen]
extern "C" {
    #[wasm_bindgen(js_name = Vector3, js_namespace = THREE)]
    pub type ThreeVector3;

    #[wasm_bindgen(method, getter)]
    fn x(this: &ThreeVector3) -> f64;

    #[wasm_bindgen(method, getter)]
    fn y(this: &ThreeVector3) -> f64;

    #[wasm_bindgen(method, getter)]
    fn z(this: &ThreeVector3) -> f64;
}

impl ThreeVector3 {
    fn to_glam(&self) -> Vec3 {
        Vec3::new(self.x() as f32, self.y() as f32, self.z() as f32)
    }
}

// Wrapper for interop.
#[wasm_bindgen]
pub struct CameraSettings(crate::ui::app::CameraSettings);

#[wasm_bindgen]
impl CameraSettings {
    #[wasm_bindgen(constructor)]
    pub fn new(
        background: Option<ThreeVector3>,
        speed_scale: Option<f32>,
        min_focus_distance: Option<f32>,
        max_focus_distance: Option<f32>,
        min_pitch: Option<f32>,
        max_pitch: Option<f32>,
        min_yaw: Option<f32>,
        max_yaw: Option<f32>,
        splat_scale: Option<f32>,
        grid_enabled: Option<bool>,
    ) -> Self {
        Self(crate::ui::app::CameraSettings {
            speed_scale,
            splat_scale,
            clamping: crate::ui::camera_controls::CameraClamping {
                min_focus_distance,
                max_focus_distance,
                min_pitch,
                max_pitch,
                min_yaw,
                max_yaw,
            },
            background: background.map(|v| v.to_glam()),
            grid_enabled,
            controls: None,
        })
    }
}

#[derive(Clone)]
#[wasm_bindgen]
pub struct EmbeddedApp {
    runner: eframe::WebRunner,
}

#[wasm_bindgen]
#[allow(clippy::needless_pass_by_value)] // wasm_bindgen FFI types need pass by value
impl EmbeddedApp {
    /// Installs a panic hook, then returns.
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        // Also in release builds, so the Log tab shows training info (e.g. the
        // per-step timing breakdown).
        crate::ui::log_panel::install_global_logger(
            Box::new(crate::ui::log_panel::ConsoleLogger),
            log::LevelFilter::Info,
        );

        Self {
            runner: eframe::WebRunner::new(),
        }
    }

    /// Call this once from JavaScript to start the app, attaching it to the
    /// given canvas
    #[wasm_bindgen]
    pub async fn start(
        &self,
        canvas: web_sys::HtmlCanvasElement,
    ) -> Result<(), wasm_bindgen::JsValue> {
        // The GPU setup outlives the app: registering it again when the page
        // opens the view a second time panics.
        static GPU_SETUP: tokio::sync::OnceCell<()> = tokio::sync::OnceCell::const_new();
        GPU_SETUP
            .get_or_init(async || {
                brush_process::burn_init_setup().await;
            })
            .await;
        self.runner
            .start(
                canvas,
                eframe::WebOptions::default(),
                Box::new(|cc| Ok(Box::new(App::new(cc, None)))),
            )
            .await
            .map_err(|e| JsValue::from_str(&format!("Failed to start eframe: {e:?}")))?;
        Ok(())
    }

    #[wasm_bindgen]
    pub fn load_url(&self, url: &str) {
        if let Some(app) = self.runner.app_mut::<App>() {
            app.context().connect_to_process(create_process(
                DataSource::Url(url.to_owned()),
                async move |init| Some(init),
            ));
        }
    }

    #[wasm_bindgen]
    pub fn set_cam_settings(&self, settings: CameraSettings) {
        if let Some(app) = self.runner.app_mut::<App>() {
            app.context().set_cam_settings(&settings.0);
        }
    }

    #[wasm_bindgen]
    pub fn set_cam_fov(&self, fov: f64) {
        if let Some(app) = self.runner.app_mut::<App>() {
            app.context().set_cam_fov(fov);
        }
    }

    #[wasm_bindgen]
    pub fn set_cam_transform(&self, position: ThreeVector3, rotation_euler: ThreeVector3) {
        if let Some(app) = self.runner.app_mut::<App>() {
            let position = position.to_glam();
            // 'XYZ' matches the THREE.js default order.
            let rotation = Quat::from_euler(
                EulerRot::XYZ,
                rotation_euler.x() as f32,
                rotation_euler.y() as f32,
                rotation_euler.z() as f32,
            );
            app.context().set_cam_transform(position, rotation);
        }
    }

    #[wasm_bindgen]
    pub fn set_focal_point(
        &self,
        focal_point: ThreeVector3,
        focus_distance: f32,
        rotation_euler: ThreeVector3,
    ) {
        if let Some(app) = self.runner.app_mut::<App>() {
            // 'XYZ' matches the THREE.js default order.
            let rotation = Quat::from_euler(
                EulerRot::XYZ,
                rotation_euler.x() as f32,
                rotation_euler.y() as f32,
                rotation_euler.z() as f32,
            );
            let focal_point = focal_point.to_glam();
            app.context()
                .set_focal_point(focal_point, focus_distance, rotation);
        }
    }

    /// Start training on a dataset URL (e.g. a blob: URL of a zip with images/
    /// and sparse/0/). `config_json`: TrainStreamConfig fields (kebab-case) to
    /// change; the rest keep Brush's defaults.
    #[wasm_bindgen]
    pub fn train(&self, url: &str, config_json: &str) -> Result<(), JsValue> {
        self.start_training(DataSource::Url(url.to_owned()), config_json)
    }

    /// Like `train`, on files the page holds: `paths[i]` is the path of
    /// `files[i]` in the dataset. They are read when needed, so the dataset may
    /// be larger than the wasm heap.
    #[wasm_bindgen]
    pub fn train_files(
        &self,
        paths: Vec<String>,
        files: Vec<web_sys::Blob>,
        config_json: &str,
    ) -> Result<(), JsValue> {
        if paths.len() != files.len() {
            return Err(JsValue::from_str("Each file needs a path"));
        }
        let files = paths.into_iter().zip(files).collect();
        self.start_training(DataSource::Blobs(files), config_json)
    }

    fn start_training(&self, source: DataSource, config_json: &str) -> Result<(), JsValue> {
        let base = serde_json::to_value(brush_process::config::TrainStreamConfig::default())
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
        let patch: serde_json::Value =
            serde_json::from_str(config_json).map_err(|e| JsValue::from_str(&format!("config: {e}")))?;
        let mut merged = base;
        if let (Some(m), Some(p)) = (merged.as_object_mut(), patch.as_object()) {
            for (k, v) in p {
                if !m.contains_key(k) {
                    return Err(JsValue::from_str(&format!("config: unknown setting {k}")));
                }
                m.insert(k.clone(), v.clone());
            }
        }
        let config: brush_process::config::TrainStreamConfig =
            serde_json::from_value(merged).map_err(|e| JsValue::from_str(&format!("config: {e}")))?;
        let Some(mut app) = self.runner.app_mut::<App>() else {
            return Err(JsValue::from_str("Brush is not started"));
        };
        app.embed_units_per_meter = config.load_config.units_per_meter;
        app.embed_status = crate::ui::app::EmbedStatus { state: "loading".into(), ..Default::default() };
        app.context().connect_to_process(create_process(
            source,
            async move |_init| Some(config),
        ));
        Ok(())
    }

    /// The running process as JSON: state, iter, totalIters, splats, elapsedMs, error, warnings.
    #[wasm_bindgen]
    pub fn status(&self) -> String {
        self.runner
            .app_mut::<App>()
            .and_then(|app| serde_json::to_string(&app.embed_status).ok())
            .unwrap_or_else(|| "{\"state\":\"idle\"}".to_owned())
    }

    /// Log lines since the last call, one per line ("LEVEL message").
    #[wasm_bindgen]
    pub fn take_log(&self) -> String {
        crate::ui::log_panel::take_embed_log().join("\n")
    }

    #[wasm_bindgen]
    pub fn set_paused(&self, paused: bool) {
        if let Some(app) = self.runner.app_mut::<App>() {
            app.context().set_train_paused(paused);
        }
    }

    /// Focus area of the training, live: `[cx, cy, cz, qx, qy, qz, qw, sx, sy, sz]`
    /// (centre, rotation, full size in scene coordinates); an empty array clears it.
    #[wasm_bindgen]
    pub fn set_roi(&self, values: Vec<f32>) {
        brush_process::roi::set_live(brush_process::roi::RoiBox::from_slice(&values));
    }

    /// Stop the app and free its canvas (the page is closing the view).
    #[wasm_bindgen]
    pub fn destroy(&self) {
        if let Some(app) = self.runner.app_mut::<App>() {
            app.context().reset_session();
        }
        self.runner.destroy();
    }

    /// Stop and drop the running process.
    #[wasm_bindgen]
    pub fn reset(&self) {
        if let Some(mut app) = self.runner.app_mut::<App>() {
            app.context().reset_session();
            app.embed_status = crate::ui::app::EmbedStatus { state: "idle".into(), ..Default::default() };
            brush_process::roi::set_live(None);
        }
    }

    /// Mouse controls like the host's viewport ("" = Brush's own).
    #[wasm_bindgen]
    pub fn set_controls(&self, preset: &str, invert_zoom: bool, emulate_middle: bool) {
        if let Some(app) = self.runner.app_mut::<App>() {
            app.context().set_controls((!preset.is_empty()).then(|| crate::ui::camera_controls::ControlsPrefs {
                preset: preset.to_owned(),
                invert_zoom,
                emulate_middle,
            }));
        }
    }

    /// The current splats as a .ply file (Uint8Array), in the dataset's units.
    #[wasm_bindgen]
    pub fn export_ply(&self) -> wasm_bindgen_futures::js_sys::Promise {
        let job = self.runner.app_mut::<App>().and_then(|app| {
            let splats = app.context().current_splats().latest()?;
            Some((splats, app.context().up_axis(), app.embed_units_per_meter))
        });
        wasm_bindgen_futures::future_to_promise(async move {
            let Some((splats, up_axis, units)) = job else {
                return Err(JsValue::from_str("No splats yet"));
            };
            let data = brush_serde::splat_to_ply(splats.scaled(units), up_axis)
                .await
                .map_err(|e| JsValue::from_str(&e.to_string()))?;
            Ok(wasm_bindgen_futures::js_sys::Uint8Array::from(data.as_slice()).into())
        })
    }

    #[wasm_bindgen]
    pub fn set_ui_mode(&self, mode: UiMode) {
        if let Some(app) = self.runner.app_mut::<App>() {
            app.context().set_ui_mode(mode);
        }
    }
}
