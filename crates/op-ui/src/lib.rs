//! Dual-target `eframe`/`egui` + `wgpu` clinician workstation crate.
//!
//! - Native desktop entrypoint: `src/main.rs` (`std::thread` background meshing, `std::fs` `.opproj`).
//! - Browser WASM entrypoint: `#[wasm_bindgen(start)]` below (`<= 8 ms/frame` time-sliced `fidget::vm`
//!   preview meshing, Blob/File upload & download).

pub mod app;
pub mod jobs;
#[cfg(feature = "openapi")]
pub mod openapi;
pub mod project_io;
pub mod state;
pub mod viewport;

pub use app::OpUiApp;
#[cfg(not(target_arch = "wasm32"))]
pub use jobs::{FeaJobOutput, FeaJobPoll, FeaJobRunner};
pub use jobs::{
    run_sparse_flushability, JobPoll, JobProgress, JobRunner, LatticeJobOutput, ShimKitJobOutput,
    ShimKitJobRunner, ShimKitPoll, TimeSlicedRunner, TimeSlicedShimRunner,
};
#[cfg(not(target_arch = "wasm32"))]
pub use state::FeaJobInput;
pub use state::{
    AdvancedParams, ClinicalParams, ClinicianState, ComfortBrimSectorPreset, DeviceKind,
    FeaOptimizationSummary, GeneratedShimKitSummary, LatticeJobInput, LinerSkinOption,
    PendingShimRegion, ShimKitJobInput, SplintMaterialOption, SplintParams, SplintPatternOption,
    SplintSideOption, WizardStep,
};
pub use viewport::{HeatmapMode, ViewportState};

#[cfg(target_arch = "wasm32")]
use wasm_bindgen::prelude::wasm_bindgen;
#[cfg(target_arch = "wasm32")]
use wasm_bindgen::JsValue;

/// Browser WASM entrypoint mounting [`OpUiApp`] onto `<canvas id="op_ui_canvas">`.
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen(start)]
pub fn start_wasm() -> Result<(), JsValue> {
    use wasm_bindgen::JsCast;

    eframe::WebLogger::init(log::LevelFilter::Info).ok();
    let mut web_options = eframe::WebOptions::default();
    web_options.depth_buffer = viewport::VIEWPORT_DEPTH_BUFFER_BITS;

    let window = web_sys::window().ok_or_else(|| JsValue::from_str("Missing window"))?;
    let document = window
        .document()
        .ok_or_else(|| JsValue::from_str("Missing document"))?;
    let canvas_el = document
        .get_element_by_id("op_ui_canvas")
        .or_else(|| document.query_selector("canvas").ok().flatten())
        .ok_or_else(|| JsValue::from_str("No <canvas> element found for op-ui"))?;
    let canvas: web_sys::HtmlCanvasElement = canvas_el
        .dyn_into()
        .map_err(|_| JsValue::from_str("Element #op_ui_canvas is not an HtmlCanvasElement"))?;

    let document_clone = document.clone();
    let canvas_focus = canvas.clone();
    wasm_bindgen_futures::spawn_local(async move {
        let runner = eframe::WebRunner::new();
        match runner
            .start(
                canvas,
                web_options,
                Box::new(|cc| Ok(Box::new(OpUiApp::new(cc)))),
            )
            .await
        {
            Ok(()) => {
                if let Some(overlay) = document_clone.get_element_by_id("loading-overlay") {
                    overlay.remove();
                }
                let _ = canvas_focus.focus();
            }
            Err(err) => {
                let msg = format!("Failed to start op-ui WebRunner: {err:?}");
                log::error!("{msg}");
                if let Some(overlay) = document_clone.get_element_by_id("loading-overlay") {
                    let _ = overlay.set_attribute("class", "");
                }
                if let Some(track) = document_clone.get_element_by_id("loading-track") {
                    let _ = track.set_attribute("style", "display: none;");
                }
                if let Some(message) = document_clone.get_element_by_id("loading-message") {
                    message.set_text_content(Some("Unable to start the browser workstation."));
                }
                if let Some(error_el) = document_clone.get_element_by_id("loading-error") {
                    let _ = error_el.set_attribute("style", "display: block;");
                    error_el.set_text_content(Some(&msg));
                }
            }
        }
    });

    Ok(())
}
