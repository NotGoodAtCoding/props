//! Dual-target `eframe`/`egui` + `wgpu` clinician workstation crate.
//!
//! - Native desktop entrypoint: `src/main.rs` (`std::thread` background meshing, `std::fs` `.opproj`).
//! - Browser WASM entrypoint: `#[wasm_bindgen(start)]` below (`<= 8 ms/frame` time-sliced `fidget::vm`
//!   preview meshing, Blob/File upload & download).

pub mod app;
pub mod jobs;
pub mod project_io;
pub mod state;
pub mod viewport;

pub use app::OpUiApp;
pub use jobs::{JobPoll, JobProgress, JobRunner, LatticeJobOutput, TimeSlicedRunner};
pub use state::{
    AdvancedParams, ClinicalParams, ClinicianState, DeviceKind, LatticeJobInput, LinerSkinOption,
    WizardStep,
};
pub use viewport::{HeatmapMode, ViewportState};

#[cfg(target_arch = "wasm32")]
use wasm_bindgen::prelude::*;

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

    wasm_bindgen_futures::spawn_local(async move {
        let runner = eframe::WebRunner::new();
        if let Err(err) = runner
            .start(
                canvas,
                web_options,
                Box::new(|cc| Ok(Box::new(OpUiApp::new(cc)))),
            )
            .await
        {
            log::error!("Failed to start op-ui WebRunner: {err:?}");
        }
    });

    Ok(())
}
