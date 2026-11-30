//! Native desktop entrypoint for the O&P CAD/CAM clinician workstation.

#[cfg(not(target_arch = "wasm32"))]
fn main() -> eframe::Result {
    let native_options = eframe::NativeOptions {
        depth_buffer: op_ui::viewport::VIEWPORT_DEPTH_BUFFER_BITS,
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1360.0, 860.0])
            .with_min_inner_size([960.0, 640.0])
            .with_title("O&P CAD/CAM Clinician Workstation"),
        ..Default::default()
    };

    eframe::run_native(
        "O&P CAD/CAM Clinician Workstation",
        native_options,
        Box::new(|cc| Ok(Box::new(op_ui::OpUiApp::new(cc)))),
    )
}

#[cfg(target_arch = "wasm32")]
fn main() {}
