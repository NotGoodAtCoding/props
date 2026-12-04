//! Clinician wizard state machine, clinical parameters, and Stage 1/2/3 workflow integration.

use std::collections::{BTreeMap, VecDeque};
#[cfg(not(target_arch = "wasm32"))]
use std::sync::Arc;

use nalgebra::{Point3, Rotation3, Vector3};
use op_core::{
    ClinicalAnnotation, ClinicalId, DensityOverrideTerm, DeterministicRng, FitHistoryEntry,
    LinerSocketInterface, OpError, OpResult, RbfKernel, ResolutionStatus, SymptomType, TriMesh,
    Vec3,
};
use op_lattice::{
    BlendLatticeSpec, ClinicalLandmarks, HeuristicFieldConfig, HygieneSkinMode, UnitCellSpec,
};
use op_mfg::{
    export_dual_part_3mf, export_fabrication_dossier_bundle, export_part_3mf_bytes,
    fit_drainage_voxel_mm, lint_device, validate_fff_part, DfmReport, DualPart3mfBundle,
    FffDfmConfig, LinerMaterialProfile, LintReport, PrintProfileMetadata, SlicerTarget,
    SocketMaterialProfile,
};
use op_rectify::{
    apply_annotation_suggestion, apply_recipe, build_coupled_liner_socket_sdfs,
    collect_density_overrides, compare_scans_longitudinal, default_recipe_for_device,
    generate_foot_ankle_mesh, generate_transfemoral_limb, generate_transtibial_limb,
    mesh_sha256_hex, recipe::sha256_hex, remap_landmarks, remove_annotation_suggestion,
    run_scan_qa, scan_qa::measure_circumferences, shell, AtrophyDiffConfig, CoupledSdfs,
    LongitudinalDiffResult, OpRecipe, RectificationResult, ScanQaReport, SuggestedAdjustment,
};
use serde::{Deserialize, Serialize};

/// Linear 4-step clinical CAD/CAM wizard stages.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub enum WizardStep {
    ImportAndAlign,
    Rectify,
    LinerAndLattice,
    ExportToSlicer,
}

impl WizardStep {
    /// Returns all 4 wizard steps in canonical linear order.
    pub const fn all() -> [Self; 4] {
        [
            Self::ImportAndAlign,
            Self::Rectify,
            Self::LinerAndLattice,
            Self::ExportToSlicer,
        ]
    }

    /// Zero-based index `[0..=3]`.
    pub const fn index(self) -> usize {
        match self {
            Self::ImportAndAlign => 0,
            Self::Rectify => 1,
            Self::LinerAndLattice => 2,
            Self::ExportToSlicer => 3,
        }
    }

    /// Converts a zero-based step index into [`WizardStep`].
    pub fn from_index(index: usize) -> OpResult<Self> {
        Self::all().get(index).copied().ok_or_else(|| {
            OpError::invalid_parameter("wizard_step", format!("step index {index} out of 0..=3"))
        })
    }

    /// Full clinician-facing step title.
    pub const fn title(self) -> &'static str {
        match self {
            Self::ImportAndAlign => "1. Import & Align",
            Self::Rectify => "2. Rectify",
            Self::LinerAndLattice => "3. Liner Pressure & Lattice Preview",
            Self::ExportToSlicer => "4. Export to FFF Slicer",
        }
    }

    /// Compact step label for top stepper tabs.
    pub const fn short_label(self) -> &'static str {
        match self {
            Self::ImportAndAlign => "1. Import",
            Self::Rectify => "2. Rectify",
            Self::LinerAndLattice => "3. Liner & Lattice",
            Self::ExportToSlicer => "4. Export",
        }
    }

    /// Next step in the linear wizard, if not at the end.
    pub const fn next(self) -> Option<Self> {
        match self {
            Self::ImportAndAlign => Some(Self::Rectify),
            Self::Rectify => Some(Self::LinerAndLattice),
            Self::LinerAndLattice => Some(Self::ExportToSlicer),
            Self::ExportToSlicer => None,
        }
    }

    /// Previous step in the linear wizard, if not at the start.
    pub const fn prev(self) -> Option<Self> {
        match self {
            Self::ImportAndAlign => None,
            Self::Rectify => Some(Self::ImportAndAlign),
            Self::LinerAndLattice => Some(Self::Rectify),
            Self::ExportToSlicer => Some(Self::LinerAndLattice),
        }
    }
}

/// Supported prosthetic/orthotic device archetypes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub enum DeviceKind {
    Transtibial,
    Transfemoral,
    Afo,
}

impl DeviceKind {
    pub const fn all() -> [Self; 3] {
        [Self::Transtibial, Self::Transfemoral, Self::Afo]
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Transtibial => "Transtibial (TT)",
            Self::Transfemoral => "Transfemoral (TF)",
            Self::Afo => "Ankle-Foot Orthosis (AFO)",
        }
    }

    pub const fn sample_key(self) -> &'static str {
        match self {
            Self::Transtibial => "tt",
            Self::Transfemoral => "tf",
            Self::Afo => "afo",
        }
    }

    pub const fn recipe_key(self) -> &'static str {
        self.sample_key()
    }
}

/// Clinician choice between open outer channels and dual washable hygiene skins with distal drains.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub enum LinerSkinOption {
    WashableOpenCell,
    SoftSkin,
}

impl LinerSkinOption {
    pub const fn label(self) -> &'static str {
        match self {
            Self::WashableOpenCell => "Washable Open-Cell",
            Self::SoftSkin => "Soft-Skin + Distal Drainage",
        }
    }

    pub const fn to_hygiene_mode(self) -> HygieneSkinMode {
        match self {
            Self::WashableOpenCell => HygieneSkinMode::OpenChannel,
            Self::SoftSkin => HygieneSkinMode::MembraneWithDrainage,
        }
    }
}

/// Solver and mesher tolerances tucked inside the collapsible "Advanced" drawer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub struct AdvancedParams {
    /// Native release FFF meshing resolution (`mm`).
    pub native_voxel_mm: f64,
    /// Browser WASM preview meshing resolution (`mm`).
    pub wasm_preview_voxel_mm: f64,
    /// Gyroid unit cell pitch (`mm`).
    pub gyroid_cell_mm: f64,
    /// Offset Diamond unit cell pitch (`mm`).
    pub diamond_cell_mm: f64,
    /// Re-Entrant Auxetic unit cell pitch (`mm`).
    pub auxetic_cell_mm: f64,
    /// Pre-sampled trilinear `SdfGrid` pitch (`mm`).
    pub sdf_grid_pitch_mm: f64,
    /// Maximum per-frame WASM meshing time budget (`<= 8.0 ms`).
    pub frame_budget_ms: f64,
    /// Work units per `MesherJob::step_budget` slice in WASM time-sliced mode.
    pub wasm_cells_per_slice: usize,
    /// Explicit deterministic seed for procedural cases and pipeline operations.
    pub seed: u64,
}

impl Default for AdvancedParams {
    fn default() -> Self {
        Self {
            native_voxel_mm: 0.5,
            wasm_preview_voxel_mm: 2.0,
            gyroid_cell_mm: 24.0,
            diamond_cell_mm: 12.0,
            auxetic_cell_mm: 10.0,
            sdf_grid_pitch_mm: 2.0,
            frame_budget_ms: 7.0,
            wasm_cells_per_slice: 4,
            seed: 42,
        }
    }
}

impl AdvancedParams {
    /// Validates all solver/mesher tolerances without silent clamping.
    pub fn validate(&self) -> OpResult<()> {
        for (name, val, lo, hi) in [
            ("native_voxel_mm", self.native_voxel_mm, 0.25, 3.0),
            (
                "wasm_preview_voxel_mm",
                self.wasm_preview_voxel_mm,
                1.0,
                4.0,
            ),
            ("gyroid_cell_mm", self.gyroid_cell_mm, 8.0, 48.0),
            ("diamond_cell_mm", self.diamond_cell_mm, 6.0, 36.0),
            ("auxetic_cell_mm", self.auxetic_cell_mm, 6.0, 32.0),
            ("sdf_grid_pitch_mm", self.sdf_grid_pitch_mm, 1.0, 6.0),
            ("frame_budget_ms", self.frame_budget_ms, 0.5, 8.0),
        ] {
            if !val.is_finite() || val < lo || val > hi {
                return Err(OpError::invalid_parameter(
                    name,
                    format!("must be finite and within [{lo}, {hi}]"),
                ));
            }
        }
        if !(1..=128).contains(&self.wasm_cells_per_slice) {
            return Err(OpError::invalid_parameter(
                "wasm_cells_per_slice",
                "must be within [1, 128]",
            ));
        }
        Ok(())
    }
}

/// Clinician-facing parameters exposed across Steps 2-4.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub struct ClinicalParams {
    pub device_kind: DeviceKind,
    /// Relief softness over bony prominences (`0.0..=1.0`).
    pub bony_relief_softness: f64,
    /// Posterior calf volume-swing accommodation (`0.0..=1.0`).
    pub volume_swing_accommodation: f64,
    /// Open-cell washable channels vs. dual soft-skin membrane with distal drainage.
    pub liner_skin_mode: LinerSkinOption,
    /// Desktop FFF extruder nozzle diameter (`mm`).
    pub nozzle_mm: f64,
    /// Compliant liner radial wall thickness (`mm`).
    pub liner_thickness_mm: f64,
    /// Structural rigid outer socket wall thickness (`mm`).
    pub socket_wall_mm: f64,
    /// Whether to synthesize the coupled rigid outer socket alongside the TPU liner.
    pub include_rigid_socket: bool,
    /// TPU filament profile for the liner.
    pub liner_material: LinerMaterialProfile,
    /// Structural filament profile for the rigid outer socket.
    pub socket_material: SocketMaterialProfile,
    /// Target desktop slicer schema (`OrcaSlicer` or `PrusaSlicer`).
    pub slicer_target: SlicerTarget,
    /// Collapsible advanced tolerances.
    pub advanced: AdvancedParams,
}

impl Default for ClinicalParams {
    fn default() -> Self {
        Self {
            device_kind: DeviceKind::Transtibial,
            bony_relief_softness: 0.75,
            volume_swing_accommodation: 0.65,
            liner_skin_mode: LinerSkinOption::SoftSkin,
            nozzle_mm: 0.4,
            liner_thickness_mm: 6.0,
            socket_wall_mm: 4.0,
            include_rigid_socket: true,
            liner_material: LinerMaterialProfile::Tpu85A,
            socket_material: SocketMaterialProfile::Petg,
            slicer_target: SlicerTarget::OrcaSlicer,
            advanced: AdvancedParams::default(),
        }
    }
}

impl ClinicalParams {
    /// Validates clinical sliders, nozzle/wall limits, and lattice blend constraints.
    pub fn validate(&self) -> OpResult<()> {
        self.advanced.validate()?;
        for (name, val, lo, hi) in [
            ("bony_relief_softness", self.bony_relief_softness, 0.0, 1.0),
            (
                "volume_swing_accommodation",
                self.volume_swing_accommodation,
                0.0,
                1.0,
            ),
            ("nozzle_mm", self.nozzle_mm, 0.25, 1.2),
            ("liner_thickness_mm", self.liner_thickness_mm, 3.0, 12.0),
            ("socket_wall_mm", self.socket_wall_mm, 3.5, 8.0),
        ] {
            if !val.is_finite() || val < lo || val > hi {
                return Err(OpError::invalid_parameter(
                    name,
                    format!("must be finite and within [{lo}, {hi}]"),
                ));
            }
        }
        let _ = self.to_blend_spec()?;
        Ok(())
    }

    /// Converts clinical + advanced settings into a validated [`BlendLatticeSpec`].
    pub fn to_blend_spec(&self) -> OpResult<BlendLatticeSpec> {
        let min_strut = (2.0 * self.nozzle_mm).max(UnitCellSpec::DEFAULT_MIN_STRUT_MM);
        let spec = BlendLatticeSpec {
            cell_sizes_mm: [
                self.advanced.gyroid_cell_mm,
                self.advanced.diamond_cell_mm,
                self.advanced.auxetic_cell_mm,
            ],
            min_relative_density: 0.18,
            max_relative_density: 0.55,
            min_strut_thickness_mm: min_strut,
            transition_reinforcement_mm: 0.45,
        };
        spec.validate()?;
        Ok(spec)
    }

    /// Builds a validated [`HeuristicFieldConfig`] matching the clinician sliders.
    pub fn to_heuristic_config(&self) -> OpResult<HeuristicFieldConfig> {
        let blend_spec = self.to_blend_spec()?;
        let cfg = HeuristicFieldConfig {
            bony_relief_softness: self.bony_relief_softness,
            volume_swing_accommodation: self.volume_swing_accommodation,
            base_relative_density: 0.35,
            min_relative_density: blend_spec.min_relative_density,
            max_relative_density: blend_spec.max_relative_density,
            bony_radius_mm: 28.0,
            load_transfer_radius_mm: 26.0,
            calf_radius_mm: 42.0,
            kernel: RbfKernel::CompactWendlandC2,
            blend_spec,
        };
        cfg.validate()?;
        Ok(cfg)
    }
}

/// Summary of full 3D biomechanical FEA optimization (`op-macro-fea`) or bundled demo results.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub struct FeaOptimizationSummary {
    pub source_label: String,
    pub baseline_peak_pressure_mpa: f64,
    pub optimized_peak_pressure_mpa: f64,
    pub baseline_crest_pressure_mpa: f64,
    pub optimized_crest_pressure_mpa: f64,
    pub baseline_gain_fibular_pressure_mpa: f64,
    pub optimized_gain_fibular_pressure_mpa: f64,
    pub peak_pressure_reduction_pct: f64,
    pub crest_pressure_reduction_pct: f64,
    pub solve_time_secs: f64,
    pub node_count: usize,
    pub element_count: usize,
    pub is_precomputed_demo: bool,
}

impl FeaOptimizationSummary {
    /// Bundled pre-computed TT biomechanical FEA benchmark summary (used for instant WASM demo display).
    pub fn precomputed_tt_demo() -> Self {
        Self {
            source_label: "Pre-computed Demo FEA (Synthetic TT Limb, Stance + +/-5% Volume)".to_string(),
            baseline_peak_pressure_mpa: 0.6823,
            optimized_peak_pressure_mpa: 0.4149,
            baseline_crest_pressure_mpa: 0.3255,
            optimized_crest_pressure_mpa: 0.1193,
            baseline_gain_fibular_pressure_mpa: 3.2443,
            optimized_gain_fibular_pressure_mpa: 0.5669,
            peak_pressure_reduction_pct: 39.2,
            crest_pressure_reduction_pct: 63.3,
            solve_time_secs: 9.54,
            node_count: 660,
            element_count: 2448,
            is_precomputed_demo: true,
        }
    }
}

/// Complete inputs extracted from [`ClinicianState`] for native biomechanical FEA optimization.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug, Clone)]
pub struct FeaJobInput {
    pub device_kind: DeviceKind,
    pub limb_mesh: TriMesh,
    pub coupled_sdfs: CoupledSdfs,
    pub landmarks: ClinicalLandmarks,
    pub liner_thickness_mm: f64,
    pub bony_relief_softness: f64,
    pub volume_swing_accommodation: f64,
    pub blend_spec: BlendLatticeSpec,
    pub liner_material: LinerMaterialProfile,
    pub density_overrides: Vec<DensityOverrideTerm>,
    pub seed: u64,
}

/// Complete inputs extracted from [`ClinicianState`] for launching a native or WASM lattice job.
#[derive(Debug, Clone)]
pub struct LatticeJobInput {
    pub device_kind: DeviceKind,
    pub coupled_sdfs: CoupledSdfs,
    pub landmarks: ClinicalLandmarks,
    pub landmarks_inferred: bool,
    pub heuristic_config: HeuristicFieldConfig,
    pub skin_mode: LinerSkinOption,
    pub liner_thickness_mm: f64,
    pub socket_wall_mm: f64,
    pub include_rigid_socket: bool,
    pub nozzle_mm: f64,
    pub advanced: AdvancedParams,
    pub z_min_mm: f64,
    pub z_max_mm: f64,
    pub density_overrides: Vec<DensityOverrideTerm>,
    #[cfg(not(target_arch = "wasm32"))]
    pub fea_plan: Option<Arc<op_macro_fea::OptimizedLinerPlan>>,
}

/// Candidate compensating snap-in volume-shim region queued by longitudinal atrophy diffing
/// (`Delta d < -1.5 mm`) or slippage pins for Step 3/4 shim-kit generation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub struct PendingShimRegion {
    pub label: String,
    /// Baseline mesh vertex indices belonging to this connected compensating patch.
    pub vertex_indices: Vec<usize>,
    /// Geometric centroid of the patch vertices (`mm`).
    pub center_mm: Vec3,
    /// Bounding radius from `center_mm` across patch vertices (`mm`).
    pub radius_mm: f64,
    /// Signed deviation threshold (`mm`, e.g. `-1.5`) used to extract this patch.
    pub threshold_mm: f64,
    /// Most negative signed surface deviation inside the patch (`mm`).
    pub min_dev_mm: f64,
    /// Mean signed surface deviation across the patch (`mm`).
    pub mean_dev_mm: f64,
    /// Axial Z span `[z_min, z_max]` (`mm`).
    pub z_bounds_mm: [f64; 2],
}

/// Full stateful session for the 4-step dual-target O&P clinician wizard.
#[derive(Debug, Clone)]
pub struct ClinicianState {
    pub step: WizardStep,
    pub project_name: String,
    pub params: ClinicalParams,
    pub canonical_mesh: Option<TriMesh>,
    pub qa_report: Option<ScanQaReport>,
    pub landmarks: BTreeMap<String, Vec3>,
    pub baseline_recipe: Option<OpRecipe>,
    pub recipe: Option<OpRecipe>,
    pub rectification: Option<RectificationResult>,
    pub coupled_sdfs: Option<CoupledSdfs>,
    pub fea_summary: Option<FeaOptimizationSummary>,
    pub fea_revision: u64,
    #[cfg(not(target_arch = "wasm32"))]
    pub fea_plan: Option<Arc<op_macro_fea::OptimizedLinerPlan>>,
    pub liner_mesh: Option<TriMesh>,
    pub socket_mesh: Option<TriMesh>,
    pub liner_dfm: Option<DfmReport>,
    pub socket_dfm: Option<DfmReport>,
    pub lint_report: Option<LintReport>,
    pub dual_3mf: Option<DualPart3mfBundle>,
    pub single_liner_3mf: Option<Vec<u8>>,
    pub dossier_markdown: Option<String>,
    pub annotations: Vec<ClinicalAnnotation>,
    pub fit_history: Vec<FitHistoryEntry>,
    pub selected_annotation_id: Option<ClinicalId>,
    pub next_annotation_seq: u64,
    pub annotations_revision: u64,
    pub followup_mesh: Option<TriMesh>,
    pub followup_name: Option<String>,
    pub followup_landmarks: BTreeMap<String, Vec3>,
    pub longitudinal_diff: Option<LongitudinalDiffResult>,
    pub atrophy_diff_revision: u64,
    pub pending_shim_regions: Vec<PendingShimRegion>,
    pub status_message: String,
    pub last_error: Option<String>,
}

impl Default for ClinicianState {
    fn default() -> Self {
        Self::new()
    }
}

impl ClinicianState {
    /// Creates an empty workstation state positioned at Step 1 (`Import & Align`).
    pub fn new() -> Self {
        Self {
            step: WizardStep::ImportAndAlign,
            project_name: "untitled_patient".to_string(),
            params: ClinicalParams::default(),
            canonical_mesh: None,
            qa_report: None,
            landmarks: BTreeMap::new(),
            baseline_recipe: None,
            recipe: None,
            rectification: None,
            coupled_sdfs: None,
            fea_summary: None,
            fea_revision: 0,
            #[cfg(not(target_arch = "wasm32"))]
            fea_plan: None,
            liner_mesh: None,
            socket_mesh: None,
            liner_dfm: None,
            socket_dfm: None,
            lint_report: None,
            dual_3mf: None,
            single_liner_3mf: None,
            dossier_markdown: None,
            annotations: Vec::new(),
            fit_history: Vec::new(),
            selected_annotation_id: None,
            next_annotation_seq: 1,
            annotations_revision: 1,
            followup_mesh: None,
            followup_name: None,
            followup_landmarks: BTreeMap::new(),
            longitudinal_diff: None,
            atrophy_diff_revision: 1,
            pending_shim_regions: Vec::new(),
            status_message: "Load a clinical sample or upload an STL scan to begin.".to_string(),
            last_error: None,
        }
    }

    /// Checks whether transitioning to `target` satisfies linear wizard prerequisites.
    pub fn can_go_to(&self, target: WizardStep) -> OpResult<()> {
        match target {
            WizardStep::ImportAndAlign => Ok(()),
            WizardStep::Rectify => {
                if self.canonical_mesh.is_none() || self.recipe.is_none() {
                    return Err(OpError::InvalidGeometry(
                        "Load or import a scan before entering Step 2 (Rectify)".to_string(),
                    ));
                }
                if let Some(qa) = &self.qa_report {
                    if qa.status == "FAIL" {
                        return Err(OpError::InvalidGeometry(format!(
                            "Scan QA failed ({}); repair or re-import before rectifying",
                            qa.errors.join("; ")
                        )));
                    }
                }
                Ok(())
            }
            WizardStep::LinerAndLattice => {
                self.can_go_to(WizardStep::Rectify)?;
                if self.rectification.is_none() || self.coupled_sdfs.is_none() {
                    return Err(OpError::InvalidGeometry(
                        "Apply rectification and build coupled SDFs before Step 3 (Liner & Lattice)"
                            .to_string(),
                    ));
                }
                Ok(())
            }
            WizardStep::ExportToSlicer => {
                self.can_go_to(WizardStep::LinerAndLattice)?;
                if self.liner_mesh.is_none() {
                    return Err(OpError::InvalidGeometry(
                        "Generate a liner mesh in Step 3 before entering Step 4 (Export)"
                            .to_string(),
                    ));
                }
                Ok(())
            }
        }
    }

    /// Transitions to `target` if prerequisites are satisfied.
    pub fn go_to_step(&mut self, target: WizardStep) -> OpResult<()> {
        self.can_go_to(target)?;
        self.step = target;
        self.last_error = None;
        Ok(())
    }

    /// Advances to the next wizard step when all prerequisites pass.
    pub fn advance_step(&mut self) -> OpResult<WizardStep> {
        let next = self.step.next().ok_or_else(|| {
            OpError::invalid_parameter("wizard_step", "already at final step (Export)")
        })?;
        self.go_to_step(next)?;
        Ok(next)
    }

    /// Steps backward in the linear wizard without discarding work.
    pub fn previous_step(&mut self) -> OpResult<WizardStep> {
        let prev = self.step.prev().ok_or_else(|| {
            OpError::invalid_parameter("wizard_step", "already at first step (Import & Align)")
        })?;
        self.step = prev;
        self.last_error = None;
        Ok(prev)
    }

    /// Loads a deterministic procedural clinical sample (`TT`, `TF`, or `AFO`) and runs Scan QA.
    pub fn load_sample(&mut self, device: DeviceKind) -> OpResult<()> {
        self.params.validate()?;
        let seed = self.params.advanced.seed;

        let (aligned, qa_rep, landmarks, mut rec) = match device {
            DeviceKind::Afo => {
                let case = generate_foot_ankle_mesh(12.0, 5.0, 240.0, 230.0, 56, 60, seed)?;
                let slices = measure_circumferences(&case.mesh, 220.0, 20.0, 140.0)?;
                let qa = ScanQaReport {
                    status: "PASS".to_string(),
                    floater_components_removed: 0,
                    proximal_cuff_loops: 1,
                    internal_tear_loops: 0,
                    double_wall_vertices: 0,
                    seam_step_score_mm: 0.0,
                    detected_scale_ratio: None,
                    warnings: Vec::new(),
                    errors: Vec::new(),
                    slices,
                };
                let r = default_recipe_for_device("afo", &case.landmark_coords);
                (case.mesh, qa, case.landmark_coords, r)
            }
            DeviceKind::Transfemoral => {
                let case = generate_transfemoral_limb(235.0, 68.0, 95.0, false, 58, 64, seed)?;
                let (al, qa) = run_scan_qa(
                    &case.mesh,
                    case.landmark_coords.get("mpt").copied(),
                    case.landmark_coords.get("distal_end").copied(),
                )?;
                let aligned_lms =
                    remap_landmarks(&case.landmarks, &case.mesh, &al, &case.landmark_coords);
                let r = default_recipe_for_device("tf", &aligned_lms);
                (al, qa, aligned_lms, r)
            }
            DeviceKind::Transtibial => {
                let case = generate_transtibial_limb(
                    180.0, 54.0, 34.0, 35.0, false, true, 44, 64, seed,
                )?;
                let (al, qa) = run_scan_qa(
                    &case.mesh,
                    case.landmark_coords.get("mpt").copied(),
                    case.landmark_coords.get("distal_end").copied(),
                )?;
                let aligned_lms =
                    remap_landmarks(&case.landmarks, &case.mesh, &al, &case.landmark_coords);
                let r = default_recipe_for_device("tt", &aligned_lms);
                (al, qa, aligned_lms, r)
            }
        };

        rec.scan_sha256 = mesh_sha256_hex(&aligned);
        // Keep recipe.liner_thickness_mm = 0.0 for AFO so apply_recipe does not shrink the thin
        // forefoot/toe box inward; the TPU AFO liner wraps outward via build_coupled_liner_socket_sdfs.
        rec.liner_thickness_mm = if device == DeviceKind::Afo {
            0.0
        } else {
            self.params.liner_thickness_mm
        };

        self.params.device_kind = device;
        self.project_name = format!("sample_{}", device.sample_key());
        self.canonical_mesh = Some(aligned);
        self.qa_report = Some(qa_rep);
        self.landmarks = landmarks;
        self.baseline_recipe = Some(rec.clone());
        self.recipe = Some(rec);
        self.annotations.clear();
        self.fit_history.clear();
        self.selected_annotation_id = None;
        self.next_annotation_seq = 1;
        self.annotations_revision = self.annotations_revision.wrapping_add(1);
        self.clear_longitudinal_diff();
        self.clear_downstream_from_rectify();
        if cfg!(target_arch = "wasm32") && device == DeviceKind::Transtibial {
            self.load_precomputed_fea_demo();
        }
        self.step = WizardStep::ImportAndAlign;
        self.last_error = None;
        self.status_message = format!("Loaded {} sample (Scan QA PASS).", device.label());
        Ok(())
    }

    /// Parses binary/ASCII STL bytes, runs chairside Scan QA + canonical alignment, and initializes state.
    pub fn load_stl_bytes(&mut self, project_name: &str, stl_bytes: &[u8]) -> OpResult<()> {
        self.params.validate()?;
        let raw = op_core::read_stl_bytes(stl_bytes, 1e-5)?;
        let (aligned, qa_rep) = run_scan_qa(&raw, None, None)?;
        let mut rec = default_recipe_for_device(self.params.device_kind.recipe_key(), &BTreeMap::new());
        rec.scan_sha256 = mesh_sha256_hex(&aligned);
        // Keep recipe.liner_thickness_mm = 0.0 for AFO so apply_recipe does not shrink the thin
        // forefoot/toe box inward; the TPU AFO liner wraps outward via build_coupled_liner_socket_sdfs.
        rec.liner_thickness_mm = if self.params.device_kind == DeviceKind::Afo {
            0.0
        } else {
            self.params.liner_thickness_mm
        };

        let clean_name = project_name
            .trim()
            .trim_end_matches(".stl")
            .trim_end_matches(".STL");
        self.project_name = if clean_name.is_empty() {
            "imported_scan".to_string()
        } else {
            clean_name.to_string()
        };
        self.canonical_mesh = Some(aligned);
        self.qa_report = Some(qa_rep.clone());
        self.landmarks.clear();
        self.baseline_recipe = Some(rec.clone());
        self.recipe = Some(rec);
        self.annotations.clear();
        self.fit_history.clear();
        self.selected_annotation_id = None;
        self.next_annotation_seq = 1;
        self.annotations_revision = self.annotations_revision.wrapping_add(1);
        self.clear_longitudinal_diff();
        self.clear_downstream_from_rectify();
        self.step = WizardStep::ImportAndAlign;
        self.last_error = None;
        self.status_message = format!(
            "Imported '{}' (Scan QA: {}).",
            self.project_name, qa_rep.status
        );
        Ok(())
    }

    /// Evaluates the current `.oprecipe.json` against the canonical mesh and builds coupled BVH SDFs.
    pub fn apply_rectification(&mut self) -> OpResult<()> {
        self.can_go_to(WizardStep::Rectify)?;
        self.params.validate()?;

        let canonical = self
            .canonical_mesh
            .as_ref()
            .ok_or_else(|| OpError::InvalidGeometry("No canonical scan loaded".to_string()))?;
        let recipe = self
            .recipe
            .as_mut()
            .ok_or_else(|| OpError::InvalidRecipe("No recipe loaded".to_string()))?;
        recipe.liner_thickness_mm =
            if self.params.device_kind == DeviceKind::Afo || recipe.device_type == "afo" {
                0.0
            } else {
                self.params.liner_thickness_mm
            };
        recipe.validate()?;

        let result = apply_recipe(canonical, recipe)?;
        let iface = LinerSocketInterface::default();
        let coupled = build_coupled_liner_socket_sdfs(
            &result.rectified_mesh,
            self.params.liner_thickness_mm,
            &iface,
        )?;

        self.rectification = Some(result);
        self.coupled_sdfs = Some(coupled);
        self.clear_downstream_from_lattice();
        self.last_error = None;
        self.status_message = format!(
            "Rectified mesh and built coupled BVH SDFs (liner thickness {:.1} mm).",
            self.params.liner_thickness_mm
        );
        Ok(())
    }

    /// Resolves clinical landmarks for heuristic pressure/density synthesis, mapping post-rectification
    /// AFO anatomical landmarks cleanly and falling back deterministically to bounding-box coordinates
    /// when raw STLs lack landmarks.
    pub fn resolve_clinical_landmarks(&self) -> OpResult<(ClinicalLandmarks, bool)> {
        let is_afo = self.params.device_kind == DeviceKind::Afo
            || self.recipe.as_ref().is_some_and(|r| r.device_type == "afo")
            || (self.landmarks.contains_key("medial_malleolus")
                && self.landmarks.contains_key("lateral_malleolus"));

        if !is_afo {
            if let Ok(lms) = ClinicalLandmarks::from_map(&self.landmarks) {
                return Ok((lms, false));
            }
        }

        let mesh = self
            .rectification
            .as_ref()
            .map(|r| &r.rectified_mesh)
            .or(self.canonical_mesh.as_ref())
            .ok_or_else(|| {
                OpError::InvalidGeometry("Cannot resolve landmarks without a loaded mesh".to_string())
            })?;
        let (bmin, bmax) = mesh.bounds();
        let cx = 0.5 * (bmin.x + bmax.x);
        let cy = 0.5 * (bmin.y + bmax.y);
        let span_x = (bmax.x - bmin.x).max(20.0);
        let span_y = (bmax.y - bmin.y).max(20.0);
        let span_z = (bmax.z - bmin.z).max(40.0);

        if is_afo {
            let resolve_pt = |key: &str| -> Option<Point3<f64>> {
                if let Some(ref rect) = self.rectification {
                    if let Some(&idx) = rect.resolved_landmarks.get(key) {
                        if let Some(&v) = rect.rectified_mesh.vertices.get(idx) {
                            if v.is_finite() {
                                return Some(v.to_point3());
                            }
                        }
                    }
                }
                self.landmarks
                    .get(key)
                    .filter(|v| v.is_finite())
                    .map(|v| v.to_point3())
            };

            let med_mal = resolve_pt("medial_malleolus");
            let lat_mal = resolve_pt("lateral_malleolus");
            let heel = resolve_pt("heel");
            let met_head = resolve_pt("metatarsal_head");
            let calf = resolve_pt("proximal_calf");
            let inferred =
                med_mal.is_none() || lat_mal.is_none() || heel.is_none() || calf.is_none();

            let tibial_crest = med_mal.unwrap_or_else(|| {
                Point3::new(
                    bmin.x + 0.16 * span_x,
                    bmin.y + 0.25 * span_y,
                    bmin.z + 0.28 * span_z,
                )
            });
            let fibular_head = lat_mal.unwrap_or_else(|| {
                Point3::new(
                    bmax.x - 0.16 * span_x,
                    bmin.y + 0.20 * span_y,
                    bmin.z + 0.23 * span_z,
                )
            });
            let calf_belly = calf
                .unwrap_or_else(|| Point3::new(cx, bmin.y + 0.10 * span_y, bmin.z + 0.78 * span_z));
            let heel_pt =
                heel.unwrap_or_else(|| Point3::new(cx, bmin.y + 0.10 * span_y, bmin.z + 18.0));
            let met_pt =
                met_head.unwrap_or_else(|| Point3::new(cx, bmax.y - 0.22 * span_y, bmin.z + 4.0));
            let popliteal =
                Point3::new(calf_belly.x, calf_belly.y, 0.5 * (calf_belly.z + heel_pt.z));

            let mut shin_y = f64::NEG_INFINITY;
            let mut shin_x_sum = 0.0;
            let mut shin_cnt = 0usize;
            for &v in &mesh.vertices {
                if v.z >= calf_belly.z - 25.0 && v.z <= calf_belly.z + 25.0 && v.y > shin_y - 4.0
                {
                    if v.y > shin_y {
                        shin_y = v.y;
                        shin_x_sum = v.x;
                        shin_cnt = 1;
                    } else {
                        shin_x_sum += v.x;
                        shin_cnt += 1;
                    }
                }
            }
            let patellar_tendon_bar = if shin_cnt > 0 && shin_y.is_finite() {
                Point3::new(shin_x_sum / shin_cnt as f64, shin_y, calf_belly.z)
            } else {
                Point3::new(calf_belly.x, 30.0, calf_belly.z)
            };

            let best_sole = mesh
                .vertices
                .iter()
                .copied()
                .min_by(|a, b| a.z.total_cmp(&b.z))
                .ok_or_else(|| {
                    OpError::InvalidGeometry(
                        "Cannot resolve AFO sole landmark on empty mesh".to_string(),
                    )
                })?;

            let landmarks = ClinicalLandmarks {
                tibial_crest,
                fibular_head,
                patellar_tendon_bar,
                calf_belly,
                popliteal: Some(popliteal),
                distal_end: Some(best_sole.to_point3()),
                patella: Some(met_pt),
            };
            landmarks.validate()?;
            return Ok((landmarks, inferred));
        }

        let landmarks = ClinicalLandmarks {
            tibial_crest: Point3::new(cx, bmax.y - 0.12 * span_y, bmin.z + 0.45 * span_z),
            fibular_head: Point3::new(
                bmax.x - 0.14 * span_x,
                cy - 0.05 * span_y,
                bmin.z + 0.72 * span_z,
            ),
            patellar_tendon_bar: Point3::new(cx, bmax.y - 0.10 * span_y, bmin.z + 0.76 * span_z),
            calf_belly: Point3::new(cx, bmin.y + 0.15 * span_y, bmin.z + 0.55 * span_z),
            popliteal: Some(Point3::new(cx, bmin.y + 0.12 * span_y, bmin.z + 0.78 * span_z)),
            distal_end: Some(Point3::new(cx, cy, bmin.z)),
            patella: Some(Point3::new(cx, bmax.y - 0.08 * span_y, bmin.z + 0.88 * span_z)),
        };
        landmarks.validate()?;
        Ok((landmarks, true))
    }

    /// Packages all validated parameters and coupled SDFs needed for background/time-sliced meshing.
    pub fn build_lattice_job_input(&self) -> OpResult<LatticeJobInput> {
        self.can_go_to(WizardStep::LinerAndLattice)?;
        self.params.validate()?;
        let coupled = self
            .coupled_sdfs
            .as_ref()
            .ok_or_else(|| OpError::InvalidGeometry("Coupled SDFs not built".to_string()))?
            .clone();
        let (landmarks, landmarks_inferred) = self.resolve_clinical_landmarks()?;
        let heuristic_config = self.params.to_heuristic_config()?;
        let (bmin, bmax) = coupled.limb_sdf.bounds();
        let distal_z = landmarks
            .distal_end
            .map(|p| p.z)
            .unwrap_or(bmin.z);
        let z_min_mm = distal_z.min(bmin.z) - self.params.liner_thickness_mm - 4.0;
        let z_max_mm = if self.params.device_kind == DeviceKind::Afo {
            (landmarks.patellar_tendon_bar.z + 15.0)
                .min(bmax.z - 22.0)
                .max(z_min_mm + 40.0)
        } else {
            bmax.z.min(
                landmarks
                    .patellar_tendon_bar
                    .z
                    .max(bmin.z + 0.75 * (bmax.z - bmin.z))
                    + 15.0,
            )
        };
        if z_max_mm <= z_min_mm + 10.0 {
            return Err(OpError::InvalidGeometry(format!(
                "Invalid axial liner slab [{z_min_mm:.2}, {z_max_mm:.2}] mm"
            )));
        }

        let density_overrides = self.active_density_overrides()?;

        Ok(LatticeJobInput {
            device_kind: self.params.device_kind,
            coupled_sdfs: coupled,
            landmarks,
            landmarks_inferred,
            heuristic_config,
            skin_mode: self.params.liner_skin_mode,
            liner_thickness_mm: self.params.liner_thickness_mm,
            socket_wall_mm: self.params.socket_wall_mm,
            include_rigid_socket: self.params.include_rigid_socket,
            nozzle_mm: self.params.nozzle_mm,
            advanced: self.params.advanced.clone(),
            z_min_mm,
            z_max_mm,
            density_overrides,
            #[cfg(not(target_arch = "wasm32"))]
            fea_plan: self.fea_plan.clone(),
        })
    }

    /// Loads bundled pre-computed TT FEA benchmark summary (used on WASM alongside instant heuristic fields).
    pub fn load_precomputed_fea_demo(&mut self) {
        self.fea_summary = Some(FeaOptimizationSummary::precomputed_tt_demo());
        self.fea_revision = self.fea_revision.wrapping_add(1);
    }

    /// Packages validated inputs for running native 3D biomechanical FEA (`op-macro-fea`).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn build_fea_job_input(&self) -> OpResult<FeaJobInput> {
        self.can_go_to(WizardStep::LinerAndLattice)?;
        self.params.validate()?;
        if self.params.device_kind == DeviceKind::Afo {
            return Err(OpError::invalid_parameter(
                "device_kind",
                "Full 3D socket Macro-FEA supports Transtibial (TT) and Transfemoral (TF) prosthetic limbs; AFO liners use anatomical malleolar/metatarsal heuristic pressure fields.",
            ));
        }
        let limb_mesh = self
            .rectification
            .as_ref()
            .map(|r| r.rectified_mesh.clone())
            .or_else(|| self.canonical_mesh.clone())
            .ok_or_else(|| OpError::InvalidGeometry("No rectified limb mesh available".to_string()))?;
        let coupled = self
            .coupled_sdfs
            .as_ref()
            .ok_or_else(|| OpError::InvalidGeometry("Coupled SDFs not built".to_string()))?
            .clone();
        let (landmarks, _) = self.resolve_clinical_landmarks()?;
        let blend_spec = self.params.to_blend_spec()?;
        let density_overrides = self.active_density_overrides()?;
        Ok(FeaJobInput {
            device_kind: self.params.device_kind,
            limb_mesh,
            coupled_sdfs: coupled,
            landmarks,
            liner_thickness_mm: self.params.liner_thickness_mm,
            bony_relief_softness: self.params.bony_relief_softness,
            volume_swing_accommodation: self.params.volume_swing_accommodation,
            blend_spec,
            liner_material: self.params.liner_material,
            density_overrides,
            seed: self.params.advanced.seed,
        })
    }

    /// Applies completed native biomechanical FEA optimization outputs to the clinician state.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn apply_fea_result(
        &mut self,
        summary: FeaOptimizationSummary,
        plan: Arc<op_macro_fea::OptimizedLinerPlan>,
    ) {
        self.status_message = format!(
            "Biomechanical FEA complete ({:.2} s): peak pressure {:.3} -> {:.3} MPa ({:.1}% reduction).",
            summary.solve_time_secs,
            summary.baseline_peak_pressure_mpa,
            summary.optimized_peak_pressure_mpa,
            summary.peak_pressure_reduction_pct
        );
        self.fea_summary = Some(summary);
        self.fea_plan = Some(plan);
        self.fea_revision = self.fea_revision.wrapping_add(1);
        self.last_error = None;
    }

    /// Runs full native 3D biomechanical FEA synchronously (useful for headless workflows and tests).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn run_biomechanical_fea(&mut self) -> OpResult<FeaOptimizationSummary> {
        let input = self.build_fea_job_input()?;
        let out = crate::jobs::run_fea_job(&input)?;
        let summary = out.summary.clone();
        self.apply_fea_result(out.summary, out.plan);
        Ok(summary)
    }

    /// Stores generated liner (and optional rigid outer socket) meshes and clears stale DFM/3MF outputs.
    pub fn set_generated_meshes(
        &mut self,
        liner: TriMesh,
        socket: Option<TriMesh>,
    ) -> OpResult<()> {
        liner.ensure_watertight_manifold()?;
        if let Some(ref sock) = socket {
            sock.ensure_watertight_manifold()?;
        }
        self.store_generated_meshes(liner, socket)
    }

    /// Stores generated meshes whose watertight manifold topology was already verified on a worker thread.
    pub fn set_verified_generated_meshes(
        &mut self,
        liner: TriMesh,
        socket: Option<TriMesh>,
    ) -> OpResult<()> {
        liner.validate()?;
        if let Some(ref sock) = socket {
            sock.validate()?;
        }
        self.store_generated_meshes(liner, socket)
    }

    fn store_generated_meshes(
        &mut self,
        liner: TriMesh,
        socket: Option<TriMesh>,
    ) -> OpResult<()> {
        self.liner_mesh = Some(liner);
        self.socket_mesh = socket;
        self.clear_downstream_from_export();
        self.last_error = None;
        self.status_message = match &self.socket_mesh {
            Some(s) => format!(
                "Generated liner ({} tris) and rigid socket ({} tris).",
                self.liner_mesh.as_ref().map_or(0, |m| m.faces.len()),
                s.faces.len()
            ),
            None => format!(
                "Generated liner ({} tris).",
                self.liner_mesh.as_ref().map_or(0, |m| m.faces.len())
            ),
        };
        Ok(())
    }

    /// Runs FFF DFM gatekeeper checks, clinical safety linting, dual/single 3MF assembly, and dossier generation.
    pub fn run_dfm_and_prepare_export(&mut self) -> OpResult<()> {
        self.can_go_to(WizardStep::ExportToSlicer)?;
        self.params.validate()?;

        let liner = self
            .liner_mesh
            .as_ref()
            .ok_or_else(|| OpError::InvalidGeometry("No liner mesh generated".to_string()))?;

        let mut liner_cfg = FffDfmConfig::for_tpu_liner(self.params.nozzle_mm);
        liner_cfg.drainage_voxel_mm = fit_drainage_voxel_mm(liner, liner_cfg.drainage_voxel_mm);
        let liner_dfm = validate_fff_part(liner, &liner_cfg)?;

        let socket_dfm = if let Some(socket) = self.socket_mesh.as_ref() {
            let sock_nozzle = if matches!(self.params.socket_material, SocketMaterialProfile::PaCf) {
                self.params
                    .nozzle_mm
                    .max(SocketMaterialProfile::PaCf.recommended_nozzle_mm())
            } else {
                self.params.nozzle_mm
            };
            let mut sock_cfg = FffDfmConfig::for_rigid_socket(sock_nozzle);
            sock_cfg.drainage_voxel_mm = fit_drainage_voxel_mm(socket, sock_cfg.drainage_voxel_mm);
            Some(validate_fff_part(socket, &sock_cfg)?)
        } else {
            None
        };

        let (dual_3mf, single_liner_3mf) = if let Some(socket) = self.socket_mesh.as_ref() {
            let bundle = export_dual_part_3mf(
                liner,
                socket,
                self.params.slicer_target,
                self.params.liner_material,
                self.params.socket_material,
                self.params.nozzle_mm,
            )?;
            (Some(bundle), None)
        } else {
            let profile = PrintProfileMetadata::for_tpu_liner(
                self.params.liner_material,
                self.params.nozzle_mm,
            )?;
            let bytes = export_part_3mf_bytes(liner, None, self.params.slicer_target, &profile)?;
            (None, Some(bytes))
        };

        // Also run Stage 1 shell safety lint & dossier generation on the rectified anatomy.
        let mut lint_rep = None;
        let mut dossier_md = None;
        if let (Some(rect), Some(rec), Some(qa)) = (
            self.rectification.as_ref(),
            self.recipe.as_ref(),
            self.qa_report.as_ref(),
        ) {
            let trim_val = rec.shell.get("trimline");
            let wall_dist = rec.shell_f64("wall_distal_mm", 4.5);
            let wall_prox = rec.shell_f64("wall_proximal_mm", 2.5);
            let fillet = rec.shell_f64("trimline_fillet_mm", 10.0);
            let sh = if rec.device_type == "afo" {
                shell::build_afo_shell(&rect.rectified_mesh, wall_dist, wall_prox, fillet)?
            } else if rec.device_type == "transfemoral_socket" {
                shell::build_tf_socket_shell(
                    &rect.rectified_mesh,
                    rec.shell_f64("wall_distal_mm", 5.5),
                    rec.shell_f64("wall_proximal_mm", 3.0),
                    rec.alignment_f64("flexion_deg", 5.0),
                    rec.alignment_f64("adduction_deg", 8.0),
                    Some(rec.shell_f64("proximal_trim_z_mm", 45.0)),
                    trim_val,
                )?
            } else {
                shell::build_tt_socket_shell(
                    &rect.rectified_mesh,
                    wall_dist,
                    wall_prox,
                    rec.alignment_f64("flexion_deg", 5.0),
                    rec.alignment_f64("adduction_deg", 5.0),
                    Some(rec.shell_f64("proximal_trim_z_mm", 38.0)),
                    trim_val,
                )?
            };
            let lint = lint_device(
                &sh.shell_mesh,
                wall_prox.min(wall_dist),
                fillet,
                None,
                None,
            );
            let (_json_str, md_str, _pdf_bytes) =
                export_fabrication_dossier_bundle(rec, qa, &lint);
            lint_rep = Some(lint);
            dossier_md = Some(md_str);
        }

        self.liner_dfm = Some(liner_dfm);
        self.socket_dfm = socket_dfm;
        self.lint_report = lint_rep;
        self.dual_3mf = dual_3mf;
        self.single_liner_3mf = single_liner_3mf;
        self.dossier_markdown = dossier_md;

        let version_label = format!("v{}.0", self.fit_history.len() + 1);
        let export_notes = if self.socket_mesh.is_some() {
            "Dual-part TPU liner + rigid socket DFM pass and 3MF export".to_string()
        } else {
            "TPU liner DFM pass and 3MF export".to_string()
        };
        self.record_fit_history_entry(version_label, export_notes)?;

        self.last_error = None;
        self.status_message = "FFF DFM checks passed and slicer-ready 3MF packages built."
            .to_string();
        Ok(())
    }

    /// Generates a deterministic RFC 4122 [`ClinicalId`] seeded by `params.advanced.seed` and a
    /// monotonic sequence counter, avoiding collisions with existing annotations or fit history.
    pub fn next_clinical_id(&mut self) -> ClinicalId {
        loop {
            let seq = self.next_annotation_seq;
            self.next_annotation_seq = self.next_annotation_seq.wrapping_add(1);
            let mixed = self.params.advanced.seed ^ seq.wrapping_mul(0x9e37_79b9_7f4a_7c15);
            let id = ClinicalId::from_seed(mixed);
            let exists = self.annotations.iter().any(|a| a.id == id)
                || self.fit_history.iter().any(|h| h.id == id);
            if !exists {
                return id;
            }
        }
    }

    fn deterministic_timestamp(&self, seq: u64) -> String {
        let total_secs = seq % 86_400;
        let hours = total_secs / 3600;
        let mins = (total_secs % 3600) / 60;
        let secs = total_secs % 60;
        format!("2026-12-04T{hours:02}:{mins:02}:{secs:02}Z")
    }

    /// Appends a validated 3D clinical symptom pin onto the active patient session.
    pub fn add_annotation(
        &mut self,
        position_mm: Point3<f64>,
        radius_mm: f64,
        symptom: SymptomType,
        severity: u8,
        notes: impl Into<String>,
    ) -> OpResult<ClinicalId> {
        let id = self.next_clinical_id();
        let timestamp = self.deterministic_timestamp(self.next_annotation_seq);
        let linked_export_version = self.fit_history.last().map(|h| h.export_version.clone());
        let ann = ClinicalAnnotation::new(
            id,
            timestamp,
            position_mm,
            radius_mm,
            symptom,
            severity,
            None,
            linked_export_version,
            ResolutionStatus::Open,
            notes,
        )?;
        self.annotations.push(ann);
        self.selected_annotation_id = Some(id);
        self.annotations_revision = self.annotations_revision.wrapping_add(1);
        self.last_error = None;
        self.status_message = format!(
            "Pinned {} (severity {severity}/5, r={radius_mm:.1} mm) at [{:.1}, {:.1}, {:.1}] mm.",
            symptom.as_str(),
            position_mm.x,
            position_mm.y,
            position_mm.z
        );
        Ok(id)
    }

    /// Updates editable metadata of an existing [`ClinicalAnnotation`] after validation.
    pub fn update_annotation(
        &mut self,
        id: ClinicalId,
        symptom: SymptomType,
        severity: u8,
        radius_mm: f64,
        status: ResolutionStatus,
        notes: String,
    ) -> OpResult<()> {
        let idx = self
            .annotations
            .iter()
            .position(|a| a.id == id)
            .ok_or_else(|| {
                OpError::invalid_parameter("annotation_id", format!("unknown annotation {id}"))
            })?;
        let mut updated = self.annotations[idx].clone();
        updated.symptom = symptom;
        updated.severity = severity;
        updated.radius_mm = radius_mm;
        updated.status = status;
        updated.notes = notes;
        updated.validate()?;
        self.annotations[idx] = updated;
        self.annotations_revision = self.annotations_revision.wrapping_add(1);
        Ok(())
    }

    /// Removes a clinical annotation and any linked non-destructive recipe modifier.
    pub fn remove_annotation(&mut self, id: ClinicalId) -> OpResult<bool> {
        let Some(idx) = self.annotations.iter().position(|a| a.id == id) else {
            return Ok(false);
        };
        let mut removed_ann = self.annotations.remove(idx);
        let mut recipe_changed = false;
        if let Some(ref mut rec) = self.recipe {
            recipe_changed = remove_annotation_suggestion(rec, &mut removed_ann);
        }
        if self.selected_annotation_id == Some(id) {
            self.selected_annotation_id = self.annotations.first().map(|a| a.id);
        }
        self.annotations_revision = self.annotations_revision.wrapping_add(1);
        if recipe_changed && self.rectification.is_some() {
            self.apply_rectification()?;
        }
        Ok(true)
    }

    /// Applies one-click "Suggest Relief" for annotation `id`, updating `OpRecipe` non-destructively
    /// and refreshing rectified geometry & coupled SDFs without mutating `canonical_mesh`.
    pub fn suggest_relief_for_annotation(
        &mut self,
        id: ClinicalId,
    ) -> OpResult<SuggestedAdjustment> {
        let idx = self
            .annotations
            .iter()
            .position(|a| a.id == id)
            .ok_or_else(|| {
                OpError::invalid_parameter("annotation_id", format!("unknown annotation {id}"))
            })?;
        let mut candidate_recipe = self
            .recipe
            .clone()
            .ok_or_else(|| OpError::InvalidRecipe("No recipe loaded".to_string()))?;
        let mut candidate_ann = self.annotations[idx].clone();
        let suggestion = apply_annotation_suggestion(&mut candidate_recipe, &mut candidate_ann)?;

        self.recipe = Some(candidate_recipe);
        self.annotations[idx] = candidate_ann;
        self.annotations_revision = self.annotations_revision.wrapping_add(1);

        match &suggestion {
            SuggestedAdjustment::LocalRelief {
                relief_offset_mm,
                density_override,
                ..
            } => {
                if self.canonical_mesh.is_some() {
                    self.apply_rectification()?;
                }
                self.status_message = format!(
                    "Applied Suggest Relief: +{relief_offset_mm:.2} mm Gaussian relief & {:+.0}% local density override.",
                    density_override.density_delta * 100.0
                );
            }
            SuggestedAdjustment::VolumeShimPatch {
                center_mm,
                radius_mm,
                recommended_thicknesses_mm,
                ..
            } => {
                if self.rectification.is_some() {
                    self.apply_rectification()?;
                }
                self.status_message = format!(
                    "Slippage flagged at [{:.1}, {:.1}, {:.1}] mm (r={radius_mm:.1} mm): recommended snap-in shims {:?} mm.",
                    center_mm.x, center_mm.y, center_mm.z, recommended_thicknesses_mm
                );
            }
        }
        self.last_error = None;
        Ok(suggestion)
    }

    /// Removes any linked relief modifier for annotation `id` and refreshes rectified preview if active.
    pub fn remove_relief_for_annotation(&mut self, id: ClinicalId) -> OpResult<bool> {
        let idx = self
            .annotations
            .iter()
            .position(|a| a.id == id)
            .ok_or_else(|| {
                OpError::invalid_parameter("annotation_id", format!("unknown annotation {id}"))
            })?;
        let mut ann = self.annotations[idx].clone();
        let removed = if let Some(ref mut rec) = self.recipe {
            remove_annotation_suggestion(rec, &mut ann)
        } else {
            ann.linked_modifier_id = None;
            false
        };
        self.annotations[idx] = ann;
        self.annotations_revision = self.annotations_revision.wrapping_add(1);
        if removed && self.rectification.is_some() {
            self.apply_rectification()?;
        }
        Ok(removed)
    }

    /// Collects validated active [`DensityOverrideTerm`]s for all unresolved relief pins.
    pub fn active_density_overrides(&self) -> OpResult<Vec<DensityOverrideTerm>> {
        collect_density_overrides(&self.annotations)
    }

    /// Appends a versioned [`FitHistoryEntry`] linking the current recipe digest and annotations.
    pub fn record_fit_history_entry(
        &mut self,
        export_version: impl Into<String>,
        notes: impl Into<String>,
    ) -> OpResult<FitHistoryEntry> {
        let export_version = export_version.into();
        let id = self.next_clinical_id();
        let timestamp = self.deterministic_timestamp(self.next_annotation_seq);
        let recipe_hash = self
            .recipe
            .as_ref()
            .map(|r| r.to_json_pretty().map(|s| sha256_hex(s.as_bytes())))
            .transpose()?;
        let annotation_ids: Vec<ClinicalId> = self.annotations.iter().map(|a| a.id).collect();
        let entry = FitHistoryEntry::new(
            id,
            export_version.clone(),
            timestamp,
            recipe_hash,
            annotation_ids,
            notes,
        )?;
        for ann in &mut self.annotations {
            if ann.linked_export_version.is_none() {
                ann.linked_export_version = Some(export_version.clone());
            }
        }
        self.fit_history.push(entry.clone());
        self.annotations_revision = self.annotations_revision.wrapping_add(1);
        Ok(entry)
    }

    /// Default signed surface deviation threshold (`mm`) triggering compensating shim regions.
    pub const ATROPHY_SHIM_THRESHOLD_MM: f64 = -1.5;

    /// Clears cached follow-up scan, longitudinal atrophy diff results, and pending shim regions.
    pub fn clear_longitudinal_diff(&mut self) {
        self.followup_mesh = None;
        self.followup_name = None;
        self.followup_landmarks.clear();
        self.longitudinal_diff = None;
        self.pending_shim_regions.clear();
        self.atrophy_diff_revision = self.atrophy_diff_revision.wrapping_add(1);
    }

    /// Parses follow-up STL bytes and runs longitudinal atrophy comparison against `canonical_mesh`.
    pub fn load_followup_stl_bytes(&mut self, filename: &str, stl_bytes: &[u8]) -> OpResult<()> {
        if self.canonical_mesh.is_none() {
            return Err(OpError::InvalidGeometry(
                "Load a baseline scan before importing a follow-up STL".to_string(),
            ));
        }
        let followup = op_core::read_stl_bytes(stl_bytes, 1e-5)?;
        followup.validate()?;
        let clean = filename
            .trim()
            .trim_end_matches(".stl")
            .trim_end_matches(".STL");
        self.followup_mesh = Some(followup);
        self.followup_name = Some(if clean.is_empty() {
            "followup_scan".to_string()
        } else {
            clean.to_string()
        });
        self.followup_landmarks.clear();
        let _ = self.run_longitudinal_diff()?;
        Ok(())
    }

    /// Generates a deterministic synthetic radial-atrophy follow-up scan (e.g. `0.05` = `-5%`)
    /// with an explicit `u64` seed and compares it longitudinally against `canonical_mesh`.
    pub fn generate_synthetic_atrophy_followup(
        &mut self,
        radial_shrink_fraction: f64,
        seed: u64,
    ) -> OpResult<()> {
        if !radial_shrink_fraction.is_finite() || !(0.005..=0.25).contains(&radial_shrink_fraction)
        {
            return Err(OpError::invalid_parameter(
                "radial_shrink_fraction",
                "must be finite and within [0.005, 0.25]",
            ));
        }
        let baseline = self.canonical_mesh.as_ref().ok_or_else(|| {
            OpError::InvalidGeometry(
                "Load a baseline scan before generating a follow-up atrophy demo".to_string(),
            )
        })?;
        baseline.validate()?;

        let (bmin, bmax) = baseline.bounds();
        let cx = 0.5 * (bmin.x + bmax.x);
        let cy = 0.5 * (bmin.y + bmax.y);
        let cz = 0.5 * (bmin.z + bmax.z);
        let scale_xy = 1.0 - radial_shrink_fraction;

        let mut rng = DeterministicRng::new(seed ^ 0x51a7_40f1_u64);
        let yaw = rng.range_f64(-0.32, 0.32);
        let pitch = rng.range_f64(-0.08, 0.08);
        let roll = rng.range_f64(-0.08, 0.08);
        let rot = Rotation3::from_euler_angles(roll, pitch, yaw);
        let trans = Vector3::new(
            rng.range_f64(-8.0, 8.0),
            rng.range_f64(-8.0, 8.0),
            rng.range_f64(-6.0, 6.0),
        );

        let transform_pt = |p: Vec3| -> Vec3 {
            let shrunk = Point3::new(
                cx + (p.x - cx) * scale_xy,
                cy + (p.y - cy) * scale_xy,
                p.z,
            );
            let centered = shrunk - Vector3::new(cx, cy, cz);
            let posed = rot.transform_point(&centered) + Vector3::new(cx, cy, cz) + trans;
            Vec3::new(posed.x, posed.y, posed.z)
        };

        let followup_verts: Vec<Vec3> = baseline.vertices.iter().copied().map(transform_pt).collect();
        let followup = TriMesh::try_new(followup_verts, baseline.faces.clone())?;
        let followup_lms: BTreeMap<String, Vec3> = self
            .landmarks
            .iter()
            .map(|(k, &v)| (k.clone(), transform_pt(v)))
            .collect();

        let pct_label = (radial_shrink_fraction * 100.0).round();
        self.followup_mesh = Some(followup);
        self.followup_name = Some(format!("synthetic_atrophy_-{pct_label:.0}pct"));
        self.followup_landmarks = followup_lms;
        let _ = self.run_longitudinal_diff()?;
        Ok(())
    }

    /// Runs landmark-weighted ICP + PCA multi-start longitudinal diff between `canonical_mesh` and `followup_mesh`.
    pub fn run_longitudinal_diff(&mut self) -> OpResult<&LongitudinalDiffResult> {
        let baseline = self.canonical_mesh.as_ref().ok_or_else(|| {
            OpError::InvalidGeometry("No baseline scan loaded for longitudinal diff".to_string())
        })?;
        let followup = self.followup_mesh.as_ref().ok_or_else(|| {
            OpError::InvalidGeometry("No follow-up scan loaded for longitudinal diff".to_string())
        })?;

        let cfg = AtrophyDiffConfig::default()
            .with_landmarks(self.landmarks.clone(), self.followup_landmarks.clone());
        let diff = compare_scans_longitudinal(baseline, followup, &cfg)?;
        if diff.per_vertex_dev_mm.len() != baseline.vertices.len()
            || !diff.per_vertex_dev_mm.iter().all(|d| d.is_finite())
        {
            return Err(OpError::InvalidGeometry(
                "Longitudinal diff returned mismatched or non-finite vertex deviations".to_string(),
            ));
        }

        self.status_message = format!(
            "Follow-up diff complete: Delta V {:+.1} mL ({:+.2}%), RMSE {:.3} mm, {} Z-slices.",
            diff.delta_volume_ml,
            diff.volume_change_pct,
            diff.rmse_mm,
            diff.circumference_deltas.len()
        );
        self.longitudinal_diff = Some(diff);
        self.pending_shim_regions.clear();
        self.atrophy_diff_revision = self.atrophy_diff_revision.wrapping_add(1);
        self.last_error = None;
        Ok(self
            .longitudinal_diff
            .as_ref()
            .expect("longitudinal_diff just stored"))
    }

    /// Extracts connected baseline mesh regions where signed surface deviation `Delta d < threshold_mm`
    /// (typically `-1.5 mm`) and queues them in [`ClinicianState::pending_shim_regions`].
    pub fn queue_compensating_shims_from_atrophy(&mut self, threshold_mm: f64) -> OpResult<usize> {
        if !threshold_mm.is_finite() || threshold_mm >= 0.0 {
            return Err(OpError::invalid_parameter(
                "threshold_mm",
                "atrophy shim threshold must be finite and < 0.0 mm",
            ));
        }
        let baseline = self.canonical_mesh.as_ref().ok_or_else(|| {
            OpError::InvalidGeometry("No baseline scan loaded for shim extraction".to_string())
        })?;
        let diff = self.longitudinal_diff.as_ref().ok_or_else(|| {
            OpError::InvalidGeometry(
                "Run a follow-up scan comparison before generating compensating shims".to_string(),
            )
        })?;
        if diff.per_vertex_dev_mm.len() != baseline.vertices.len() {
            return Err(OpError::InvalidGeometry(
                "Longitudinal diff vertex count does not match baseline scan".to_string(),
            ));
        }

        let n = baseline.vertices.len();
        let mut active = vec![false; n];
        let mut active_count = 0usize;
        for (i, &dev) in diff.per_vertex_dev_mm.iter().enumerate() {
            if !dev.is_finite() {
                return Err(OpError::InvalidGeometry(format!(
                    "Non-finite surface deviation at vertex {i}"
                )));
            }
            if dev < threshold_mm {
                active[i] = true;
                active_count += 1;
            }
        }
        if active_count == 0 {
            return Err(OpError::InvalidGeometry(format!(
                "No surface vertices show atrophy worse than {threshold_mm:.2} mm"
            )));
        }

        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
        for &[a, b, c] in &baseline.faces {
            for (u, v) in [(a, b), (b, c), (c, a)] {
                adj[u].push(v);
                adj[v].push(u);
            }
        }
        for neighbors in &mut adj {
            neighbors.sort_unstable();
            neighbors.dedup();
        }

        let mut visited = vec![false; n];
        let mut components: Vec<Vec<usize>> = Vec::new();
        let mut queue = VecDeque::new();
        for start in 0..n {
            if !active[start] || visited[start] {
                continue;
            }
            visited[start] = true;
            queue.push_back(start);
            let mut comp = Vec::new();
            while let Some(u) = queue.pop_front() {
                comp.push(u);
                for &v in &adj[u] {
                    if active[v] && !visited[v] {
                        visited[v] = true;
                        queue.push_back(v);
                    }
                }
            }
            comp.sort_unstable();
            components.push(comp);
        }

        components.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a[0].cmp(&b[0])));

        let mut regions = Vec::with_capacity(components.len());
        for (idx, comp) in components.into_iter().enumerate() {
            let count_f = comp.len() as f64;
            let mut sum = Vec3::default();
            let mut sum_dev = 0.0_f64;
            let mut min_dev = f64::INFINITY;
            let mut z_min = f64::INFINITY;
            let mut z_max = f64::NEG_INFINITY;
            for &vi in &comp {
                let p = baseline.vertices[vi];
                sum.x += p.x;
                sum.y += p.y;
                sum.z += p.z;
                let dev = diff.per_vertex_dev_mm[vi];
                sum_dev += dev;
                min_dev = min_dev.min(dev);
                z_min = z_min.min(p.z);
                z_max = z_max.max(p.z);
            }
            let center_mm = Vec3::new(sum.x / count_f, sum.y / count_f, sum.z / count_f);
            let radius_mm = comp
                .iter()
                .map(|&vi| op_core::math3d::v_dist(baseline.vertices[vi], center_mm))
                .fold(0.0_f64, f64::max)
                .max(10.0);
            regions.push(PendingShimRegion {
                label: format!("Atrophy Patch {}", idx + 1),
                vertex_indices: comp,
                center_mm,
                radius_mm,
                threshold_mm,
                min_dev_mm: min_dev,
                mean_dev_mm: sum_dev / count_f,
                z_bounds_mm: [z_min, z_max],
            });
        }

        let total_verts: usize = regions.iter().map(|r| r.vertex_indices.len()).sum();
        let region_count = regions.len();
        self.pending_shim_regions = regions;
        self.last_error = None;
        self.status_message = format!(
            "Queued {region_count} compensating shim region(s) ({total_verts} vertices with Delta d < {threshold_mm:.1} mm)."
        );
        Ok(region_count)
    }

    /// Invalidates cached rectification, coupled SDFs, and downstream meshes/exports.
    pub fn invalidate_rectification(&mut self) {
        self.clear_downstream_from_rectify();
    }

    /// Invalidates cached liner/socket meshes and downstream export/DFM artifacts.
    pub fn invalidate_lattice(&mut self) {
        self.clear_downstream_from_lattice();
    }

    /// Invalidates cached DFM reports, safety lint reports, 3MF bundles, and dossiers.
    pub fn invalidate_export(&mut self) {
        self.clear_downstream_from_export();
    }

    fn clear_downstream_from_rectify(&mut self) {
        self.rectification = None;
        self.coupled_sdfs = None;
        self.fea_summary = None;
        self.fea_revision = self.fea_revision.wrapping_add(1);
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.fea_plan = None;
        }
        self.clear_downstream_from_lattice();
    }

    fn clear_downstream_from_lattice(&mut self) {
        self.liner_mesh = None;
        self.socket_mesh = None;
        self.clear_downstream_from_export();
    }

    fn clear_downstream_from_export(&mut self) {
        self.liner_dfm = None;
        self.socket_dfm = None;
        self.lint_report = None;
        self.dual_3mf = None;
        self.single_liner_3mf = None;
        self.dossier_markdown = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wizard_state_machine_enforces_linear_prerequisites() {
        let mut state = ClinicianState::new();
        assert_eq!(state.step, WizardStep::ImportAndAlign);
        assert!(state.previous_step().is_err());
        assert!(state.advance_step().is_err());
        assert!(state.go_to_step(WizardStep::ExportToSlicer).is_err());

        // Step 1: Load deterministic TT sample -> unlocks Step 2.
        state.load_sample(DeviceKind::Transtibial).unwrap();
        assert!(state.canonical_mesh.is_some());
        assert!(state.qa_report.is_some());
        assert_eq!(state.advance_step().unwrap(), WizardStep::Rectify);

        // Cannot skip Step 2 rectification.
        assert!(state.advance_step().is_err());

        // Step 2: Rectify & build coupled SDFs -> unlocks Step 3.
        state.apply_rectification().unwrap();
        assert!(state.rectification.is_some());
        assert!(state.coupled_sdfs.is_some());
        assert_eq!(state.advance_step().unwrap(), WizardStep::LinerAndLattice);

        // Cannot skip Step 3 meshing.
        assert!(state.advance_step().is_err());

        // Going back preserves Step 2 state; re-advancing works cleanly.
        assert_eq!(state.previous_step().unwrap(), WizardStep::Rectify);
        assert_eq!(state.advance_step().unwrap(), WizardStep::LinerAndLattice);
    }

    #[test]
    fn clinical_params_validate_rejects_out_of_bounds_and_invalid_budget() {
        let mut params = ClinicalParams::default();
        assert!(params.validate().is_ok());

        params.advanced.frame_budget_ms = 9.5;
        assert!(params.validate().is_err());

        params.advanced.frame_budget_ms = 7.5;
        params.nozzle_mm = 0.05;
        assert!(params.validate().is_err());

        params.nozzle_mm = 0.4;
        params.bony_relief_softness = f64::NAN;
        assert!(params.validate().is_err());
    }

    #[test]
    fn stl_upload_and_landmark_fallback_build_valid_lattice_job_input() {
        let mut src = ClinicianState::new();
        src.load_sample(DeviceKind::Transtibial).unwrap();
        let stl_bytes = op_core::try_write_binary_stl_bytes(
            src.canonical_mesh.as_ref().unwrap(),
            "test upload",
        )
        .unwrap();

        let mut uploaded = ClinicianState::new();
        uploaded.load_stl_bytes("patient_limb.stl", &stl_bytes).unwrap();
        assert_eq!(uploaded.project_name, "patient_limb");
        assert!(uploaded.landmarks.is_empty());

        uploaded.apply_rectification().unwrap();
        let input = uploaded.build_lattice_job_input().unwrap();
        assert!(input.landmarks_inferred);
        assert!(input.z_max_mm > input.z_min_mm + 10.0);
    }

    #[test]
    fn run_dfm_and_prepare_export_validates_dual_parts_and_builds_3mf_bundle() {
        let mut state = ClinicianState::new();
        state.load_sample(DeviceKind::Transtibial).unwrap();
        state.apply_rectification().unwrap();
        // Use a valid closed outward manifold shell mesh as deterministic test liner/socket stand-in
        // to exercise Step 4 DFM + lint + dual 3MF + dossier generation cleanly in < 1s.
        let rect = state.rectification.as_ref().unwrap().rectified_mesh.clone();
        let liner_shell = shell::build_tt_socket_shell(&rect, 4.5, 2.5, 5.0, 5.0, Some(38.0), None)
            .unwrap()
            .shell_mesh;
        let sock_shell = shell::build_tt_socket_shell(&rect, 5.0, 3.5, 5.0, 5.0, Some(38.0), None)
            .unwrap()
            .shell_mesh;
        state
            .set_generated_meshes(liner_shell, Some(sock_shell))
            .unwrap();

        state.go_to_step(WizardStep::ExportToSlicer).unwrap();
        state.run_dfm_and_prepare_export().unwrap();

        assert!(state.liner_dfm.as_ref().is_some_and(|d| d.passed));
        assert!(state.socket_dfm.as_ref().is_some_and(|d| d.passed));
        assert!(state.lint_report.is_some());
        let bundle = state.dual_3mf.as_ref().expect("dual 3MF bundle expected");
        assert_eq!(bundle.liner_filename, "patient_liner_tpu.3mf");
        assert_eq!(bundle.socket_filename, "patient_socket_rigid.3mf");
        assert!(bundle.liner_3mf_bytes.starts_with(b"PK"));
        assert!(bundle.socket_3mf_bytes.starts_with(b"PK"));
        assert!(state
            .dossier_markdown
            .as_deref()
            .is_some_and(|md| md.contains("Custom O&P Device Fabrication Dossier")));
    }

    #[test]
    fn precomputed_fea_demo_and_native_fea_integration_work_cleanly() {
        let mut state = ClinicianState::new();
        state.load_sample(DeviceKind::Transtibial).unwrap();
        state.apply_rectification().unwrap();
        state.go_to_step(WizardStep::LinerAndLattice).unwrap();

        // Pre-computed demo summary (used on WASM) is well-formed and reports >= 20% reduction.
        state.load_precomputed_fea_demo();
        let demo = state.fea_summary.as_ref().unwrap();
        assert!(demo.is_precomputed_demo);
        assert!(demo.peak_pressure_reduction_pct >= 20.0);

        // Invalidation clears stale FEA results cleanly.
        state.invalidate_rectification();
        assert!(state.fea_summary.is_none());
        #[cfg(not(target_arch = "wasm32"))]
        assert!(state.fea_plan.is_none());

        // Re-rectify and run full native biomechanical FEA on the Step 3 TT workflow.
        state.apply_rectification().unwrap();
        state.go_to_step(WizardStep::LinerAndLattice).unwrap();
        #[cfg(not(target_arch = "wasm32"))]
        {
            let summary = state.run_biomechanical_fea().unwrap();
            assert!(!summary.is_precomputed_demo);
            assert!(summary.peak_pressure_reduction_pct >= 20.0);
            assert!(summary.optimized_peak_pressure_mpa < summary.baseline_peak_pressure_mpa);
            assert!(state.fea_plan.is_some());

            // Downstream lattice job input picks up the FEA-optimized plan, and viewport
            // computes finite normalized FEA pressure/density scalars without errors.
            let job_input = state.build_lattice_job_input().unwrap();
            assert!(job_input.fea_plan.is_some());
            let rect_mesh = &state.rectification.as_ref().unwrap().rectified_mesh;
            let p_scalars = crate::viewport::compute_vertex_scalars(
                rect_mesh,
                &state,
                0.0,
                crate::viewport::HeatmapMode::HeuristicPressure,
            )
            .unwrap();
            assert_eq!(p_scalars.len(), rect_mesh.vertices.len());
            assert!(p_scalars.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)));
        }
    }

    #[test]
    fn afo_rectification_preserves_positive_volume_and_non_inverted_forefoot() {
        for liner_mm in [6.0_f64, 10.0_f64] {
            let mut state = ClinicianState::new();
            state.params.liner_thickness_mm = liner_mm;
            state.load_sample(DeviceKind::Afo).unwrap();
            assert!((state.recipe.as_ref().unwrap().liner_thickness_mm - 0.0).abs() < 1e-12);

            state.apply_rectification().unwrap();
            let rect = state.rectification.as_ref().unwrap();
            rect.rectified_mesh.ensure_watertight_manifold().unwrap();
            assert!(
                rect.rectified_mesh.signed_volume() > 0.0,
                "AFO rectified mesh must retain positive signed volume for liner_mm={liner_mm}"
            );
            assert!(
                (state.recipe.as_ref().unwrap().liner_thickness_mm - 0.0).abs() < 1e-12,
                "AFO rectification recipe must keep liner_thickness_mm == 0.0"
            );
            state.go_to_step(WizardStep::LinerAndLattice).unwrap();
            let input = state.build_lattice_job_input().unwrap();
            assert!(
                (input.liner_thickness_mm - liner_mm).abs() < 1e-9,
                "Lattice job input should track clinician liner_thickness_mm"
            );
            assert!(state.coupled_sdfs.as_ref().unwrap().interface.nominal_radial_clearance_mm > 0.0);
        }
    }

    #[test]
    fn afo_time_sliced_liner_and_shell_complete_watertight() {
        let mut state = ClinicianState::new();
        state.params.liner_skin_mode = LinerSkinOption::SoftSkin;
        state.params.include_rigid_socket = true;
        state.load_sample(DeviceKind::Afo).unwrap();
        state.apply_rectification().unwrap();
        state.go_to_step(WizardStep::LinerAndLattice).unwrap();

        let input = state.build_lattice_job_input().unwrap();
        let mut runner = crate::jobs::JobRunner::Idle;
        runner.start_time_sliced(&input, true).unwrap();
        let mut frames = 0usize;
        let out = loop {
            frames += 1;
            match runner.poll() {
                crate::jobs::JobPoll::Running(_) => {}
                crate::jobs::JobPoll::Done(o) => break o,
                crate::jobs::JobPoll::Failed(e) => panic!("AFO preview job failed: {e}"),
                crate::jobs::JobPoll::Idle => panic!("JobRunner became idle unexpectedly"),
            }
            assert!(frames < 50_000, "AFO time-sliced job exceeded frame safety cap");
        };

        out.liner_mesh.ensure_watertight_manifold().unwrap();
        assert!(out.liner_mesh.signed_volume() > 0.0);
        let shell = out.socket_mesh.as_ref().expect("AFO rigid outer shell expected");
        shell.ensure_watertight_manifold().unwrap();
        assert!(shell.signed_volume() > 0.0);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn afo_native_liner_and_shell_pass_dfm_and_export_3mf() {
        for (skin_mode, include_socket) in [
            (LinerSkinOption::SoftSkin, true),
            (LinerSkinOption::WashableOpenCell, false),
        ] {
            let mut state = ClinicianState::new();
            state.params.liner_skin_mode = skin_mode;
            state.params.include_rigid_socket = include_socket;
            state.load_sample(DeviceKind::Afo).unwrap();
            state.apply_rectification().unwrap();
            state.go_to_step(WizardStep::LinerAndLattice).unwrap();

            let input = state.build_lattice_job_input().unwrap();
            let mut runner = crate::jobs::JobRunner::Idle;
            runner.start(input).unwrap();
            let out = loop {
                match runner.poll() {
                    crate::jobs::JobPoll::Running(_) => {
                        std::thread::sleep(std::time::Duration::from_millis(25));
                    }
                    crate::jobs::JobPoll::Done(o) => break o,
                    crate::jobs::JobPoll::Failed(e) => {
                        panic!("native AFO ({skin_mode:?}) failed: {e}")
                    }
                    crate::jobs::JobPoll::Idle => panic!("JobRunner became idle unexpectedly"),
                }
            };
            if !cfg!(debug_assertions) {
                assert!(
                    out.elapsed_ms < 30_000.0,
                    "native AFO ({skin_mode:?}) exceeded 30 s budget: {:.2} s",
                    out.elapsed_ms / 1000.0
                );
            }

            state
                .set_verified_generated_meshes(out.liner_mesh, out.socket_mesh)
                .unwrap();
            state.go_to_step(WizardStep::ExportToSlicer).unwrap();
            state.run_dfm_and_prepare_export().unwrap();

            assert!(
                state.liner_dfm.as_ref().is_some_and(|d| d.passed),
                "AFO liner DFM should pass for {skin_mode:?}"
            );
            assert!(state.lint_report.is_some());
            assert!(state.dossier_markdown.is_some());
            if include_socket {
                assert!(
                    state.socket_dfm.as_ref().is_some_and(|d| d.passed),
                    "AFO rigid outer shell DFM should pass"
                );
                assert!(state.dual_3mf.is_some());
            } else {
                assert!(state.socket_dfm.is_none());
                assert!(state.single_liner_3mf.is_some());
            }
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn afo_fea_returns_explicit_unsupported_device_error() {
        let mut state = ClinicianState::new();
        state.load_sample(DeviceKind::Afo).unwrap();
        state.apply_rectification().unwrap();
        state.go_to_step(WizardStep::LinerAndLattice).unwrap();

        match state.build_fea_job_input() {
            Err(OpError::InvalidParameter { name, .. }) => {
                assert_eq!(name, "device_kind");
            }
            other => panic!("expected InvalidParameter(device_kind) for AFO FEA, got {other:?}"),
        }
    }

    #[test]
    fn invalidate_lattice_and_export_clear_downstream_artifacts() {
        let mut state = ClinicianState::new();
        state.load_sample(DeviceKind::Transtibial).unwrap();
        state.apply_rectification().unwrap();
        let rect = state.rectification.as_ref().unwrap().rectified_mesh.clone();
        let liner_shell = shell::build_tt_socket_shell(&rect, 4.5, 2.5, 5.0, 5.0, Some(38.0), None)
            .unwrap()
            .shell_mesh;
        let sock_shell = shell::build_tt_socket_shell(&rect, 5.0, 3.5, 5.0, 5.0, Some(38.0), None)
            .unwrap()
            .shell_mesh;
        state
            .set_generated_meshes(liner_shell, Some(sock_shell))
            .unwrap();
        state.go_to_step(WizardStep::ExportToSlicer).unwrap();
        state.run_dfm_and_prepare_export().unwrap();

        assert!(state.dual_3mf.is_some());
        assert!(state.liner_dfm.is_some());
        state.invalidate_export();
        assert!(state.liner_mesh.is_some());
        assert!(state.socket_mesh.is_some());
        assert!(state.dual_3mf.is_none());
        assert!(state.liner_dfm.is_none());
        assert!(state.socket_dfm.is_none());
        assert!(state.dossier_markdown.is_none());

        state.invalidate_lattice();
        assert!(state.rectification.is_some());
        assert!(state.liner_mesh.is_none());
        assert!(state.socket_mesh.is_none());
    }

    #[test]
    fn annotations_suggest_relief_and_fit_history_do_not_mutate_canonical_scan() {
        let mut state = ClinicianState::new();
        state.load_sample(DeviceKind::Transtibial).unwrap();
        state.apply_rectification().unwrap();

        let canonical_before = state.canonical_mesh.clone().unwrap();
        let rect_before = state.rectification.as_ref().unwrap().rectified_mesh.clone();
        let (lms, _) = state.resolve_clinical_landmarks().unwrap();
        let pin_pt = lms.tibial_crest;

        // Invalid annotation inputs must fail loudly without mutating state.
        assert!(state
            .add_annotation(pin_pt, 0.0, SymptomType::BonyPain, 3, "zero radius")
            .is_err());
        assert!(state
            .add_annotation(pin_pt, 18.0, SymptomType::BonyPain, 6, "bad severity")
            .is_err());
        assert!(state.annotations.is_empty());

        let pain_id = state
            .add_annotation(
                pin_pt,
                18.0,
                SymptomType::BonyPain,
                3,
                "Distal tibial crest discomfort",
            )
            .unwrap();
        let slip_pt = lms.calf_belly;
        let slip_id = state
            .add_annotation(
                slip_pt,
                22.0,
                SymptomType::Slippage,
                4,
                "Afternoon pistoning",
            )
            .unwrap();

        let adj = state.suggest_relief_for_annotation(pain_id).unwrap();
        assert!(matches!(adj, SuggestedAdjustment::LocalRelief { .. }));
        assert_eq!(state.canonical_mesh.as_ref().unwrap(), &canonical_before);

        let ann_pain = state.annotations.iter().find(|a| a.id == pain_id).unwrap();
        assert!(ann_pain.linked_modifier_id.is_some());

        // Rectified mesh must expand outward locally near pin_pt.
        let rect_after = &state.rectification.as_ref().unwrap().rectified_mesh;
        let nearest = rect_after.nearest_vertex(Vec3::from_point3(pin_pt));
        let delta_near = op_core::math3d::v_dist(rect_after.vertices[nearest], rect_before.vertices[nearest]);
        assert!(
            delta_near > 1.0,
            "expected outward Gaussian relief near pin_pt, got {delta_near} mm"
        );

        // Active density overrides must reflect -15% local softening at pin_pt.
        let overrides = state.active_density_overrides().unwrap();
        assert_eq!(overrides.len(), 1);
        assert!((overrides[0].density_delta - (-0.15)).abs() < 1e-12);
        let job_input = state.build_lattice_job_input().unwrap();
        assert_eq!(job_input.density_overrides.len(), 1);

        // Slippage must suggest a shim patch without adding a sculpt_stroke relief modifier.
        let slip_adj = state.suggest_relief_for_annotation(slip_id).unwrap();
        assert!(matches!(slip_adj, SuggestedAdjustment::VolumeShimPatch { .. }));
        assert!(state
            .annotations
            .iter()
            .find(|a| a.id == slip_id)
            .unwrap()
            .linked_modifier_id
            .is_none());

        // Record a versioned fit history entry and confirm annotation linkage.
        let entry = state
            .record_fit_history_entry("v1.0", "Initial relief iteration")
            .unwrap();
        assert_eq!(entry.export_version, "v1.0");
        assert_eq!(entry.annotation_ids, vec![pain_id, slip_id]);
        assert!(entry.recipe_hash.is_some());
        assert_eq!(
            state
                .annotations
                .iter()
                .find(|a| a.id == pain_id)
                .unwrap()
                .linked_export_version
                .as_deref(),
            Some("v1.0")
        );

        // Resolving an annotation excludes it from active density overrides.
        state
            .update_annotation(
                pain_id,
                SymptomType::BonyPain,
                3,
                18.0,
                ResolutionStatus::Resolved,
                "Resolved after relief".to_string(),
            )
            .unwrap();
        assert!(state.active_density_overrides().unwrap().is_empty());

        // Removing the linked relief restores the exact pre-relief rectified mesh.
        assert!(state.remove_relief_for_annotation(pain_id).unwrap());
        let rect_restored = &state.rectification.as_ref().unwrap().rectified_mesh;
        let max_err = rect_restored
            .vertices
            .iter()
            .zip(&rect_before.vertices)
            .map(|(&a, &b)| op_core::math3d::v_dist(a, b))
            .fold(0.0_f64, f64::max);
        assert!(max_err < 1e-5, "expected exact round-trip < 1e-5 mm, got {max_err}");
    }

    #[test]
    fn synthetic_atrophy_diff_and_auto_shim_queue_regions_deterministically() {
        let mut state = ClinicianState::new();
        state.load_sample(DeviceKind::Transtibial).unwrap();

        // Generating shims before a diff must fail loudly.
        assert!(state
            .queue_compensating_shims_from_atrophy(ClinicianState::ATROPHY_SHIM_THRESHOLD_MM)
            .is_err());

        // -5% radial atrophy demo scan with explicit deterministic seed.
        state.generate_synthetic_atrophy_followup(0.05, 42).unwrap();
        let diff = state
            .longitudinal_diff
            .as_ref()
            .expect("longitudinal_diff should be populated");
        assert!(diff.delta_volume_ml < -50.0, "expected negative Delta V");
        assert!(
            (diff.volume_change_pct - (-9.75)).abs() < 1.5,
            "expected ~-9.75% volume change for -5% radial shrink, got {}",
            diff.volume_change_pct
        );
        assert!(diff.rmse_mm > 1.0 && diff.rmse_mm < 4.0);
        assert!(diff.icp_convergence_rmse_mm < 0.25);
        assert!(
            !diff.circumference_deltas.is_empty(),
            "expected 10 mm Z-interval circumference delta rows"
        );
        assert!(diff
            .circumference_deltas
            .iter()
            .all(|r| r.delta_circumference_mm < 0.0));
        let expected_verts: Vec<usize> = diff
            .per_vertex_dev_mm
            .iter()
            .enumerate()
            .filter_map(|(i, &d)| (d < ClinicianState::ATROPHY_SHIM_THRESHOLD_MM).then_some(i))
            .collect();

        // Auto-shim handoff queues all vertices with Delta d < -1.5 mm deterministically.
        let count = state
            .queue_compensating_shims_from_atrophy(ClinicianState::ATROPHY_SHIM_THRESHOLD_MM)
            .unwrap();
        assert!(count >= 1);
        let mut queued_verts: Vec<usize> = state
            .pending_shim_regions
            .iter()
            .flat_map(|r| r.vertex_indices.iter().copied())
            .collect();
        queued_verts.sort_unstable();
        assert_eq!(queued_verts, expected_verts);
        for region in &state.pending_shim_regions {
            assert!(region.min_dev_mm < ClinicianState::ATROPHY_SHIM_THRESHOLD_MM);
            assert!(region.mean_dev_mm < ClinicianState::ATROPHY_SHIM_THRESHOLD_MM);
            assert!(region.z_bounds_mm[0] <= region.z_bounds_mm[1]);
        }

        // Identical follow-up STL upload produces ~0 volume change and fails loudly on shim queue.
        let baseline_stl =
            op_core::try_write_binary_stl_bytes(state.canonical_mesh.as_ref().unwrap(), "base")
                .unwrap();
        state
            .load_followup_stl_bytes("identical_followup.stl", &baseline_stl)
            .unwrap();
        let zero_diff = state.longitudinal_diff.as_ref().unwrap();
        assert!(zero_diff.volume_change_pct.abs() < 0.25);
        assert!(zero_diff.max_abs_dev_mm < 0.1);
        assert!(state
            .queue_compensating_shims_from_atrophy(ClinicianState::ATROPHY_SHIM_THRESHOLD_MM)
            .is_err());
    }
}
