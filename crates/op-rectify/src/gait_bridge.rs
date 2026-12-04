//! OpenCap / OpenSim `.mot` / `.sto` kinematics bridge for O&P alignment and ISO 10328 load sizing.

use std::path::Path;

use serde::{Deserialize, Serialize};

use op_core::{OpError, OpResult};

/// Parsed OpenSim / OpenCap `.mot` or `.sto` time-series table.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GaitTable {
    pub columns: Vec<String>,
    pub rows: Vec<Vec<f64>>,
    pub in_degrees: bool,
}

impl GaitTable {
    /// Extracts a column series by exact column header name.
    pub fn column(&self, name: &str) -> OpResult<Vec<f64>> {
        let idx = self
            .columns
            .iter()
            .position(|c| c == name)
            .ok_or_else(|| {
                OpError::invalid_parameter("column", format!("missing gait column '{name}'"))
            })?;
        Ok(self.rows.iter().map(|r| r[idx]).collect())
    }

    /// Finds the first matching column name among exact case-insensitive or substring candidates.
    pub fn find_column(&self, candidates: &[&str]) -> Option<String> {
        for &cand in candidates {
            let cand_low = cand.to_ascii_lowercase();
            if let Some(found) = self
                .columns
                .iter()
                .find(|c| c.to_ascii_lowercase() == cand_low)
            {
                return Some(found.clone());
            }
        }
        for &cand in candidates {
            let cand_low = cand.to_ascii_lowercase();
            if let Some(found) = self
                .columns
                .iter()
                .find(|c| c.to_ascii_lowercase().contains(&cand_low))
            {
                return Some(found.clone());
            }
        }
        None
    }
}

/// Actionable O&P gait symmetry, foot-drop, and ISO 10328 load-sizing metrics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GaitClinicalSummary {
    pub affected_side: String,
    pub duration_s: f64,
    pub sample_count: usize,
    pub peak_knee_flexion_affected_deg: f64,
    pub peak_knee_flexion_contralateral_deg: f64,
    pub knee_flexion_asymmetry_pct: f64,
    pub min_ankle_angle_affected_deg: f64,
    pub peak_ankle_dorsiflexion_affected_deg: f64,
    pub peak_vertical_grf_bw: f64,
    pub recommended_iso10328_force_n: f64,
    pub recommendations: Vec<String>,
}

/// Parses an OpenSim / OpenCap `.mot` or `.sto` kinematics/kinetics text payload.
pub fn parse_opensim_mot_str(text: &str) -> OpResult<GaitTable> {
    let lines: Vec<&str> = text.lines().collect();
    let mut in_degrees = true;
    let mut header_end_idx: Option<usize> = None;

    for (i, line) in lines.iter().enumerate() {
        let low = line.trim().to_ascii_lowercase();
        if let Some(rest) = low.strip_prefix("indegrees=") {
            let val = rest.trim();
            in_degrees = matches!(val, "yes" | "true" | "1");
        }
        if low == "endheader" {
            header_end_idx = Some(i);
            break;
        }
    }

    let end_idx = header_end_idx.ok_or_else(|| {
        OpError::invalid_parameter("mot", "invalid .mot/.sto payload: missing 'endheader'")
    })?;

    let mut col_idx = end_idx + 1;
    while col_idx < lines.len() && lines[col_idx].trim().is_empty() {
        col_idx += 1;
    }
    if col_idx >= lines.len() {
        return Err(OpError::invalid_parameter(
            "mot",
            "missing column header row after 'endheader'",
        ));
    }

    let columns: Vec<String> = lines[col_idx]
        .split_whitespace()
        .map(ToOwned::to_owned)
        .collect();
    if columns.is_empty() {
        return Err(OpError::invalid_parameter("mot", "empty column header row"));
    }

    let mut rows = Vec::new();
    for raw in &lines[col_idx + 1..] {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        let vals: Vec<f64> = trimmed
            .split_whitespace()
            .map(|tok| {
                tok.parse::<f64>().map_err(|_| {
                    OpError::invalid_parameter(
                        "mot",
                        format!("non-numeric token '{tok}' in gait data row"),
                    )
                })
            })
            .collect::<OpResult<Vec<f64>>>()?;
        if vals.iter().any(|v| !v.is_finite()) {
            return Err(OpError::invalid_parameter(
                "mot",
                "non-finite value in gait data row",
            ));
        }
        if vals.len() == columns.len() {
            rows.push(vals);
        }
    }

    if rows.is_empty() {
        return Err(OpError::invalid_parameter(
            "mot",
            "no numeric data rows found in .mot/.sto payload",
        ));
    }

    Ok(GaitTable {
        columns,
        rows,
        in_degrees,
    })
}

/// Parses an OpenSim / OpenCap `.mot` or `.sto` file from disk.
pub fn parse_opensim_mot(path: impl AsRef<Path>) -> OpResult<GaitTable> {
    let text = std::fs::read_to_string(path.as_ref())
        .map_err(|e| OpError::Serialization(format!("failed to read gait file: {e}")))?;
    parse_opensim_mot_str(&text)
}

/// Extracts O&P alignment diagnostics and ISO 10328 peak load sizing from an OpenSim `.mot` payload.
pub fn analyze_gait_mot_str(
    text: &str,
    affected_side: &str,
    body_mass_kg: f64,
) -> OpResult<GaitClinicalSummary> {
    if affected_side != "left" && affected_side != "right" {
        return Err(OpError::invalid_parameter(
            "affected_side",
            format!("affected_side must be 'left' or 'right' (got '{affected_side}')"),
        ));
    }
    if !body_mass_kg.is_finite() || body_mass_kg <= 0.0 {
        return Err(OpError::invalid_parameter(
            "body_mass_kg",
            "body_mass_kg must be finite and > 0 kg",
        ));
    }

    let table = parse_opensim_mot_str(text)?;
    let aff_s = if affected_side == "left" { "l" } else { "r" };
    let con_s = if affected_side == "left" { "r" } else { "l" };
    let deg_scale = if table.in_degrees {
        1.0
    } else {
        180.0 / std::f64::consts::PI
    };

    let duration_s = if let Some(time_col) = table.find_column(&["time"]) {
        let times = table.column(&time_col)?;
        (times.last().copied().unwrap_or(0.0) - times.first().copied().unwrap_or(0.0)).max(0.0)
    } else {
        (table.rows.len().saturating_sub(1)) as f64
    };

    let extract_deg_series = |cands: &[&str]| -> OpResult<Vec<f64>> {
        if let Some(name) = table.find_column(cands) {
            Ok(table
                .column(&name)?
                .into_iter()
                .map(|v| v * deg_scale)
                .collect())
        } else {
            Ok(Vec::new())
        }
    };

    let k_aff_c1 = format!("knee_angle_{aff_s}");
    let k_aff_c2 = format!("knee_flexion_{aff_s}");
    let k_con_c1 = format!("knee_angle_{con_s}");
    let k_con_c2 = format!("knee_flexion_{con_s}");
    let a_aff_c1 = format!("ankle_angle_{aff_s}");
    let a_aff_c2 = format!("ankle_dorsiflexion_{aff_s}");

    let knee_aff = extract_deg_series(&[&k_aff_c1, &k_aff_c2])?;
    let knee_con = extract_deg_series(&[&k_con_c1, &k_con_c2])?;
    let ankle_aff = extract_deg_series(&[&a_aff_c1, &a_aff_c2])?;

    let pk_knee_aff = knee_aff.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let pk_knee_aff = if pk_knee_aff.is_finite() {
        pk_knee_aff
    } else {
        0.0
    };
    let pk_knee_con = if knee_con.is_empty() {
        pk_knee_aff
    } else {
        knee_con.iter().copied().fold(f64::NEG_INFINITY, f64::max)
    };
    let mean_k = (0.5 * (pk_knee_aff.abs() + pk_knee_con.abs())).max(1.0);
    let asym = (pk_knee_aff - pk_knee_con).abs() / mean_k * 100.0;

    let min_ank = if ankle_aff.is_empty() {
        0.0
    } else {
        ankle_aff.iter().copied().fold(f64::INFINITY, f64::min)
    };
    let max_ank = if ankle_aff.is_empty() {
        0.0
    } else {
        ankle_aff.iter().copied().fold(f64::NEG_INFINITY, f64::max)
    };

    let g1 = format!("ground_force_{aff_s}_vy");
    let g2 = format!("grf_{aff_s}_y");
    let peak_bw =
        if let Some(grf_col) = table.find_column(&[&g1, &g2, "ground_force_vy", "1_ground_force_vy"]) {
            let raw_grf = table.column(&grf_col)?;
            let peak_n = raw_grf.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let bw_n = (body_mass_kg * 9.80665).max(1.0);
            if peak_n > 10.0 {
                peak_n / bw_n
            } else {
                peak_n
            }
        } else {
            1.20
        };

    // Scale ISO 10328 P5 (4025 N at 100 kg & 1.2 BW) proportionally to patient mass and measured GRF.
    let rec_force_n = body_mass_kg.max(50.0) * (peak_bw / 1.20) * 40.25;

    let mut recs = Vec::new();
    if !ankle_aff.is_empty() && min_ank < -8.0 {
        recs.push(format!(
            "Swing/loading plantarflexion drop ({min_ank:.1} deg): reinforce AFO ankle neck >= 4.5 mm and add +2 deg dorsiflexion bias."
        ));
    }
    if !knee_aff.is_empty() && !knee_con.is_empty() && (pk_knee_con - pk_knee_aff) > 8.0 {
        recs.push(format!(
            "Reduced affected knee flexion ({pk_knee_aff:.1} vs {pk_knee_con:.1} deg, {asym:.1}% asym): review socket flexion (+1 to +2 deg) or heel stiffness."
        ));
    }
    if asym > 15.0 && recs.is_empty() {
        recs.push(format!(
            "Notable sagittal knee asymmetry ({asym:.1}%): inspect prosthetic alignment and dynamic rollover."
        ));
    }
    if rec_force_n > 4025.0 {
        recs.push(format!(
            "Dynamic load sizing ({rec_force_n:.0} N) exceeds ISO 10328 P5 (4025 N): enforce >= 5.0 mm distal wall and 100% infill modifier."
        ));
    }
    if recs.is_empty() {
        recs.push(
            "Sagittal kinematics within nominal symmetry bounds; standard P5 (4025 N) sizing adequate."
                .to_string(),
        );
    }

    Ok(GaitClinicalSummary {
        affected_side: affected_side.to_string(),
        duration_s,
        sample_count: table.rows.len(),
        peak_knee_flexion_affected_deg: pk_knee_aff,
        peak_knee_flexion_contralateral_deg: pk_knee_con,
        knee_flexion_asymmetry_pct: asym,
        min_ankle_angle_affected_deg: min_ank,
        peak_ankle_dorsiflexion_affected_deg: max_ank,
        peak_vertical_grf_bw: peak_bw,
        recommended_iso10328_force_n: rec_force_n,
        recommendations: recs,
    })
}

/// Reads an OpenSim / OpenCap `.mot` or `.sto` file and returns [`GaitClinicalSummary`].
pub fn analyze_gait_mot(
    path: impl AsRef<Path>,
    affected_side: &str,
    body_mass_kg: f64,
) -> OpResult<GaitClinicalSummary> {
    let text = std::fs::read_to_string(path.as_ref())
        .map_err(|e| OpError::Serialization(format!("failed to read gait file: {e}")))?;
    analyze_gait_mot_str(&text, affected_side, body_mass_kg)
}
