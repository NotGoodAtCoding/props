//! Pre-baked orthotropic TPU RVE lookup and stiffness inversion demo (`--no-default-features` safe).
//!
//! Run:
//!   cargo run -p op-rve --no-default-features --example tpu_rve_lookup

use std::time::Instant;

use op_core::OpResult;
use op_rve::{RveTopology, RveTpuTable, TpuFilament};

fn run() -> OpResult<()> {
    let table = RveTpuTable::embedded()?;
    println!(
        "Loaded embedded TPU RVE table (version={}, seed={}, linear_grid={:?}, buckling_grid={:?})",
        table.version, table.seed, table.linear_grid_dims, table.buckling_grid_dims
    );
    println!();
    println!(
        "{:<10} {:<18} {:>6} {:>11} {:>11} {:>10} {:>12}",
        "Filament", "Topology", "rho", "E_axial", "E_radial", "nu_ax_rad", "buckling_eps"
    );
    println!("{}", "-".repeat(84));

    for filament in TpuFilament::all() {
        for topology in RveTopology::all() {
            for &rho in &[0.20, 0.35, 0.50] {
                let p = table.query(topology, rho, filament)?;
                println!(
                    "{:<10} {:<18} {:>6.2} {:>8.3} MPa {:>8.3} MPa {:>10.4} {:>12.4}",
                    filament.label(),
                    topology.as_str(),
                    rho,
                    p.e_axial,
                    p.e_radial,
                    p.nu_axial_radial,
                    p.buckling_onset_strain
                );
            }
        }
    }

    // Demonstrate inverse modulus-to-density lookup used by the liner optimizer.
    println!();
    let target_e_mpa: f64 = 0.65;
    for topology in RveTopology::all() {
        let (rho_lo, rho_hi) = table.density_bounds(topology, TpuFilament::Tpu85A)?;
        let p_lo = table.query(topology, rho_lo, TpuFilament::Tpu85A)?;
        let p_hi = table.query(topology, rho_hi, TpuFilament::Tpu85A)?;
        let clamped_target = target_e_mpa.clamp(p_lo.e_axial, p_hi.e_axial);
        let rho = table.invert_density_for_axial_modulus(
            topology,
            TpuFilament::Tpu85A,
            clamped_target,
        )?;
        println!(
            "Inverse lookup (TPU 85A, {:<18}): E_axial={clamped_target:.3} MPa -> rho={rho:.4}",
            topology.as_str()
        );
    }

    // Benchmark query latency (< 1 us budget).
    let n_queries = 5_000usize;
    let t0 = Instant::now();
    let mut checksum = 0.0_f64;
    for i in 0..n_queries {
        let rho = 0.15 + 0.45 * ((i % 100) as f64 / 99.0);
        let props = table.query(RveTopology::Gyroid, rho, TpuFilament::Tpu85A)?;
        checksum += props.e_axial;
    }
    let ns_per_query = t0.elapsed().as_nanos() as f64 / n_queries as f64;
    println!("\nQuery benchmark: {n_queries} queries at {ns_per_query:.1} ns/query (checksum={checksum:.1})");

    Ok(())
}

fn main() {
    if let Err(err) = run() {
        eprintln!("tpu_rve_lookup error: {err}");
        std::process::exit(1);
    }
}
