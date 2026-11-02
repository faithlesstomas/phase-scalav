//! FFI bindings to libinhomog's Omega_D_precalc.

unsafe extern "C" {
    pub fn Omega_D_precalc(
        scal_av_n_gridsize1: *const i64,
        scal_av_n_gridsize2: *const i64,
        scal_av_n_gridsize3: *const i64,
        i_inv: *const *const f64,
        ii_inv: *const *const f64,
        iii_inv: *const *const f64,
        ad_norm: *const *const f64,
        n_t_inhomog: *const i64,
        a_flrw_init: *const f64,
        h1bg: *const f64,
        t_rza: *const *mut f64,
        a_d_rza: *const *mut f64,
    );
}

#[derive(Debug, Clone)]
pub struct VqzaResult {
    pub t_gyr: Vec<f64>,
    pub a_d_rza: Vec<f64>,
}

/// Run VQZA integration using libinhomog for a set of domain invariants.
pub fn run_vqza(
    n_domains_1d: usize,
    i_inv: &[f64],
    ii_inv: &[f64],
    iii_inv: &[f64],
    a_init: f64,
    h1bg: f64,
    n_t: usize,
) -> VqzaResult {
    let n_subdom = n_domains_1d * n_domains_1d * n_domains_1d;
    assert_eq!(i_inv.len(), n_subdom, "i_inv length mismatch");
    assert_eq!(ii_inv.len(), n_subdom, "ii_inv length mismatch");
    assert_eq!(iii_inv.len(), n_subdom, "iii_inv length mismatch");

    let n_grid_i64 = n_domains_1d as i64;
    let n_t_i64 = n_t as i64;

    let ad_norm = vec![1.0_f64; n_subdom];
    let mut t_rza = vec![0.0_f64; n_t];
    let mut a_d_rza = vec![0.0_f64; n_t];

    let i_inv_ptr = i_inv.as_ptr();
    let ii_inv_ptr = ii_inv.as_ptr();
    let iii_inv_ptr = iii_inv.as_ptr();
    let ad_norm_ptr = ad_norm.as_ptr();
    let t_rza_ptr = t_rza.as_mut_ptr();
    let a_d_rza_ptr = a_d_rza.as_mut_ptr();

    unsafe {
        Omega_D_precalc(
            &n_grid_i64,
            &n_grid_i64,
            &n_grid_i64,
            &i_inv_ptr,
            &ii_inv_ptr,
            &iii_inv_ptr,
            &ad_norm_ptr,
            &n_t_i64,
            &a_init,
            &h1bg,
            &t_rza_ptr,
            &a_d_rza_ptr,
        );
    }

    VqzaResult {
        t_gyr: t_rza,
        a_d_rza,
    }
}

/// Run VQZA integration for an arbitrary list of domains (e.g. morphological basins or biscale partition).
pub fn run_vqza_arbitrary(
    i_inv: &[f64],
    ii_inv: &[f64],
    iii_inv: &[f64],
    a_init: f64,
    h1bg: f64,
    n_t: usize,
) -> VqzaResult {
    let n_subdom = i_inv.len();
    assert_eq!(ii_inv.len(), n_subdom, "ii_inv length mismatch");
    assert_eq!(iii_inv.len(), n_subdom, "iii_inv length mismatch");

    let n1 = n_subdom as i64;
    let n2 = 1i64;
    let n3 = 1i64;
    let n_t_i64 = n_t as i64;

    let ad_norm = vec![1.0_f64; n_subdom];
    let mut t_rza = vec![0.0_f64; n_t];
    let mut a_d_rza = vec![0.0_f64; n_t];

    let i_inv_ptr = i_inv.as_ptr();
    let ii_inv_ptr = ii_inv.as_ptr();
    let iii_inv_ptr = iii_inv.as_ptr();
    let ad_norm_ptr = ad_norm.as_ptr();
    let t_rza_ptr = t_rza.as_mut_ptr();
    let a_d_rza_ptr = a_d_rza.as_mut_ptr();

    unsafe {
        Omega_D_precalc(
            &n1,
            &n2,
            &n3,
            &i_inv_ptr,
            &ii_inv_ptr,
            &iii_inv_ptr,
            &ad_norm_ptr,
            &n_t_i64,
            &a_init,
            &h1bg,
            &t_rza_ptr,
            &a_d_rza_ptr,
        );
    }

    VqzaResult {
        t_gyr: t_rza,
        a_d_rza,
    }
}
