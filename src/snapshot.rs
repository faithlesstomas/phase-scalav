//! HDF5 Phase-Space Snapshot & Checkpoint/Restart Engine for `phase-scalav`.
//!
//! Exports full 6D Lagrangian phase-space sheet state (`positions_mpc`, `canonical_velocities`,
//! `peculiar_velocities_kms`, `forces`), 3D Eulerian and Lagrangian mesh fields
//! (`density_contrast_delta`, `gravitational_potential_phi`, `eulerian_velocity_field_kms`,
//! `lagrangian_expansion_scalar_i`, `lagrangian_backreaction_q`, `watershed_basin_id`),
//! and multi-scale BOB26 / cubic domain cosmological trackers (`DomainTracker`) into standard
//! HDF5 files (`.h5`).
//!
//! Also supports atomic checkpointing (`{tag}_checkpoint_latest.h5`) and exact bit-for-bit
//! simulation restart (`--restart <snapshot.h5>`) for both `--hybrid` and `--tetpm` pipelines.

use std::ffi::{c_char, c_int, c_uint, c_void, CString};
use std::fs;
use std::path::Path;

use rayon::prelude::*;

use crate::apsd::ApsdConfig;
use crate::boundary::LagrangianBoundaryMesh;
use crate::curvature::{CurvatureCouplingTier, HamiltonianSlicing};
use crate::deposit::kuhn_tet_vertices_by_cell;
use crate::hybrid::{DomainTracker, HybridStepRecord, SubdomainRaychaudhuri};
use crate::integrator::{CosmologyMode, TetPmSimulation};
use crate::kuhn::eval_tetrahedron_fluxes;
use crate::vqza_native::KMS_PER_MPCGYR;

type HidT = i64;
type HsizeT = u64;
type HerrT = c_int;

const H5F_ACC_RDONLY: c_uint = 0;
const H5F_ACC_TRUNC: c_uint = 2;
const H5S_SCALAR: c_int = 0;
const H5S_ALL: HidT = 0;
const H5P_DEFAULT: HidT = 0;

unsafe extern "C" {
    fn H5open() -> HerrT;
    fn H5Fcreate(filename: *const c_char, flags: c_uint, fcpl_id: HidT, fapl_id: HidT) -> HidT;
    fn H5Fopen(filename: *const c_char, flags: c_uint, fapl_id: HidT) -> HidT;
    fn H5Fclose(file_id: HidT) -> HerrT;

    fn H5Gcreate2(
        loc_id: HidT,
        name: *const c_char,
        lcpl_id: HidT,
        gcpl_id: HidT,
        gapl_id: HidT,
    ) -> HidT;
    fn H5Gopen2(loc_id: HidT, name: *const c_char, gapl_id: HidT) -> HidT;
    fn H5Gclose(group_id: HidT) -> HerrT;
    fn H5Lexists(loc_id: HidT, name: *const c_char, lapl_id: HidT) -> c_int;

    fn H5Screate(class: c_int) -> HidT;
    fn H5Screate_simple(rank: c_int, dims: *const HsizeT, maxdims: *const HsizeT) -> HidT;
    fn H5Sget_simple_extent_dims(space_id: HidT, dims: *mut HsizeT, maxdims: *mut HsizeT) -> c_int;
    fn H5Sclose(space_id: HidT) -> HerrT;

    fn H5Dcreate2(
        loc_id: HidT,
        name: *const c_char,
        type_id: HidT,
        space_id: HidT,
        lcpl_id: HidT,
        dcpl_id: HidT,
        dapl_id: HidT,
    ) -> HidT;
    fn H5Dopen2(loc_id: HidT, name: *const c_char, dapl_id: HidT) -> HidT;
    fn H5Dget_space(dset_id: HidT) -> HidT;
    fn H5Dwrite(
        dset_id: HidT,
        mem_type_id: HidT,
        mem_space_id: HidT,
        file_space_id: HidT,
        xfer_plist_id: HidT,
        buf: *const c_void,
    ) -> HerrT;
    fn H5Dread(
        dset_id: HidT,
        mem_type_id: HidT,
        mem_space_id: HidT,
        file_space_id: HidT,
        xfer_plist_id: HidT,
        buf: *mut c_void,
    ) -> HerrT;
    fn H5Dclose(dset_id: HidT) -> HerrT;

    fn H5Acreate2(
        loc_id: HidT,
        attr_name: *const c_char,
        type_id: HidT,
        space_id: HidT,
        acpl_id: HidT,
        aapl_id: HidT,
    ) -> HidT;
    fn H5Aopen(loc_id: HidT, attr_name: *const c_char, aapl_id: HidT) -> HidT;
    fn H5Awrite(attr_id: HidT, type_id: HidT, buf: *const c_void) -> HerrT;
    fn H5Aread(attr_id: HidT, type_id: HidT, buf: *mut c_void) -> HerrT;
    fn H5Aclose(attr_id: HidT) -> HerrT;

    static H5T_IEEE_F64LE_g: HidT;
    static H5T_IEEE_F32LE_g: HidT;
    static H5T_STD_I64LE_g: HidT;
    static H5T_STD_U64LE_g: HidT;
    static H5T_STD_U32LE_g: HidT;
    static H5T_STD_U8LE_g: HidT;
    static H5T_NATIVE_DOUBLE_g: HidT;
    static H5T_NATIVE_FLOAT_g: HidT;
    static H5T_NATIVE_INT64_g: HidT;
    static H5T_NATIVE_UINT64_g: HidT;
    static H5T_NATIVE_UINT32_g: HidT;
    static H5T_NATIVE_UINT8_g: HidT;
}

/// Safe RAII wrapper for an HDF5 file handle.
pub struct Hdf5File {
    id: HidT,
}

impl Drop for Hdf5File {
    fn drop(&mut self) {
        if self.id >= 0 {
            unsafe {
                H5Fclose(self.id);
            }
        }
    }
}

/// Safe RAII wrapper for an HDF5 group handle.
pub struct Hdf5Group {
    id: HidT,
}

impl Drop for Hdf5Group {
    fn drop(&mut self) {
        if self.id >= 0 {
            unsafe {
                H5Gclose(self.id);
            }
        }
    }
}

impl Hdf5File {
    pub fn create(path: &Path) -> Result<Self, String> {
        unsafe {
            H5open();
            let c_path = CString::new(path.to_string_lossy().as_bytes())
                .map_err(|e| format!("Invalid path string: {}", e))?;
            let id = H5Fcreate(c_path.as_ptr(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
            if id < 0 {
                return Err(format!("Failed to create HDF5 file {:?}", path));
            }
            Ok(Self { id })
        }
    }

    pub fn open_read(path: &Path) -> Result<Self, String> {
        unsafe {
            H5open();
            let c_path = CString::new(path.to_string_lossy().as_bytes())
                .map_err(|e| format!("Invalid path string: {}", e))?;
            let id = H5Fopen(c_path.as_ptr(), H5F_ACC_RDONLY, H5P_DEFAULT);
            if id < 0 {
                return Err(format!("Failed to open HDF5 file {:?} for reading", path));
            }
            Ok(Self { id })
        }
    }

    pub fn create_group(&self, name: &str) -> Result<Hdf5Group, String> {
        create_group_at(self.id, name)
    }

    pub fn open_group(&self, name: &str) -> Result<Hdf5Group, String> {
        open_group_at(self.id, name)
    }

    pub fn link_exists(&self, name: &str) -> bool {
        link_exists_at(self.id, name)
    }
}

impl Hdf5Group {
    pub fn create_group(&self, name: &str) -> Result<Hdf5Group, String> {
        create_group_at(self.id, name)
    }

    pub fn open_group(&self, name: &str) -> Result<Hdf5Group, String> {
        open_group_at(self.id, name)
    }

    pub fn link_exists(&self, name: &str) -> bool {
        link_exists_at(self.id, name)
    }
}

fn create_group_at(loc_id: HidT, name: &str) -> Result<Hdf5Group, String> {
    unsafe {
        let c_name = CString::new(name).map_err(|e| e.to_string())?;
        let id = H5Gcreate2(loc_id, c_name.as_ptr(), H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        if id < 0 {
            return Err(format!("Failed to create HDF5 group '{}'", name));
        }
        Ok(Hdf5Group { id })
    }
}

fn open_group_at(loc_id: HidT, name: &str) -> Result<Hdf5Group, String> {
    unsafe {
        let c_name = CString::new(name).map_err(|e| e.to_string())?;
        let id = H5Gopen2(loc_id, c_name.as_ptr(), H5P_DEFAULT);
        if id < 0 {
            return Err(format!("Failed to open HDF5 group '{}'", name));
        }
        Ok(Hdf5Group { id })
    }
}

fn link_exists_at(loc_id: HidT, name: &str) -> bool {
    unsafe {
        if let Ok(c_name) = CString::new(name) {
            H5Lexists(loc_id, c_name.as_ptr(), H5P_DEFAULT) > 0
        } else {
            false
        }
    }
}

fn write_attr_f64(loc_id: HidT, name: &str, val: f64) -> Result<(), String> {
    unsafe {
        let c_name = CString::new(name).map_err(|e| e.to_string())?;
        let space = H5Screate(H5S_SCALAR);
        let attr = H5Acreate2(
            loc_id,
            c_name.as_ptr(),
            H5T_IEEE_F64LE_g,
            space,
            H5P_DEFAULT,
            H5P_DEFAULT,
        );
        if attr < 0 {
            H5Sclose(space);
            return Err(format!("Failed to create f64 attribute '{}'", name));
        }
        let status = H5Awrite(attr, H5T_NATIVE_DOUBLE_g, &val as *const f64 as *const c_void);
        H5Aclose(attr);
        H5Sclose(space);
        if status < 0 {
            return Err(format!("Failed to write f64 attribute '{}'", name));
        }
        Ok(())
    }
}

fn read_attr_f64(loc_id: HidT, name: &str) -> Result<f64, String> {
    unsafe {
        let c_name = CString::new(name).map_err(|e| e.to_string())?;
        let attr = H5Aopen(loc_id, c_name.as_ptr(), H5P_DEFAULT);
        if attr < 0 {
            return Err(format!("Failed to open f64 attribute '{}'", name));
        }
        let mut val = 0.0_f64;
        let status = H5Aread(attr, H5T_NATIVE_DOUBLE_g, &mut val as *mut f64 as *mut c_void);
        H5Aclose(attr);
        if status < 0 {
            return Err(format!("Failed to read f64 attribute '{}'", name));
        }
        Ok(val)
    }
}

fn write_attr_u64(loc_id: HidT, name: &str, val: u64) -> Result<(), String> {
    unsafe {
        let c_name = CString::new(name).map_err(|e| e.to_string())?;
        let space = H5Screate(H5S_SCALAR);
        let attr = H5Acreate2(
            loc_id,
            c_name.as_ptr(),
            H5T_STD_U64LE_g,
            space,
            H5P_DEFAULT,
            H5P_DEFAULT,
        );
        if attr < 0 {
            H5Sclose(space);
            return Err(format!("Failed to create u64 attribute '{}'", name));
        }
        let status = H5Awrite(attr, H5T_NATIVE_UINT64_g, &val as *const u64 as *const c_void);
        H5Aclose(attr);
        H5Sclose(space);
        if status < 0 {
            return Err(format!("Failed to write u64 attribute '{}'", name));
        }
        Ok(())
    }
}

fn read_attr_u64(loc_id: HidT, name: &str) -> Result<u64, String> {
    unsafe {
        let c_name = CString::new(name).map_err(|e| e.to_string())?;
        let attr = H5Aopen(loc_id, c_name.as_ptr(), H5P_DEFAULT);
        if attr < 0 {
            return Err(format!("Failed to open u64 attribute '{}'", name));
        }
        let mut val = 0_u64;
        let status = H5Aread(attr, H5T_NATIVE_UINT64_g, &mut val as *mut u64 as *mut c_void);
        H5Aclose(attr);
        if status < 0 {
            return Err(format!("Failed to read u64 attribute '{}'", name));
        }
        Ok(val)
    }
}

fn write_attr_i64(loc_id: HidT, name: &str, val: i64) -> Result<(), String> {
    unsafe {
        let c_name = CString::new(name).map_err(|e| e.to_string())?;
        let space = H5Screate(H5S_SCALAR);
        let attr = H5Acreate2(
            loc_id,
            c_name.as_ptr(),
            H5T_STD_I64LE_g,
            space,
            H5P_DEFAULT,
            H5P_DEFAULT,
        );
        if attr < 0 {
            H5Sclose(space);
            return Err(format!("Failed to create i64 attribute '{}'", name));
        }
        let status = H5Awrite(attr, H5T_NATIVE_INT64_g, &val as *const i64 as *const c_void);
        H5Aclose(attr);
        H5Sclose(space);
        if status < 0 {
            return Err(format!("Failed to write i64 attribute '{}'", name));
        }
        Ok(())
    }
}

fn read_attr_i64(loc_id: HidT, name: &str) -> Result<i64, String> {
    unsafe {
        let c_name = CString::new(name).map_err(|e| e.to_string())?;
        let attr = H5Aopen(loc_id, c_name.as_ptr(), H5P_DEFAULT);
        if attr < 0 {
            return Err(format!("Failed to open i64 attribute '{}'", name));
        }
        let mut val = 0_i64;
        let status = H5Aread(attr, H5T_NATIVE_INT64_g, &mut val as *mut i64 as *mut c_void);
        H5Aclose(attr);
        if status < 0 {
            return Err(format!("Failed to read i64 attribute '{}'", name));
        }
        Ok(val)
    }
}

fn write_dataset_f64(loc_id: HidT, name: &str, dims: &[u64], data: &[f64]) -> Result<(), String> {
    let expected_len: u64 = dims.iter().product();
    if expected_len as usize != data.len() {
        return Err(format!(
            "Dataset '{}' dimension mismatch: dims {:?} vs len {}",
            name,
            dims,
            data.len()
        ));
    }
    unsafe {
        let c_name = CString::new(name).map_err(|e| e.to_string())?;
        let space = H5Screate_simple(dims.len() as c_int, dims.as_ptr(), std::ptr::null());
        let dset = H5Dcreate2(
            loc_id,
            c_name.as_ptr(),
            H5T_IEEE_F64LE_g,
            space,
            H5P_DEFAULT,
            H5P_DEFAULT,
            H5P_DEFAULT,
        );
        if dset < 0 {
            H5Sclose(space);
            return Err(format!("Failed to create f64 dataset '{}'", name));
        }
        let status = H5Dwrite(
            dset,
            H5T_NATIVE_DOUBLE_g,
            H5S_ALL,
            H5S_ALL,
            H5P_DEFAULT,
            data.as_ptr() as *const c_void,
        );
        H5Dclose(dset);
        H5Sclose(space);
        if status < 0 {
            return Err(format!("Failed to write f64 dataset '{}'", name));
        }
        Ok(())
    }
}

fn write_dataset_f32(loc_id: HidT, name: &str, dims: &[u64], data: &[f32]) -> Result<(), String> {
    unsafe {
        let c_name = CString::new(name).map_err(|e| e.to_string())?;
        let space = H5Screate_simple(dims.len() as c_int, dims.as_ptr(), std::ptr::null());
        let dset = H5Dcreate2(
            loc_id,
            c_name.as_ptr(),
            H5T_IEEE_F32LE_g,
            space,
            H5P_DEFAULT,
            H5P_DEFAULT,
            H5P_DEFAULT,
        );
        if dset < 0 {
            H5Sclose(space);
            return Err(format!("Failed to create f32 dataset '{}'", name));
        }
        let status = H5Dwrite(
            dset,
            H5T_NATIVE_FLOAT_g,
            H5S_ALL,
            H5S_ALL,
            H5P_DEFAULT,
            data.as_ptr() as *const c_void,
        );
        H5Dclose(dset);
        H5Sclose(space);
        if status < 0 {
            return Err(format!("Failed to write f32 dataset '{}'", name));
        }
        Ok(())
    }
}

fn read_dataset_f64(loc_id: HidT, name: &str) -> Result<Vec<f64>, String> {
    unsafe {
        let c_name = CString::new(name).map_err(|e| e.to_string())?;
        let dset = H5Dopen2(loc_id, c_name.as_ptr(), H5P_DEFAULT);
        if dset < 0 {
            return Err(format!("Failed to open f64 dataset '{}'", name));
        }
        let space = H5Dget_space(dset);
        let rank = H5Sget_simple_extent_dims(space, std::ptr::null_mut(), std::ptr::null_mut());
        if rank < 0 {
            H5Sclose(space);
            H5Dclose(dset);
            return Err(format!("Failed to get rank for dataset '{}'", name));
        }
        let mut dims = vec![0_u64; rank as usize];
        H5Sget_simple_extent_dims(space, dims.as_mut_ptr(), std::ptr::null_mut());
        let total_len: usize = dims.iter().product::<u64>() as usize;
        let mut buf = vec![0.0_f64; total_len];
        let status = H5Dread(
            dset,
            H5T_NATIVE_DOUBLE_g,
            H5S_ALL,
            H5S_ALL,
            H5P_DEFAULT,
            buf.as_mut_ptr() as *mut c_void,
        );
        H5Sclose(space);
        H5Dclose(dset);
        if status < 0 {
            return Err(format!("Failed to read f64 dataset '{}'", name));
        }
        Ok(buf)
    }
}

fn write_dataset_u64(loc_id: HidT, name: &str, dims: &[u64], data: &[u64]) -> Result<(), String> {
    unsafe {
        let c_name = CString::new(name).map_err(|e| e.to_string())?;
        let space = H5Screate_simple(dims.len() as c_int, dims.as_ptr(), std::ptr::null());
        let dset = H5Dcreate2(
            loc_id,
            c_name.as_ptr(),
            H5T_STD_U64LE_g,
            space,
            H5P_DEFAULT,
            H5P_DEFAULT,
            H5P_DEFAULT,
        );
        if dset < 0 {
            H5Sclose(space);
            return Err(format!("Failed to create u64 dataset '{}'", name));
        }
        let status = H5Dwrite(
            dset,
            H5T_NATIVE_UINT64_g,
            H5S_ALL,
            H5S_ALL,
            H5P_DEFAULT,
            data.as_ptr() as *const c_void,
        );
        H5Dclose(dset);
        H5Sclose(space);
        if status < 0 {
            return Err(format!("Failed to write u64 dataset '{}'", name));
        }
        Ok(())
    }
}

fn read_dataset_u64(loc_id: HidT, name: &str) -> Result<Vec<u64>, String> {
    unsafe {
        let c_name = CString::new(name).map_err(|e| e.to_string())?;
        let dset = H5Dopen2(loc_id, c_name.as_ptr(), H5P_DEFAULT);
        if dset < 0 {
            return Err(format!("Failed to open u64 dataset '{}'", name));
        }
        let space = H5Dget_space(dset);
        let rank = H5Sget_simple_extent_dims(space, std::ptr::null_mut(), std::ptr::null_mut());
        let mut dims = vec![0_u64; rank as usize];
        H5Sget_simple_extent_dims(space, dims.as_mut_ptr(), std::ptr::null_mut());
        let total_len: usize = dims.iter().product::<u64>() as usize;
        let mut buf = vec![0_u64; total_len];
        let status = H5Dread(
            dset,
            H5T_NATIVE_UINT64_g,
            H5S_ALL,
            H5S_ALL,
            H5P_DEFAULT,
            buf.as_mut_ptr() as *mut c_void,
        );
        H5Sclose(space);
        H5Dclose(dset);
        if status < 0 {
            return Err(format!("Failed to read u64 dataset '{}'", name));
        }
        Ok(buf)
    }
}

fn write_dataset_u32(loc_id: HidT, name: &str, dims: &[u64], data: &[u32]) -> Result<(), String> {
    unsafe {
        let c_name = CString::new(name).map_err(|e| e.to_string())?;
        let space = H5Screate_simple(dims.len() as c_int, dims.as_ptr(), std::ptr::null());
        let dset = H5Dcreate2(
            loc_id,
            c_name.as_ptr(),
            H5T_STD_U32LE_g,
            space,
            H5P_DEFAULT,
            H5P_DEFAULT,
            H5P_DEFAULT,
        );
        if dset < 0 {
            H5Sclose(space);
            return Err(format!("Failed to create u32 dataset '{}'", name));
        }
        let status = H5Dwrite(
            dset,
            H5T_NATIVE_UINT32_g,
            H5S_ALL,
            H5S_ALL,
            H5P_DEFAULT,
            data.as_ptr() as *const c_void,
        );
        H5Dclose(dset);
        H5Sclose(space);
        if status < 0 {
            return Err(format!("Failed to write u32 dataset '{}'", name));
        }
        Ok(())
    }
}

#[allow(dead_code)]
fn read_dataset_u32(loc_id: HidT, name: &str) -> Result<Vec<u32>, String> {
    unsafe {
        let c_name = CString::new(name).map_err(|e| e.to_string())?;
        let dset = H5Dopen2(loc_id, c_name.as_ptr(), H5P_DEFAULT);
        if dset < 0 {
            return Err(format!("Failed to open u32 dataset '{}'", name));
        }
        let space = H5Dget_space(dset);
        let rank = H5Sget_simple_extent_dims(space, std::ptr::null_mut(), std::ptr::null_mut());
        let mut dims = vec![0_u64; rank as usize];
        H5Sget_simple_extent_dims(space, dims.as_mut_ptr(), std::ptr::null_mut());
        let total_len: usize = dims.iter().product::<u64>() as usize;
        let mut buf = vec![0_u32; total_len];
        let status = H5Dread(
            dset,
            H5T_NATIVE_UINT32_g,
            H5S_ALL,
            H5S_ALL,
            H5P_DEFAULT,
            buf.as_mut_ptr() as *mut c_void,
        );
        H5Sclose(space);
        H5Dclose(dset);
        if status < 0 {
            return Err(format!("Failed to read u32 dataset '{}'", name));
        }
        Ok(buf)
    }
}

fn write_dataset_u8(loc_id: HidT, name: &str, dims: &[u64], data: &[u8]) -> Result<(), String> {
    unsafe {
        let c_name = CString::new(name).map_err(|e| e.to_string())?;
        let space = H5Screate_simple(dims.len() as c_int, dims.as_ptr(), std::ptr::null());
        let dset = H5Dcreate2(
            loc_id,
            c_name.as_ptr(),
            H5T_STD_U8LE_g,
            space,
            H5P_DEFAULT,
            H5P_DEFAULT,
            H5P_DEFAULT,
        );
        if dset < 0 {
            H5Sclose(space);
            return Err(format!("Failed to create u8 dataset '{}'", name));
        }
        let status = H5Dwrite(
            dset,
            H5T_NATIVE_UINT8_g,
            H5S_ALL,
            H5S_ALL,
            H5P_DEFAULT,
            data.as_ptr() as *const c_void,
        );
        H5Dclose(dset);
        H5Sclose(space);
        if status < 0 {
            return Err(format!("Failed to write u8 dataset '{}'", name));
        }
        Ok(())
    }
}

fn read_dataset_u8(loc_id: HidT, name: &str) -> Result<Vec<u8>, String> {
    unsafe {
        let c_name = CString::new(name).map_err(|e| e.to_string())?;
        let dset = H5Dopen2(loc_id, c_name.as_ptr(), H5P_DEFAULT);
        if dset < 0 {
            return Err(format!("Failed to open u8 dataset '{}'", name));
        }
        let space = H5Dget_space(dset);
        let rank = H5Sget_simple_extent_dims(space, std::ptr::null_mut(), std::ptr::null_mut());
        let mut dims = vec![0_u64; rank as usize];
        H5Sget_simple_extent_dims(space, dims.as_mut_ptr(), std::ptr::null_mut());
        let total_len: usize = dims.iter().product::<u64>() as usize;
        let mut buf = vec![0_u8; total_len];
        let status = H5Dread(
            dset,
            H5T_NATIVE_UINT8_g,
            H5S_ALL,
            H5S_ALL,
            H5P_DEFAULT,
            buf.as_mut_ptr() as *mut c_void,
        );
        H5Sclose(space);
        H5Dclose(dset);
        if status < 0 {
            return Err(format!("Failed to read u8 dataset '{}'", name));
        }
        Ok(buf)
    }
}

/// Cell-level Lagrangian invariants and caustic counts for analysis snapshots.
struct SnapshotInvariantFields {
    cell_i: Vec<f64>,
    cell_ii: Vec<f64>,
    cell_iii: Vec<f64>,
    cell_jacobian_j: Vec<f64>,
    cell_inv_tets: Vec<u8>,
}

/// Computes 3D cell-level invariants `I(q)` [Gyr^-1], `II(q)` [Gyr^-2], `III(q)` [Gyr^-3],
/// signed volume Jacobian `J = V_E / V_L`, and inverted tetrahedron count (`0..6`) using
/// division-free signed cofactor fluxes (without `vol.abs()`).
fn compute_snapshot_invariant_fields(sim: &TetPmSimulation) -> SnapshotInvariantFields {
    let n = sim.n_grid;
    let n_cells = n * n * n;
    let inv_box = 1.0 / sim.box_size;
    let cell_vol_lag = (sim.box_size / (n as f64)).powi(3);
    let inv_cell_vol_lag = 1.0 / cell_vol_lag.max(1e-30);
    let inv_a = 1.0 / sim.a_d.max(1e-8);
    let inv_a2 = inv_a * inv_a;
    let inv_a4 = inv_a2 * inv_a2;
    let inv_a6 = inv_a4 * inv_a2;

    let mut cell_i = vec![0.0_f64; n_cells];
    let mut cell_ii = vec![0.0_f64; n_cells];
    let mut cell_iii = vec![0.0_f64; n_cells];
    let mut cell_jacobian_j = vec![0.0_f64; n_cells];
    let mut cell_inv_tets = vec![0_u8; n_cells];

    let coord_vel = sim.coordinate_velocities_supercomoving();
    let vel_slice: &[[f64; 3]] = &coord_vel;

    cell_i
        .par_iter_mut()
        .zip(&mut cell_ii)
        .zip(&mut cell_iii)
        .zip(&mut cell_jacobian_j)
        .zip(&mut cell_inv_tets)
        .enumerate()
        .for_each(|(c_idx, ((((ci_out, cii_out), ciii_out), j_out), inv_out))| {
            let base_tet = 6 * c_idx;
            let mut v_signed_sum = 0.0_f64;
            let mut f_i_sum = 0.0_f64;
            let mut f_ii_sum = 0.0_f64;
            let mut f_iii_sum = 0.0_f64;
            let mut inv_cnt = 0_u8;

            for sub in 0..6 {
                let v = if sim.tets.is_empty() {
                    kuhn_tet_vertices_by_cell(sim.n_grid, c_idx, sub)
                } else {
                    sim.tets[base_tet + sub].v
                };
                let p_arr = [
                    sim.pos[v[0]],
                    sim.pos[v[1]],
                    sim.pos[v[2]],
                    sim.pos[v[3]],
                ];
                let v_arr = [
                    vel_slice[v[0]],
                    vel_slice[v[1]],
                    vel_slice[v[2]],
                    vel_slice[v[3]],
                ];
                let (vol_signed, flux_i, flux_ii, flux_iii) =
                    eval_tetrahedron_fluxes(&p_arr, &v_arr, sim.box_size, inv_box);
                if vol_signed < 0.0 {
                    inv_cnt += 1;
                }
                v_signed_sum += vol_signed;
                f_i_sum += flux_i;
                f_ii_sum += flux_ii;
                f_iii_sum += flux_iii;
            }
            if v_signed_sum.abs() > 1e-12 * cell_vol_lag {
                let inv_v = 1.0 / v_signed_sum;
                *ci_out = (f_i_sum * inv_v) * inv_a2;
                *cii_out = (f_ii_sum * inv_v) * inv_a4;
                *ciii_out = (f_iii_sum * inv_v) * inv_a6;
            }
            *j_out = v_signed_sum * inv_cell_vol_lag;
            *inv_out = inv_cnt;
        });

    SnapshotInvariantFields {
        cell_i,
        cell_ii,
        cell_iii,
        cell_jacobian_j,
        cell_inv_tets,
    }
}

/// Computes the 3D Eulerian CIC velocity field `[N, N, N, 3]` [km/s] separately so
/// invariant arrays can be dropped before allocating velocity buffers.
fn compute_snapshot_eulerian_velocity(sim: &TetPmSimulation) -> Vec<f64> {
    let n = sim.n_grid;
    let n_cells = n * n * n;
    let inv_a = 1.0 / sim.a_d.max(1e-8);
    let mut v_euler_sum = vec![0.0_f64; n_cells * 3];
    let mut w_euler_sum = vec![0.0_f64; n_cells];
    let dx = sim.box_size / (n as f64);
    let inv_dx = 1.0 / dx;
    let v_kms_scale = inv_a * KMS_PER_MPCGYR;

    let coord_vel = sim.coordinate_velocities_supercomoving();
    for (p, u) in sim.pos.iter().zip(coord_vel.iter()) {
        let gx = p[0].rem_euclid(sim.box_size) * inv_dx;
        let gy = p[1].rem_euclid(sim.box_size) * inv_dx;
        let gz = p[2].rem_euclid(sim.box_size) * inv_dx;

        let i0 = (gx.floor() as usize) % n;
        let j0 = (gy.floor() as usize) % n;
        let k0 = (gz.floor() as usize) % n;
        let i1 = (i0 + 1) % n;
        let j1 = (j0 + 1) % n;
        let k1 = (k0 + 1) % n;

        let fx = gx - gx.floor();
        let fy = gy - gy.floor();
        let fz = gz - gz.floor();

        let vx = u[0] * v_kms_scale;
        let vy = u[1] * v_kms_scale;
        let vz = u[2] * v_kms_scale;

        for &(ix, wx) in &[(i0, 1.0 - fx), (i1, fx)] {
            for &(jy, wy) in &[(j0, 1.0 - fy), (j1, fy)] {
                for &(kz, wz) in &[(k0, 1.0 - fz), (k1, fz)] {
                    let w = wx * wy * wz;
                    let idx = (ix * n + jy) * n + kz;
                    w_euler_sum[idx] += w;
                    v_euler_sum[3 * idx] += w * vx;
                    v_euler_sum[3 * idx + 1] += w * vy;
                    v_euler_sum[3 * idx + 2] += w * vz;
                }
            }
        }
    }

    v_euler_sum
        .par_chunks_exact_mut(3)
        .zip(&w_euler_sum)
        .for_each(|(v, &w)| {
            if w > 1e-12 {
                let inv_w = 1.0 / w;
                v[0] *= inv_w;
                v[1] *= inv_w;
                v[2] *= inv_w;
            }
        });

    v_euler_sum
}

fn write_tracker_to_group(grp: &Hdf5Group, tracker: &DomainTracker) -> Result<(), String> {
    write_attr_u64(grp.id, "d_size", tracker.d_size as u64)?;
    write_attr_f64(grp.id, "initial_f_void", tracker.initial_f_void)?;
    write_attr_f64(grp.id, "l_eff_weighted_mpch", tracker.l_eff_weighted_mpch)?;
    write_attr_f64(grp.id, "a_d_curr", tracker.a_d_curr)?;
    write_attr_f64(grp.id, "h_d_prev_inv_gyr", tracker.h_d_prev_inv_gyr)?;
    write_attr_f64(grp.id, "prev_t_gyr", tracker.prev_t_gyr)?;
    write_attr_u64(
        grp.id,
        "total_hierarchical_merges",
        tracker.total_hierarchical_merges as u64,
    )?;

    let nb = tracker.min_vol_halo.len() as u64;
    write_attr_u64(grp.id, "n_basins", nb)?;
    if tracker.total_hierarchical_merges > 0 && !tracker.boundary_mesh.vertex_basin_id.is_empty() {
        let vbid_u64: Vec<u64> = tracker
            .boundary_mesh
            .vertex_basin_id
            .iter()
            .map(|&b| b as u64)
            .collect();
        write_dataset_u64(grp.id, "vertex_basin_id", &[vbid_u64.len() as u64], &vbid_u64)?;
    }
    write_dataset_f64(grp.id, "basin_a", &[nb], &tracker.a_sub)?;
    write_dataset_f64(grp.id, "basin_adot", &[nb], &tracker.adot_sub)?;
    write_dataset_f64(grp.id, "basin_addot", &[nb], &tracker.addot_sub)?;
    write_dataset_f64(grp.id, "basin_h_kmsmpc", &[nb], &tracker.h_sub_kmsmpc)?;
    write_dataset_f64(grp.id, "basin_q_gyr2", &[nb], &tracker.q_sub_gyr2)?;
    write_dataset_f64(grp.id, "basin_r_curv_gyr2", &[nb], &tracker.r_curv_sub_gyr2)?;
    write_dataset_f64(grp.id, "basin_omega_r", &[nb], &tracker.omega_r_sub)?;
    write_dataset_f64(grp.id, "basin_rho_ratio", &[nb], &tracker.rho_ratio_sub)?;
    write_dataset_f64(grp.id, "basin_l_eff_mpch", &[nb], &tracker.l_eff_sub_mpch)?;

    write_dataset_f64(grp.id, "min_vol_halo", &[nb], &tracker.min_vol_halo)?;
    let vir_u8: Vec<u8> = tracker
        .is_virialised
        .iter()
        .map(|&b| if b { 1 } else { 0 })
        .collect();
    write_dataset_u8(grp.id, "is_virialised", &[nb], &vir_u8)?;
    write_dataset_f64(
        grp.id,
        "w_lagrangian",
        &[nb],
        &tracker.boundary_mesh.w_lagrangian,
    )?;
    let void_u8: Vec<u8> = tracker
        .boundary_mesh
        .is_void
        .iter()
        .map(|&b| if b { 1 } else { 0 })
        .collect();
    write_dataset_u8(grp.id, "is_void", &[nb], &void_u8)?;

    let sub_will_collapse: Vec<u8> = tracker
        .subdomains
        .iter()
        .map(|s| if s.will_collapse { 1 } else { 0 })
        .collect();
    let sub_a_turn: Vec<f64> = tracker.subdomains.iter().map(|s| s.a_turn).collect();
    let sub_a_vir_base: Vec<f64> = tracker.subdomains.iter().map(|s| s.a_vir_base).collect();
    let sub_a_vir_safe: Vec<f64> = tracker.subdomains.iter().map(|s| s.a_vir_safe).collect();
    let sub_omega_vir: Vec<f64> = tracker.subdomains.iter().map(|s| s.omega_vir).collect();
    let sub_t_gate: Vec<f64> = tracker.subdomains.iter().map(|s| s.t_gate).collect();
    let sub_gate_w: Vec<f64> = tracker.subdomains.iter().map(|s| s.gate_w).collect();
    let sub_pi_trace_pec: Vec<f64> = tracker.subdomains.iter().map(|s| s.pi_trace_pec).collect();
    let sub_pi_aniso: Vec<f64> = tracker.subdomains.iter().map(|s| s.pi_aniso).collect();
    let sub_virial_ratio_2k_w: Vec<f64> = tracker
        .subdomains
        .iter()
        .map(|s| s.virial_ratio_2k_w)
        .collect();
    let sub_phi_well_depth: Vec<f64> = tracker
        .subdomains
        .iter()
        .map(|s| s.phi_well_depth)
        .collect();
    let sub_has_live_virial: Vec<u8> = tracker
        .subdomains
        .iter()
        .map(|s| if s.has_live_virial { 1 } else { 0 })
        .collect();

    write_dataset_u8(grp.id, "sub_will_collapse", &[nb], &sub_will_collapse)?;
    write_dataset_f64(grp.id, "sub_a_turn", &[nb], &sub_a_turn)?;
    write_dataset_f64(grp.id, "sub_a_vir_base", &[nb], &sub_a_vir_base)?;
    write_dataset_f64(grp.id, "sub_a_vir_safe", &[nb], &sub_a_vir_safe)?;
    write_dataset_f64(grp.id, "sub_omega_vir", &[nb], &sub_omega_vir)?;
    write_dataset_f64(grp.id, "sub_t_gate", &[nb], &sub_t_gate)?;
    write_dataset_f64(grp.id, "sub_gate_w", &[nb], &sub_gate_w)?;
    write_dataset_f64(grp.id, "sub_pi_trace_pec", &[nb], &sub_pi_trace_pec)?;
    write_dataset_f64(grp.id, "sub_pi_aniso", &[nb], &sub_pi_aniso)?;
    write_dataset_f64(grp.id, "sub_virial_ratio_2k_w", &[nb], &sub_virial_ratio_2k_w)?;
    write_dataset_f64(grp.id, "sub_phi_well_depth", &[nb], &sub_phi_well_depth)?;
    write_dataset_u8(grp.id, "sub_has_live_virial", &[nb], &sub_has_live_virial)?;

    let sub_inv_i: Vec<f64> = tracker.subdomains.iter().map(|s| s.inv_i).collect();
    let sub_inv_ii: Vec<f64> = tracker.subdomains.iter().map(|s| s.inv_ii).collect();
    let sub_inv_iii: Vec<f64> = tracker.subdomains.iter().map(|s| s.inv_iii).collect();
    let sub_a_const: Vec<f64> = tracker.subdomains.iter().map(|s| s.a_const).collect();
    let sub_l_eff_mpc: Vec<f64> = tracker.subdomains.iter().map(|s| s.l_eff_mpc).collect();
    let sub_t_turn: Vec<f64> = tracker.subdomains.iter().map(|s| s.t_turn).collect();
    let sub_t_coll_exact: Vec<f64> = tracker.subdomains.iter().map(|s| s.t_coll_exact).collect();
    let sub_xi_sc: Vec<f64> = tracker
        .subdomains
        .iter()
        .map(|s| s.xi_sc.unwrap_or(-1.0))
        .collect();
    let sub_caustic_folded: Vec<u8> = tracker
        .subdomains
        .iter()
        .map(|s| if s.caustic_folded { 1 } else { 0 })
        .collect();
    let sub_q_merge_mem: Vec<f64> = tracker.subdomains.iter().map(|s| s.q_merge_mem).collect();
    let sub_t_merge: Vec<f64> = tracker.subdomains.iter().map(|s| s.t_merge).collect();
    let sub_tau_merge_mem: Vec<f64> = tracker.subdomains.iter().map(|s| s.tau_merge_mem).collect();
    let sub_a_merge: Vec<f64> = tracker.subdomains.iter().map(|s| s.a_merge).collect();

    write_dataset_f64(grp.id, "sub_inv_i", &[nb], &sub_inv_i)?;
    write_dataset_f64(grp.id, "sub_inv_ii", &[nb], &sub_inv_ii)?;
    write_dataset_f64(grp.id, "sub_inv_iii", &[nb], &sub_inv_iii)?;
    write_dataset_f64(grp.id, "sub_a_const", &[nb], &sub_a_const)?;
    write_dataset_f64(grp.id, "sub_l_eff_mpc", &[nb], &sub_l_eff_mpc)?;
    write_dataset_f64(grp.id, "sub_t_turn", &[nb], &sub_t_turn)?;
    write_dataset_f64(grp.id, "sub_t_coll_exact", &[nb], &sub_t_coll_exact)?;
    write_dataset_f64(grp.id, "sub_xi_sc", &[nb], &sub_xi_sc)?;
    write_dataset_u8(grp.id, "sub_caustic_folded", &[nb], &sub_caustic_folded)?;
    write_dataset_f64(grp.id, "sub_q_merge_mem", &[nb], &sub_q_merge_mem)?;
    write_dataset_f64(grp.id, "sub_t_merge", &[nb], &sub_t_merge)?;
    write_dataset_f64(grp.id, "sub_tau_merge_mem", &[nb], &sub_tau_merge_mem)?;
    write_dataset_f64(grp.id, "sub_a_merge", &[nb], &sub_a_merge)?;

    let nh = tracker.history.len() as u64;
    if nh > 0 {
        let phase_u8: Vec<u8> = tracker
            .history
            .iter()
            .map(|r| if r.phase.starts_with("Phase1") { 1 } else { 2 })
            .collect();
        let steps: Vec<u64> = tracker.history.iter().map(|r| r.step as u64).collect();
        let t_gyr: Vec<f64> = tracker.history.iter().map(|r| r.t_gyr).collect();
        let z: Vec<f64> = tracker.history.iter().map(|r| r.z).collect();
        let a_eds: Vec<f64> = tracker.history.iter().map(|r| r.a_eds).collect();
        let a_box: Vec<f64> = tracker.history.iter().map(|r| r.a_box).collect();
        let a_eff: Vec<f64> = tracker.history.iter().map(|r| r.a_eff).collect();
        let h_eff: Vec<f64> = tracker.history.iter().map(|r| r.h_eff_kmsmpc).collect();
        let q_eff: Vec<f64> = tracker.history.iter().map(|r| r.q_eff).collect();
        let om_m: Vec<f64> = tracker.history.iter().map(|r| r.om_m_eff).collect();
        let om_r: Vec<f64> = tracker.history.iter().map(|r| r.om_r_eff).collect();
        let om_q: Vec<f64> = tracker.history.iter().map(|r| r.om_q_eff).collect();
        let f_void: Vec<f64> = tracker.history.iter().map(|r| r.f_void).collect();
        let sigma_h: Vec<f64> = tracker.history.iter().map(|r| r.sigma_h_kmsmpc).collect();
        let max_v: Vec<f64> = tracker.history.iter().map(|r| r.max_v_kms).collect();
        let apsd_ref: Vec<u64> = tracker
            .history
            .iter()
            .map(|r| r.apsd_refined_tets as u64)
            .collect();
        let apsd_sub: Vec<u64> = tracker
            .history
            .iter()
            .map(|r| r.apsd_sub_tets as u64)
            .collect();
        let inv_tets: Vec<u64> = tracker
            .history
            .iter()
            .map(|r| r.inverted_tets as u64)
            .collect();
        let a_void: Vec<f64> = tracker.history.iter().map(|r| r.a_void).collect();
        let h_void: Vec<f64> = tracker.history.iter().map(|r| r.h_void_kmsmpc).collect();
        let q_void: Vec<f64> = tracker.history.iter().map(|r| r.q_void_gyr2).collect();
        let om_r_void: Vec<f64> = tracker.history.iter().map(|r| r.om_r_void).collect();
        let a_halo: Vec<f64> = tracker.history.iter().map(|r| r.a_halo).collect();
        let h_halo: Vec<f64> = tracker.history.iter().map(|r| r.h_halo_kmsmpc).collect();
        let q_halo: Vec<f64> = tracker.history.iter().map(|r| r.q_halo_gyr2).collect();
        let om_r_halo: Vec<f64> = tracker.history.iter().map(|r| r.om_r_halo).collect();
        let q_biscale: Vec<f64> = tracker.history.iter().map(|r| r.q_biscale_gyr2).collect();
        let sigma_q_sub: Vec<f64> = tracker.history.iter().map(|r| r.sigma_q_sub_gyr2).collect();
        let sigma_om_r_sub: Vec<f64> = tracker.history.iter().map(|r| r.sigma_om_r_sub).collect();

        write_dataset_u8(grp.id, "history_phase", &[nh], &phase_u8)?;
        write_dataset_u64(grp.id, "history_step", &[nh], &steps)?;
        write_dataset_f64(grp.id, "history_t_gyr", &[nh], &t_gyr)?;
        write_dataset_f64(grp.id, "history_z", &[nh], &z)?;
        write_dataset_f64(grp.id, "history_a_eds", &[nh], &a_eds)?;
        write_dataset_f64(grp.id, "history_a_box", &[nh], &a_box)?;
        write_dataset_f64(grp.id, "history_a_eff", &[nh], &a_eff)?;
        write_dataset_f64(grp.id, "history_h_eff_kmsmpc", &[nh], &h_eff)?;
        write_dataset_f64(grp.id, "history_q_eff", &[nh], &q_eff)?;
        write_dataset_f64(grp.id, "history_om_m_eff", &[nh], &om_m)?;
        write_dataset_f64(grp.id, "history_om_r_eff", &[nh], &om_r)?;
        write_dataset_f64(grp.id, "history_om_q_eff", &[nh], &om_q)?;
        write_dataset_f64(grp.id, "history_f_void", &[nh], &f_void)?;
        write_dataset_f64(grp.id, "history_sigma_h_kmsmpc", &[nh], &sigma_h)?;
        write_dataset_f64(grp.id, "history_max_v_kms", &[nh], &max_v)?;
        write_dataset_u64(grp.id, "history_apsd_refined_tets", &[nh], &apsd_ref)?;
        write_dataset_u64(grp.id, "history_apsd_sub_tets", &[nh], &apsd_sub)?;
        write_dataset_u64(grp.id, "history_inverted_tets", &[nh], &inv_tets)?;
        write_dataset_f64(grp.id, "history_a_void", &[nh], &a_void)?;
        write_dataset_f64(grp.id, "history_h_void_kmsmpc", &[nh], &h_void)?;
        write_dataset_f64(grp.id, "history_q_void_gyr2", &[nh], &q_void)?;
        write_dataset_f64(grp.id, "history_om_r_void", &[nh], &om_r_void)?;
        write_dataset_f64(grp.id, "history_a_halo", &[nh], &a_halo)?;
        write_dataset_f64(grp.id, "history_h_halo_kmsmpc", &[nh], &h_halo)?;
        write_dataset_f64(grp.id, "history_q_halo_gyr2", &[nh], &q_halo)?;
        write_dataset_f64(grp.id, "history_om_r_halo", &[nh], &om_r_halo)?;
        write_dataset_f64(grp.id, "history_q_biscale_gyr2", &[nh], &q_biscale)?;
        write_dataset_f64(grp.id, "history_sigma_q_sub_gyr2", &[nh], &sigma_q_sub)?;
        write_dataset_f64(grp.id, "history_sigma_om_r_sub", &[nh], &sigma_om_r_sub)?;
    }

    Ok(())
}

/// Restores the dynamic state and history of a `DomainTracker` from an HDF5 group.
pub fn restore_tracker_from_group(
    grp: &Hdf5Group,
    tracker: &mut DomainTracker,
) -> Result<(), String> {
    tracker.initial_f_void = read_attr_f64(grp.id, "initial_f_void")?;
    if let Ok(leff) = read_attr_f64(grp.id, "l_eff_weighted_mpch") {
        tracker.l_eff_weighted_mpch = leff;
    }
    tracker.a_d_curr = read_attr_f64(grp.id, "a_d_curr")?;
    tracker.h_d_prev_inv_gyr = read_attr_f64(grp.id, "h_d_prev_inv_gyr")?;
    tracker.prev_t_gyr = read_attr_f64(grp.id, "prev_t_gyr")?;
    if let Ok(hm) = read_attr_u64(grp.id, "total_hierarchical_merges") {
        tracker.total_hierarchical_merges = hm as usize;
    }

    let min_vol = read_dataset_f64(grp.id, "min_vol_halo")?;
    let vir_u8 = read_dataset_u8(grp.id, "is_virialised")?;
    let saved_nb = min_vol.len();

    // If hierarchical merging contracted the domain partition prior to checkpointing,
    // rebuild `boundary_mesh` and resize `subdomains` from the saved contracted topology.
    if grp.link_exists("vertex_basin_id") && saved_nb > 0 {
        let vbid_u64 = read_dataset_u64(grp.id, "vertex_basin_id")?;
        let n_grid = tracker.boundary_mesh.n_grid;
        let box_size = tracker.boundary_mesh.box_size;
        let expected_cells = n_grid * n_grid * n_grid;
        if vbid_u64.len() == expected_cells
            && grp.link_exists("w_lagrangian")
            && grp.link_exists("is_void")
        {
            let w_lag = read_dataset_f64(grp.id, "w_lagrangian")?;
            let void_u8 = read_dataset_u8(grp.id, "is_void")?;
            if w_lag.len() == saved_nb && void_u8.len() == saved_nb {
                let cell_basin_id: Vec<usize> = vbid_u64.into_iter().map(|b| b as usize).collect();
                let is_void: Vec<bool> = void_u8.into_iter().map(|x| x != 0).collect();
                tracker.boundary_mesh = LagrangianBoundaryMesh::from_cell_partition(
                    n_grid,
                    box_size,
                    saved_nb,
                    cell_basin_id,
                    w_lag.clone(),
                    is_void,
                );
                if tracker.subdomains.len() != saved_nb {
                    tracker.subdomains = vec![SubdomainRaychaudhuri::default(); saved_nb];
                }
                for (s, &w) in tracker.subdomains.iter_mut().zip(&w_lag) {
                    s.w_lag = w;
                    s.tau_merge_mem = 0.5;
                }
            }
        }
    }

    let nb = tracker.boundary_mesh.n_basins;
    if grp.link_exists("basin_a") {
        let a_s = read_dataset_f64(grp.id, "basin_a")?;
        if a_s.len() == nb {
            tracker.a_sub = a_s;
        }
    }
    if grp.link_exists("basin_adot") {
        let adot_s = read_dataset_f64(grp.id, "basin_adot")?;
        if adot_s.len() == nb {
            tracker.adot_sub = adot_s;
        }
    }
    if grp.link_exists("basin_addot") {
        let addot_s = read_dataset_f64(grp.id, "basin_addot")?;
        if addot_s.len() == nb {
            tracker.addot_sub = addot_s;
        }
    }
    if grp.link_exists("basin_h_kmsmpc") {
        let h_s = read_dataset_f64(grp.id, "basin_h_kmsmpc")?;
        if h_s.len() == nb {
            tracker.h_sub_kmsmpc = h_s;
        }
    }
    if grp.link_exists("basin_q_gyr2") {
        let q_s = read_dataset_f64(grp.id, "basin_q_gyr2")?;
        if q_s.len() == nb {
            tracker.q_sub_gyr2 = q_s;
        }
    }
    if grp.link_exists("basin_r_curv_gyr2") {
        let r_s = read_dataset_f64(grp.id, "basin_r_curv_gyr2")?;
        if r_s.len() == nb {
            tracker.r_curv_sub_gyr2 = r_s;
        }
    }
    if grp.link_exists("basin_omega_r") {
        let or_s = read_dataset_f64(grp.id, "basin_omega_r")?;
        if or_s.len() == nb {
            tracker.omega_r_sub = or_s;
        }
    }
    if grp.link_exists("basin_rho_ratio") {
        let rr_s = read_dataset_f64(grp.id, "basin_rho_ratio")?;
        if rr_s.len() == nb {
            tracker.rho_ratio_sub = rr_s;
        }
    }
    if grp.link_exists("basin_l_eff_mpch") {
        let le_s = read_dataset_f64(grp.id, "basin_l_eff_mpch")?;
        if le_s.len() == nb {
            tracker.l_eff_sub_mpch = le_s.clone();
            if tracker.subdomains.len() == nb {
                for (s, x) in tracker.subdomains.iter_mut().zip(le_s) {
                    s.l_eff_mpch = x;
                }
            }
        }
    }

    if min_vol.len() == nb {
        tracker.min_vol_halo = min_vol;
    }
    if vir_u8.len() == nb {
        tracker.is_virialised = vir_u8.into_iter().map(|x| x != 0).collect();
    }

    if tracker.subdomains.len() == nb {
        if grp.link_exists("sub_will_collapse") {
            let v = read_dataset_u8(grp.id, "sub_will_collapse")?;
            if v.len() == nb {
                for (s, x) in tracker.subdomains.iter_mut().zip(v) {
                    s.will_collapse = x != 0;
                }
            }
        }
        if grp.link_exists("sub_a_turn") {
            let v = read_dataset_f64(grp.id, "sub_a_turn")?;
            if v.len() == nb {
                for (s, x) in tracker.subdomains.iter_mut().zip(v) {
                    s.a_turn = x;
                }
            }
        }
        if grp.link_exists("sub_a_vir_base") {
            let v = read_dataset_f64(grp.id, "sub_a_vir_base")?;
            if v.len() == nb {
                for (s, x) in tracker.subdomains.iter_mut().zip(v) {
                    s.a_vir_base = x;
                }
            }
        }
        if grp.link_exists("sub_a_vir_safe") {
            let v = read_dataset_f64(grp.id, "sub_a_vir_safe")?;
            if v.len() == nb {
                for (s, x) in tracker.subdomains.iter_mut().zip(v) {
                    s.a_vir_safe = x;
                }
            }
        }
        if grp.link_exists("sub_omega_vir") {
            let v = read_dataset_f64(grp.id, "sub_omega_vir")?;
            if v.len() == nb {
                for (s, x) in tracker.subdomains.iter_mut().zip(v) {
                    s.omega_vir = x;
                }
            }
        }
        if grp.link_exists("sub_t_gate") {
            let v = read_dataset_f64(grp.id, "sub_t_gate")?;
            if v.len() == nb {
                for (s, x) in tracker.subdomains.iter_mut().zip(v) {
                    s.t_gate = x;
                }
            }
        }
        if grp.link_exists("sub_gate_w") {
            let v = read_dataset_f64(grp.id, "sub_gate_w")?;
            if v.len() == nb {
                for (s, x) in tracker.subdomains.iter_mut().zip(v) {
                    s.gate_w = x;
                }
            }
        }
        if grp.link_exists("sub_pi_trace_pec") {
            let v = read_dataset_f64(grp.id, "sub_pi_trace_pec")?;
            if v.len() == nb {
                for (s, x) in tracker.subdomains.iter_mut().zip(v) {
                    s.pi_trace_pec = x;
                }
            }
        }
        if grp.link_exists("sub_pi_aniso") {
            let v = read_dataset_f64(grp.id, "sub_pi_aniso")?;
            if v.len() == nb {
                for (s, x) in tracker.subdomains.iter_mut().zip(v) {
                    s.pi_aniso = x;
                }
            }
        }
        if grp.link_exists("sub_virial_ratio_2k_w") {
            let v = read_dataset_f64(grp.id, "sub_virial_ratio_2k_w")?;
            if v.len() == nb {
                for (s, x) in tracker.subdomains.iter_mut().zip(v) {
                    s.virial_ratio_2k_w = x;
                }
            }
        }
        if grp.link_exists("sub_phi_well_depth") {
            let v = read_dataset_f64(grp.id, "sub_phi_well_depth")?;
            if v.len() == nb {
                for (s, x) in tracker.subdomains.iter_mut().zip(v) {
                    s.phi_well_depth = x;
                }
            }
        }
        if grp.link_exists("sub_has_live_virial") {
            let v = read_dataset_u8(grp.id, "sub_has_live_virial")?;
            if v.len() == nb {
                for (s, x) in tracker.subdomains.iter_mut().zip(v) {
                    s.has_live_virial = x != 0;
                }
            }
        }
        if grp.link_exists("sub_inv_i") && grp.link_exists("sub_inv_ii") && grp.link_exists("sub_inv_iii") {
            let vi = read_dataset_f64(grp.id, "sub_inv_i")?;
            let vii = read_dataset_f64(grp.id, "sub_inv_ii")?;
            let viii = read_dataset_f64(grp.id, "sub_inv_iii")?;
            if vi.len() == nb && vii.len() == nb && viii.len() == nb {
                let two_thirds = 2.0 / 3.0;
                for k in 0..nb {
                    let s = &mut tracker.subdomains[k];
                    s.inv_i = vi[k];
                    s.inv_ii = vii[k];
                    s.inv_iii = viii[k];
                    s.gamma_1 = 2.0 * vii[k] - two_thirds * vi[k] * vi[k];
                    s.gamma_2 = 6.0 * viii[k] - two_thirds * vi[k] * vii[k];
                    s.gamma_3 = 2.0 * vi[k] * viii[k] - two_thirds * vii[k] * vii[k];
                }
            }
        }
        if grp.link_exists("sub_a_const") {
            let v = read_dataset_f64(grp.id, "sub_a_const")?;
            if v.len() == nb {
                for (s, x) in tracker.subdomains.iter_mut().zip(v) {
                    s.a_const = x;
                }
            }
        }
        if grp.link_exists("sub_l_eff_mpc") {
            let v = read_dataset_f64(grp.id, "sub_l_eff_mpc")?;
            if v.len() == nb {
                for (s, x) in tracker.subdomains.iter_mut().zip(v) {
                    s.l_eff_mpc = x;
                }
            }
        }
        if grp.link_exists("sub_t_turn") {
            let v = read_dataset_f64(grp.id, "sub_t_turn")?;
            if v.len() == nb {
                for (s, x) in tracker.subdomains.iter_mut().zip(v) {
                    s.t_turn = x;
                }
            }
        }
        if grp.link_exists("sub_t_coll_exact") {
            let v = read_dataset_f64(grp.id, "sub_t_coll_exact")?;
            if v.len() == nb {
                for (s, x) in tracker.subdomains.iter_mut().zip(v) {
                    s.t_coll_exact = x;
                }
            }
        }
        if grp.link_exists("sub_xi_sc") {
            let v = read_dataset_f64(grp.id, "sub_xi_sc")?;
            if v.len() == nb {
                for (s, x) in tracker.subdomains.iter_mut().zip(v) {
                    s.xi_sc = if x >= 0.0 { Some(x) } else { None };
                }
            }
        }
        if grp.link_exists("sub_caustic_folded") {
            let v = read_dataset_u8(grp.id, "sub_caustic_folded")?;
            if v.len() == nb {
                for (s, x) in tracker.subdomains.iter_mut().zip(v) {
                    s.caustic_folded = x != 0;
                }
            }
        }
        if grp.link_exists("sub_q_merge_mem") {
            let v = read_dataset_f64(grp.id, "sub_q_merge_mem")?;
            if v.len() == nb {
                for (s, x) in tracker.subdomains.iter_mut().zip(v) {
                    s.q_merge_mem = x;
                }
            }
        }
        if grp.link_exists("sub_t_merge") {
            let v = read_dataset_f64(grp.id, "sub_t_merge")?;
            if v.len() == nb {
                for (s, x) in tracker.subdomains.iter_mut().zip(v) {
                    s.t_merge = x;
                }
            }
        }
        if grp.link_exists("sub_tau_merge_mem") {
            let v = read_dataset_f64(grp.id, "sub_tau_merge_mem")?;
            if v.len() == nb {
                for (s, x) in tracker.subdomains.iter_mut().zip(v) {
                    s.tau_merge_mem = x;
                }
            }
        }
        if grp.link_exists("sub_a_merge") {
            let v = read_dataset_f64(grp.id, "sub_a_merge")?;
            if v.len() == nb {
                for (s, x) in tracker.subdomains.iter_mut().zip(v) {
                    s.a_merge = x;
                }
            }
        } else {
            for (s, &ak) in tracker.subdomains.iter_mut().zip(&tracker.a_sub) {
                s.a_merge = ak;
            }
        }
    }

    tracker.history.clear();
    if grp.link_exists("history_step") {
        let phase_u8 = read_dataset_u8(grp.id, "history_phase")?;
        let steps = read_dataset_u64(grp.id, "history_step")?;
        let t_gyr = read_dataset_f64(grp.id, "history_t_gyr")?;
        let z = read_dataset_f64(grp.id, "history_z")?;
        let a_eds = read_dataset_f64(grp.id, "history_a_eds")?;
        let a_box = read_dataset_f64(grp.id, "history_a_box")?;
        let a_eff = read_dataset_f64(grp.id, "history_a_eff")?;
        let h_eff = read_dataset_f64(grp.id, "history_h_eff_kmsmpc")?;
        let q_eff = read_dataset_f64(grp.id, "history_q_eff")?;
        let om_m = read_dataset_f64(grp.id, "history_om_m_eff")?;
        let om_r = read_dataset_f64(grp.id, "history_om_r_eff")?;
        let om_q = read_dataset_f64(grp.id, "history_om_q_eff")?;
        let f_void = read_dataset_f64(grp.id, "history_f_void")?;
        let sigma_h = read_dataset_f64(grp.id, "history_sigma_h_kmsmpc")?;
        let max_v = read_dataset_f64(grp.id, "history_max_v_kms")?;
        let apsd_ref = read_dataset_u64(grp.id, "history_apsd_refined_tets")?;
        let apsd_sub = read_dataset_u64(grp.id, "history_apsd_sub_tets")?;
        let inv_tets = read_dataset_u64(grp.id, "history_inverted_tets")?;
        let a_void = read_dataset_f64(grp.id, "history_a_void").unwrap_or_else(|_| vec![0.0; steps.len()]);
        let h_void = read_dataset_f64(grp.id, "history_h_void_kmsmpc").unwrap_or_else(|_| vec![0.0; steps.len()]);
        let q_void = read_dataset_f64(grp.id, "history_q_void_gyr2").unwrap_or_else(|_| vec![0.0; steps.len()]);
        let om_r_void = read_dataset_f64(grp.id, "history_om_r_void").unwrap_or_else(|_| vec![0.0; steps.len()]);
        let a_halo = read_dataset_f64(grp.id, "history_a_halo").unwrap_or_else(|_| vec![0.0; steps.len()]);
        let h_halo = read_dataset_f64(grp.id, "history_h_halo_kmsmpc").unwrap_or_else(|_| vec![0.0; steps.len()]);
        let q_halo = read_dataset_f64(grp.id, "history_q_halo_gyr2").unwrap_or_else(|_| vec![0.0; steps.len()]);
        let om_r_halo = read_dataset_f64(grp.id, "history_om_r_halo").unwrap_or_else(|_| vec![0.0; steps.len()]);
        let q_biscale = read_dataset_f64(grp.id, "history_q_biscale_gyr2").unwrap_or_else(|_| vec![0.0; steps.len()]);
        let sigma_q_sub = read_dataset_f64(grp.id, "history_sigma_q_sub_gyr2").unwrap_or_else(|_| vec![0.0; steps.len()]);
        let sigma_om_r_sub = read_dataset_f64(grp.id, "history_sigma_om_r_sub").unwrap_or_else(|_| vec![0.0; steps.len()]);

        for i in 0..steps.len() {
            let h_inv_gyr = h_eff[i] / crate::vqza_native::KMS_PER_MPCGYR;
            tracker.history.push(HybridStepRecord {
                phase: if phase_u8[i] == 1 {
                    "Phase1_AnalyticRZA"
                } else {
                    "Phase2_TetPM_APSD"
                },
                step: steps[i] as usize,
                t_gyr: t_gyr[i],
                z: z[i],
                a_eds: a_eds[i],
                a_box: a_box[i],
                a_eff: a_eff[i],
                h_eff_kmsmpc: h_eff[i],
                q_eff: q_eff[i],
                q_total_gyr2: -6.0 * h_inv_gyr * h_inv_gyr * om_q[i],
                om_m_eff: om_m[i],
                om_r_eff: om_r[i],
                om_q_eff: om_q[i],
                f_void: f_void[i],
                sigma_h_kmsmpc: sigma_h[i],
                max_v_kms: max_v[i],
                apsd_refined_tets: apsd_ref[i] as usize,
                apsd_sub_tets: apsd_sub[i] as usize,
                inverted_tets: inv_tets[i] as usize,
                a_void: a_void[i],
                h_void_kmsmpc: h_void[i],
                q_void_gyr2: q_void[i],
                om_r_void: om_r_void[i],
                a_halo: a_halo[i],
                h_halo_kmsmpc: h_halo[i],
                q_halo_gyr2: q_halo[i],
                om_r_halo: om_r_halo[i],
                q_biscale_gyr2: q_biscale[i],
                sigma_q_sub_gyr2: sigma_q_sub[i],
                sigma_om_r_sub: sigma_om_r_sub[i],
            });
        }
    }

    Ok(())
}

/// Writes a lightweight crash-safe restart checkpoint (`{tag}_checkpoint_latest.h5`).
/// Contains only the state strictly required for exact bit-for-bit simulation restart:
/// `/Header`, `/PhaseSpaceSheet/{positions_mpc, canonical_velocities}`, and `/CosmologyTrackers`.
/// Omits redundant `forces` (recomputed via `sim.recompute_forces()` on load) and derived 3D mesh grids.
pub fn write_hdf5_checkpoint(
    path: &Path,
    sim: &TetPmSimulation,
    omega_m0: f64,
    z_switch: f64,
    first_sc: Option<(usize, f64, f64)>,
    trackers: &[DomainTracker],
    ws_tracker: Option<&DomainTracker>,
) -> Result<(), String> {
    write_hdf5_internal(
        path,
        sim,
        omega_m0,
        z_switch,
        first_sc,
        trackers,
        ws_tracker,
        None,
        false,
        true,
    )
}

/// Writes a complete analysis & visualization HDF5 snapshot (`{tag}_snap_{step:04}.h5`).
/// Includes the full 6D phase-space sheet, 3D Eulerian & Lagrangian fields (`density_rho`,
/// `density_contrast_delta`, `gravitational_potential_phi`, `eulerian_velocity_field_kms`,
/// `invariant_i`, `invariant_ii`, `invariant_iii`, `volume_jacobian_j`, `inverted_tet_count`,
/// `watershed_basin_id`), and basin-level morphological arrays (`basin_a`, `basin_h_kmsmpc`,
/// `basin_q_gyr2`, `basin_r_curv_gyr2`, `basin_omega_r`, `basin_rho_ratio`, `basin_l_eff_mpch`).
pub fn write_hdf5_snapshot(
    path: &Path,
    sim: &TetPmSimulation,
    omega_m0: f64,
    z_switch: f64,
    first_sc: Option<(usize, f64, f64)>,
    trackers: &[DomainTracker],
    ws_tracker: Option<&DomainTracker>,
    watershed_basin_id: Option<&[usize]>,
    atomic_tmp: bool,
) -> Result<(), String> {
    write_hdf5_internal(
        path,
        sim,
        omega_m0,
        z_switch,
        first_sc,
        trackers,
        ws_tracker,
        watershed_basin_id,
        true,
        atomic_tmp,
    )
}

fn write_hdf5_internal(
    path: &Path,
    sim: &TetPmSimulation,
    omega_m0: f64,
    z_switch: f64,
    first_sc: Option<(usize, f64, f64)>,
    trackers: &[DomainTracker],
    ws_tracker: Option<&DomainTracker>,
    watershed_basin_id: Option<&[usize]>,
    include_analysis_fields: bool,
    atomic_tmp: bool,
) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }

    let target_path = if atomic_tmp {
        path.with_extension("h5.tmp")
    } else {
        path.to_path_buf()
    };

    {
        let h5 = Hdf5File::create(&target_path)?;
        let n = sim.n_grid as u64;
        let n_tot = sim.pos.len() as u64;
        let z_redshift = ((1.0 / sim.a_d.max(1e-8)) - 1.0).max(0.0);
        let h0_kmsmpc = sim.h0_inv_gyr * KMS_PER_MPCGYR;

        // 1. /Header group
        let hdr = h5.create_group("Header")?;
        write_attr_u64(
            hdr.id,
            "is_full_snapshot",
            if include_analysis_fields { 1 } else { 0 },
        )?;
        write_attr_u64(hdr.id, "step", sim.step_count as u64)?;
        write_attr_f64(hdr.id, "t_cosmic_gyr", sim.t_cosmic_gyr)?;
        write_attr_f64(hdr.id, "tau_supercomoving", sim.tau_supercomoving)?;
        write_attr_f64(hdr.id, "z_redshift", z_redshift)?;
        write_attr_f64(hdr.id, "a_box", sim.a_d)?;
        write_attr_f64(hdr.id, "a_d_prev", sim.a_d_prev)?;
        write_attr_f64(hdr.id, "v_d_init", sim.v_d_init)?;
        write_attr_f64(hdr.id, "h0_kmsmpc", h0_kmsmpc)?;
        write_attr_f64(hdr.id, "h0_inv_gyr", sim.h0_inv_gyr)?;
        write_attr_f64(hdr.id, "omega_m0", omega_m0)?;
        write_attr_f64(hdr.id, "box_size_mpc", sim.box_size)?;
        write_attr_u64(hdr.id, "n_grid", n)?;
        write_attr_u64(hdr.id, "n_particles", n_tot)?;
        write_attr_f64(hdr.id, "total_mass", sim.total_mass)?;

        let mode_code: u64 = match sim.cosmology_mode {
            CosmologyMode::Static => 0,
            CosmologyMode::EdS => 1,
            CosmologyMode::ClosedLoopBuchert => 2,
            CosmologyMode::Backreaction => 3,
            CosmologyMode::FlatLcdm => 4,
        };
        write_attr_u64(hdr.id, "cosmology_mode", mode_code)?;
        write_attr_u64(hdr.id, "curvature_tier", sim.curvature_tier.to_code())?;
        write_attr_u64(hdr.id, "apsd_enabled", if sim.apsd.enabled { 1 } else { 0 })?;
        write_attr_f64(hdr.id, "apsd_edge_threshold", sim.apsd.edge_threshold)?;
        write_attr_u64(hdr.id, "apsd_max_depth", sim.apsd.max_depth as u64)?;
        write_attr_f64(hdr.id, "q_a2_integral", sim.q_a2_integral)?;
        write_attr_f64(hdr.id, "q_prev", sim.q_prev)?;
        write_attr_f64(hdr.id, "q_feedback_gyr2", sim.q_feedback_gyr2)?;
        write_attr_f64(hdr.id, "z_switch", z_switch)?;

        if let Some((sc_step, sc_t, sc_z)) = first_sc {
            write_attr_i64(hdr.id, "first_sc_step", sc_step as i64)?;
            write_attr_f64(hdr.id, "first_sc_t_gyr", sc_t)?;
            write_attr_f64(hdr.id, "first_sc_z", sc_z)?;
        } else {
            write_attr_i64(hdr.id, "first_sc_step", -1)?;
            write_attr_f64(hdr.id, "first_sc_t_gyr", -1.0)?;
            write_attr_f64(hdr.id, "first_sc_z", -1.0)?;
        }

        // 2. /PhaseSpaceSheet group: 6D canonical phase-space sheet (no redundant forces!)
        let ps = h5.create_group("PhaseSpaceSheet")?;
        let mut pos_flat = Vec::with_capacity((n_tot as usize) * 3);
        let mut u_flat = Vec::with_capacity((n_tot as usize) * 3);
        for i in 0..(n_tot as usize) {
            pos_flat.extend_from_slice(&sim.pos[i]);
            u_flat.extend_from_slice(&sim.vel[i]);
        }
        write_dataset_f64(ps.id, "positions_mpc", &[n_tot, 3], &pos_flat)?;
        write_dataset_f64(ps.id, "canonical_velocities", &[n_tot, 3], &u_flat)?;

        if include_analysis_fields {
            let coord_vel = sim.coordinate_velocities_supercomoving();
            let mut v_pec_flat = Vec::with_capacity((n_tot as usize) * 3);
            let v_pec_scale = KMS_PER_MPCGYR / sim.a_d.max(1e-8);
            for i in 0..(n_tot as usize) {
                v_pec_flat.push(coord_vel[i][0] * v_pec_scale);
                v_pec_flat.push(coord_vel[i][1] * v_pec_scale);
                v_pec_flat.push(coord_vel[i][2] * v_pec_scale);
            }
            write_dataset_f64(ps.id, "peculiar_velocities_kms", &[n_tot, 3], &v_pec_flat)?;

            // 3. /EulerianFields group: 3D spatial grids for morphological visualization
            let ef = h5.create_group("EulerianFields")?;
            let total_cells = (n * n * n) as usize;
            if sim.last_rho_grid.len() == total_cells {
                write_dataset_f64(ef.id, "density_rho", &[n, n, n], &sim.last_rho_grid)?;
                let mean_rho = sim.last_rho_grid.iter().sum::<f64>() / (total_cells as f64);
                let inv_mean = if mean_rho > 1e-30 { 1.0 / mean_rho } else { 1.0 };
                let delta_grid: Vec<f64> = sim
                    .last_rho_grid
                    .iter()
                    .map(|&r| (r - mean_rho) * inv_mean)
                    .collect();
                write_dataset_f64(ef.id, "density_contrast_delta", &[n, n, n], &delta_grid)?;
            }
            if sim.last_phi_grid.len() == total_cells {
                write_dataset_f64(
                    ef.id,
                    "gravitational_potential_phi",
                    &[n, n, n],
                    &sim.last_phi_grid,
                )?;
            }
            if let Some(ref curv) = sim.last_curvature_state {
                if curv.psi_grid.len() == total_cells {
                    write_dataset_f64(ef.id, "conformal_factor_psi", &[n, n, n], &curv.psi_grid)?;
                }
                if curv.psi6_grid.len() == total_cells {
                    write_dataset_f64(
                        ef.id,
                        "conformal_volume_psi6",
                        &[n, n, n],
                        &curv.psi6_grid,
                    )?;
                }
                if curv.ricci_gyr2_grid.len() == total_cells {
                    write_dataset_f64(
                        ef.id,
                        "ricci_scalar_3d_gyr2",
                        &[n, n, n],
                        &curv.ricci_gyr2_grid,
                    )?;
                }
                if curv.tier.has_codazzi() && curv.codazzi_sigma2_grid.len() == total_cells {
                    write_dataset_f64(
                        ef.id,
                        "codazzi_shear_sq_gyr2",
                        &[n, n, n],
                        &curv.codazzi_sigma2_grid,
                    )?;
                }
            }

            {
                let mf = compute_snapshot_invariant_fields(sim);
                write_dataset_f64(ef.id, "invariant_i", &[n, n, n], &mf.cell_i)?;
                write_dataset_f64(ef.id, "invariant_ii", &[n, n, n], &mf.cell_ii)?;
                write_dataset_f64(ef.id, "invariant_iii", &[n, n, n], &mf.cell_iii)?;
                write_dataset_f64(ef.id, "volume_jacobian_j", &[n, n, n], &mf.cell_jacobian_j)?;
                write_dataset_u8(ef.id, "inverted_tet_count", &[n, n, n], &mf.cell_inv_tets)?;
            }
            {
                let v_euler_kms = compute_snapshot_eulerian_velocity(sim);
                write_dataset_f64(
                    ef.id,
                    "eulerian_velocity_field_kms",
                    &[n, n, n, 3],
                    &v_euler_kms,
                )?;
            }

            if let Some(basin_ids) = watershed_basin_id {
                if basin_ids.len() == total_cells {
                    let ids_u32: Vec<u32> = basin_ids.iter().map(|&id| id as u32).collect();
                    write_dataset_u32(ef.id, "watershed_basin_id", &[n, n, n], &ids_u32)?;
                }
            }
        }

        // 4. /CosmologyTrackers group: BOB26 watershed + cubic domain trackers
        if !trackers.is_empty() || ws_tracker.is_some() {
            let ct = h5.create_group("CosmologyTrackers")?;
            for tr in trackers {
                let sub = ct.create_group(&tr.label)?;
                write_tracker_to_group(&sub, tr)?;
            }
            if let Some(ws) = ws_tracker {
                let sub = ct.create_group(&ws.label)?;
                write_tracker_to_group(&sub, ws)?;
            }
        }
    }

    if atomic_tmp {
        fs::rename(&target_path, path)
            .map_err(|e| format!("Failed atomic rename to {:?}: {}", path, e))?;
    }

    Ok(())
}

/// Metadata and state loaded from an HDF5 snapshot/checkpoint file.
pub struct LoadedSnapshot {
    pub sim: TetPmSimulation,
    pub omega_m0: f64,
    pub z_switch: f64,
    pub first_sc: Option<(usize, f64, f64)>,
}

/// Restores a `TetPmSimulation` and optionally all `DomainTracker`s from an HDF5 snapshot or checkpoint file.
pub fn load_hdf5_snapshot(
    path: &Path,
    mut trackers: Option<&mut [DomainTracker]>,
    ws_tracker: Option<&mut DomainTracker>,
) -> Result<LoadedSnapshot, String> {
    let h5 = Hdf5File::open_read(path)?;

    let hdr = h5.open_group("Header")?;
    let step = read_attr_u64(hdr.id, "step")? as usize;
    let t_cosmic_gyr = read_attr_f64(hdr.id, "t_cosmic_gyr")?;
    let tau_supercomoving = read_attr_f64(hdr.id, "tau_supercomoving")?;
    let a_box = read_attr_f64(hdr.id, "a_box")?;
    let a_d_prev = read_attr_f64(hdr.id, "a_d_prev")?;
    let v_d_init = read_attr_f64(hdr.id, "v_d_init")?;
    let h0_inv_gyr = read_attr_f64(hdr.id, "h0_inv_gyr")?;
    let omega_m0 = read_attr_f64(hdr.id, "omega_m0")?;
    let box_size = read_attr_f64(hdr.id, "box_size_mpc")?;
    let n_grid = read_attr_u64(hdr.id, "n_grid")? as usize;
    let total_mass = read_attr_f64(hdr.id, "total_mass")?;
    let mode_code = read_attr_u64(hdr.id, "cosmology_mode")?;
    let curv_tier_code = read_attr_u64(hdr.id, "curvature_tier").unwrap_or(0);
    let apsd_en = read_attr_u64(hdr.id, "apsd_enabled")? != 0;
    let apsd_thresh = read_attr_f64(hdr.id, "apsd_edge_threshold")?;
    let apsd_depth = read_attr_u64(hdr.id, "apsd_max_depth")? as usize;
    let q_a2_integral = read_attr_f64(hdr.id, "q_a2_integral")?;
    let q_prev = read_attr_f64(hdr.id, "q_prev")?;
    let q_feedback_gyr2 = read_attr_f64(hdr.id, "q_feedback_gyr2").unwrap_or(q_prev);
    let z_switch = read_attr_f64(hdr.id, "z_switch")?;

    let first_sc_step = read_attr_i64(hdr.id, "first_sc_step")?;
    let first_sc = if first_sc_step >= 0 {
        let sc_t = read_attr_f64(hdr.id, "first_sc_t_gyr")?;
        let sc_z = read_attr_f64(hdr.id, "first_sc_z")?;
        Some((first_sc_step as usize, sc_t, sc_z))
    } else {
        None
    };

    let cosmology_mode = match mode_code {
        0 => CosmologyMode::Static,
        1 => CosmologyMode::EdS,
        2 => CosmologyMode::ClosedLoopBuchert,
        3 => CosmologyMode::Backreaction,
        4 => CosmologyMode::FlatLcdm,
        _ => CosmologyMode::ClosedLoopBuchert,
    };
    let apsd = if apsd_en {
        ApsdConfig::enabled(apsd_thresh, apsd_depth)
    } else {
        ApsdConfig::disabled()
    };

    let ps = h5.open_group("PhaseSpaceSheet")?;
    let pos_flat = read_dataset_f64(ps.id, "positions_mpc")?;
    let u_flat = read_dataset_f64(ps.id, "canonical_velocities")?;

    let n_tot = n_grid * n_grid * n_grid;
    if pos_flat.len() != n_tot * 3 || u_flat.len() != n_tot * 3 {
        return Err(format!(
            "Snapshot particle count mismatch: expected {}x3, got {}",
            n_tot,
            pos_flat.len()
        ));
    }

    let mut pos = vec![[0.0_f64; 3]; n_tot];
    let mut vel = vec![[0.0_f64; 3]; n_tot];
    for i in 0..n_tot {
        pos[i] = [pos_flat[3 * i], pos_flat[3 * i + 1], pos_flat[3 * i + 2]];
        vel[i] = [u_flat[3 * i], u_flat[3 * i + 1], u_flat[3 * i + 2]];
    }
    drop(pos_flat);
    drop(u_flat);

    // Use zero-allocation implicit regular Kuhn lattice (saves 192 B/cell).
    // Note: TetPmSimulation::new_with_params automatically invokes sim.recompute_forces()
    // so forces, last_rho_grid, and last_phi_grid are reconstructed to machine precision.
    let mut sim = TetPmSimulation::new_with_params(
        n_grid,
        box_size,
        total_mass,
        pos,
        vel,
        Vec::new(),
        h0_inv_gyr,
        omega_m0,
        a_box,
        t_cosmic_gyr,
        cosmology_mode,
        apsd,
    );
    sim.a_d_prev = a_d_prev;
    sim.v_d_init = v_d_init;
    sim.tau_supercomoving = tau_supercomoving;
    sim.step_count = step;
    sim.q_a2_integral = q_a2_integral;
    sim.q_prev = q_prev;
    sim.q_feedback_gyr2 = q_feedback_gyr2;
    let restored_tier = CurvatureCouplingTier::from_code(curv_tier_code);
    if restored_tier.has_lichnerowicz() {
        sim.set_curvature_coupling(restored_tier, HamiltonianSlicing::SynchronousComoving);
    }

    if h5.link_exists("CosmologyTrackers") {
        let ct = h5.open_group("CosmologyTrackers")?;
        if let Some(tr_list) = trackers.as_mut() {
            for tr in tr_list.iter_mut() {
                if ct.link_exists(&tr.label) {
                    let sub = ct.open_group(&tr.label)?;
                    restore_tracker_from_group(&sub, tr)?;
                }
            }
        }
        if let Some(ws) = ws_tracker {
            if ct.link_exists(&ws.label) {
                let sub = ct.open_group(&ws.label)?;
                restore_tracker_from_group(&sub, ws)?;
            }
        }
    }

    Ok(LoadedSnapshot {
        sim,
        omega_m0,
        z_switch,
        first_sc,
    })
}

/// Writes a compact, high-cadence 2D morphological mid-plane slab HDF5 file (`f32`, ~8-14 MiB at 512^3)
/// for cosmic-web evolution movies and spatial morphology analysis across XY (z = L/2) and XZ (y = L/2).
///
/// Computes exact 3D physical velocity gradients (using +/-1 guard planes normal to each slab) so
/// expansion scalar `\theta_pec / (3 H_eff)`, expansion variance `(2/3 \theta_pec^2) / (6 H_eff^2)`,
/// shear `(2 \sigma^2) / (6 H_eff^2)`, and local kinematical backreaction `\Omega_{Q,loc}` are 3D-exact,
/// alongside Eulerian-projected watershed basin fields (`omega_r_basin`, `h_basin_kmsmpc`, `omega_q_basin`, `void_mask`).
#[allow(clippy::too_many_arguments)]
pub fn write_hdf5_morph_slice(
    path: &Path,
    sim: &TetPmSimulation,
    z_eff: f64,
    a_eff: f64,
    h_eff_kmsmpc: f64,
    om_m_eff: f64,
    om_r_eff: f64,
    om_q_eff: f64,
    f_void: f64,
    ws_tracker: Option<&DomainTracker>,
    watershed_basin_id: Option<&[usize]>,
) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let n = sim.n_grid;
    if n < 4 {
        return Ok(());
    }
    let slab_cells = (n / 128).clamp(1, 4);
    let dx_com_mpc = sim.box_size / (n as f64);
    let dx_phys_mpc = (sim.a_d * dx_com_mpc).max(1e-12);
    let h5 = Hdf5File::create(path)?;

    let hdr = h5.create_group("Header")?;
    write_attr_u64(hdr.id, "step", sim.step_count as u64)?;
    write_attr_f64(hdr.id, "t_cosmic_gyr", sim.t_cosmic_gyr)?;
    write_attr_f64(hdr.id, "z_eff", z_eff)?;
    write_attr_f64(hdr.id, "a_eff", a_eff)?;
    write_attr_f64(hdr.id, "a_box", sim.a_d)?;
    write_attr_f64(hdr.id, "h_eff_kmsmpc", h_eff_kmsmpc)?;
    write_attr_f64(hdr.id, "om_m_eff", om_m_eff)?;
    write_attr_f64(hdr.id, "om_r_eff", om_r_eff)?;
    write_attr_f64(hdr.id, "om_q_eff", om_q_eff)?;
    write_attr_f64(hdr.id, "f_void", f_void)?;
    write_attr_f64(hdr.id, "box_size_mpc", sim.box_size)?;
    write_attr_u64(hdr.id, "n_grid", n as u64)?;
    write_attr_u64(hdr.id, "slab_cells", slab_cells as u64)?;
    write_attr_f64(hdr.id, "slab_thickness_mpc", (slab_cells as f64) * dx_com_mpc)?;

    let total_cells = n * n * n;
    let mean_rho = if sim.last_rho_grid.len() == total_cells {
        (sim.last_rho_grid.iter().sum::<f64>() / (total_cells as f64)).max(1e-30)
    } else {
        1.0
    };

    for &(grp_name, normal_axis) in &[("SlicesXY", 2usize), ("SlicesXZ", 1usize)] {
        let grp = h5.create_group(grp_name)?;
        write_single_morph_slab(
            grp.id,
            sim,
            normal_axis,
            slab_cells,
            dx_com_mpc,
            dx_phys_mpc,
            mean_rho,
            h_eff_kmsmpc,
            ws_tracker,
            watershed_basin_id,
        )?;
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn write_single_morph_slab(
    grp_id: HidT,
    sim: &TetPmSimulation,
    normal_axis: usize,
    slab_cells: usize,
    dx_com_mpc: f64,
    dx_phys_mpc: f64,
    mean_rho: f64,
    h_eff_kmsmpc: f64,
    ws_tracker: Option<&DomainTracker>,
    watershed_basin_id: Option<&[usize]>,
) -> Result<(), String> {
    let n = sim.n_grid;
    let total_cells = n * n * n;
    let k_start = (n / 2).saturating_sub(slab_cells / 2);
    let k_ext_start = (k_start + n - 1) % n;
    let slab_ext = slab_cells + 2; // s = 0 (-1 guard), s = 1..=slab_cells (interior), s = slab_cells+1 (+1 guard)
    let n2 = n * n;
    let ext_len = n2 * slab_ext;
    let inv_slab = 1.0 / (slab_cells as f64);

    // 1. Slab-averaged Eulerian density contrast delta and potential phi directly from TetPM grids
    let mut delta_2d = vec![0.0_f32; n2];
    let mut phi_2d = vec![0.0_f32; n2];
    if sim.last_rho_grid.len() == total_cells {
        let inv_mean = 1.0 / mean_rho;
        for u in 0..n {
            for v in 0..n {
                let mut rho_sum = 0.0_f64;
                let mut phi_sum = 0.0_f64;
                for s in 0..slab_cells {
                    let w_idx = (k_start + s) % n;
                    let idx3 = if normal_axis == 2 {
                        (u * n + v) * n + w_idx
                    } else {
                        (u * n + w_idx) * n + v
                    };
                    rho_sum += sim.last_rho_grid[idx3];
                    if sim.last_phi_grid.len() == total_cells {
                        phi_sum += sim.last_phi_grid[idx3];
                    }
                }
                delta_2d[u * n + v] = ((rho_sum * inv_slab) * inv_mean - 1.0) as f32;
                phi_2d[u * n + v] = (phi_sum * inv_slab) as f32;
            }
        }
    }
    write_dataset_f32(grp_id, "delta", &[n as u64, n as u64], &delta_2d)?;
    write_dataset_f32(grp_id, "phi", &[n as u64, n as u64], &phi_2d)?;

    // Stage 9 Task 9.1: export slab-averaged conformal factor psi and local 3-Ricci scalar R [Gyr^-2]
    if let Some(ref curv) = sim.last_curvature_state {
        if curv.psi_grid.len() == total_cells && curv.ricci_gyr2_grid.len() == total_cells {
            let mut psi_2d = vec![1.0_f32; n2];
            let mut ricci_2d = vec![0.0_f32; n2];
            for u in 0..n {
                for v in 0..n {
                    let mut p_sum = 0.0_f64;
                    let mut r_sum = 0.0_f64;
                    for s in 0..slab_cells {
                        let w_idx = (k_start + s) % n;
                        let idx3 = if normal_axis == 2 {
                            (u * n + v) * n + w_idx
                        } else {
                            (u * n + w_idx) * n + v
                        };
                        p_sum += curv.psi_grid[idx3];
                        r_sum += curv.ricci_gyr2_grid[idx3];
                    }
                    psi_2d[u * n + v] = (p_sum * inv_slab) as f32;
                    ricci_2d[u * n + v] = (r_sum * inv_slab) as f32;
                }
            }
            write_dataset_f32(grp_id, "conformal_factor_psi", &[n as u64, n as u64], &psi_2d)?;
            write_dataset_f32(grp_id, "ricci_scalar_3d_gyr2", &[n as u64, n as u64], &ricci_2d)?;
        }
    }

    // 2. Parallel-filter particles touching the extended (slab_cells + 2) planes, then scatter CIC
    let inv_dx = 1.0 / dx_com_mpc;
    let v_kms_scale = KMS_PER_MPCGYR / sim.a_d.max(1e-8);
    let hits: Vec<usize> = (0..sim.pos.len())
        .into_par_iter()
        .filter(|&p_idx| {
            let pw = sim.pos[p_idx][normal_axis].rem_euclid(sim.box_size) * inv_dx;
            let w0 = (pw.floor() as usize) % n;
            let w1 = (w0 + 1) % n;
            let d0 = (w0 + n - k_ext_start) % n;
            let d1 = (w1 + n - k_ext_start) % n;
            d0 < slab_ext || d1 < slab_ext
        })
        .collect();

    let has_ws = match (ws_tracker, watershed_basin_id) {
        (Some(ws), Some(bids)) => bids.len() == sim.pos.len() && !ws.omega_r_sub.is_empty(),
        _ => false,
    };

    let mut w_cic = vec![0.0_f64; ext_len];
    // Velocity components ordered along (u_axis, v_axis, normal_axis) so 3D derivatives are uniform
    let mut vu_ext = vec![0.0_f64; ext_len];
    let mut vv_ext = vec![0.0_f64; ext_len];
    let mut vw_ext = vec![0.0_f64; ext_len];

    let mut omr_ext = if has_ws { vec![0.0_f64; ext_len] } else { Vec::new() };
    let mut hb_ext = if has_ws { vec![0.0_f64; ext_len] } else { Vec::new() };
    let mut omq_ext = if has_ws { vec![0.0_f64; ext_len] } else { Vec::new() };
    let mut void_ext = if has_ws { vec![0.0_f64; ext_len] } else { Vec::new() };

    let h_eff_inv_gyr = (h_eff_kmsmpc / KMS_PER_MPCGYR).max(1e-8);
    let inv_6h2_gyr = 1.0 / (6.0 * h_eff_inv_gyr * h_eff_inv_gyr);

    for &p_idx in &hits {
        let p = sim.pos[p_idx];
        let vel = sim.vel[p_idx];
        let (pu, pv, pw, vu_p, vv_p, vw_p) = if normal_axis == 2 {
            (
                p[0],
                p[1],
                p[2],
                vel[0] * v_kms_scale,
                vel[1] * v_kms_scale,
                vel[2] * v_kms_scale,
            )
        } else {
            (
                p[0],
                p[2],
                p[1],
                vel[0] * v_kms_scale,
                vel[2] * v_kms_scale,
                vel[1] * v_kms_scale,
            )
        };

        let gu = pu.rem_euclid(sim.box_size) * inv_dx;
        let gv = pv.rem_euclid(sim.box_size) * inv_dx;
        let gw = pw.rem_euclid(sim.box_size) * inv_dx;

        let u0 = (gu.floor() as usize) % n;
        let v0 = (gv.floor() as usize) % n;
        let w0 = (gw.floor() as usize) % n;
        let u1 = (u0 + 1) % n;
        let v1 = (v0 + 1) % n;
        let w1 = (w0 + 1) % n;

        let fu = gu - gu.floor();
        let fv = gv - gv.floor();
        let fw = gw - gw.floor();

        let (b_omr, b_h, b_omq, b_void) = if has_ws {
            let ws = ws_tracker.unwrap();
            let bid = watershed_basin_id.unwrap()[p_idx];
            if bid < ws.omega_r_sub.len() {
                (
                    ws.omega_r_sub[bid],
                    ws.h_sub_kmsmpc[bid],
                    -ws.q_sub_gyr2[bid] * inv_6h2_gyr,
                    if ws.boundary_mesh.is_void[bid] { 1.0 } else { 0.0 },
                )
            } else {
                (0.0, h_eff_kmsmpc, 0.0, 0.0)
            }
        } else {
            (0.0, 0.0, 0.0, 0.0)
        };

        for &(wn, ww) in &[(w0, 1.0 - fw), (w1, fw)] {
            let s = (wn + n - k_ext_start) % n;
            if s >= slab_ext {
                continue;
            }
            for &(un, wu) in &[(u0, 1.0 - fu), (u1, fu)] {
                for &(vn, wv) in &[(v0, 1.0 - fv), (v1, fv)] {
                    let wt = wu * wv * ww;
                    let idx_s = (s * n + un) * n + vn;
                    w_cic[idx_s] += wt;
                    vu_ext[idx_s] += wt * vu_p;
                    vv_ext[idx_s] += wt * vv_p;
                    vw_ext[idx_s] += wt * vw_p;
                    if has_ws {
                        omr_ext[idx_s] += wt * b_omr;
                        hb_ext[idx_s] += wt * b_h;
                        omq_ext[idx_s] += wt * b_omq;
                        void_ext[idx_s] += wt * b_void;
                    }
                }
            }
        }
    }

    let mut occupied = vec![false; ext_len];
    for idx_s in 0..ext_len {
        if w_cic[idx_s] > 1e-12 {
            let inv_w = 1.0 / w_cic[idx_s];
            vu_ext[idx_s] *= inv_w;
            vv_ext[idx_s] *= inv_w;
            vw_ext[idx_s] *= inv_w;
            if has_ws {
                omr_ext[idx_s] *= inv_w;
                hb_ext[idx_s] *= inv_w;
                omq_ext[idx_s] *= inv_w;
                void_ext[idx_s] *= inv_w;
            }
            occupied[idx_s] = true;
        }
    }

    // Fill any isolated empty CIC cells inside deep expanded voids via 4 passes of neighbor averaging
    for _pass in 0..4 {
        let mut newly_filled: Vec<(usize, [f64; 7])> = Vec::new();
        for s in 0..slab_ext {
            for u in 0..n {
                let um = (u + n - 1) % n;
                let up = (u + 1) % n;
                for v in 0..n {
                    let idx_s = (s * n + u) * n + v;
                    if occupied[idx_s] {
                        continue;
                    }
                    let vm = (v + n - 1) % n;
                    let vp = (v + 1) % n;
                    let mut cnt = 0.0_f64;
                    let mut acc = [0.0_f64; 7];
                    let mut add_nb = |nb_idx: usize| {
                        if occupied[nb_idx] {
                            cnt += 1.0;
                            acc[0] += vu_ext[nb_idx];
                            acc[1] += vv_ext[nb_idx];
                            acc[2] += vw_ext[nb_idx];
                            if has_ws {
                                acc[3] += omr_ext[nb_idx];
                                acc[4] += hb_ext[nb_idx];
                                acc[5] += omq_ext[nb_idx];
                                acc[6] += void_ext[nb_idx];
                            }
                        }
                    };
                    add_nb((s * n + um) * n + v);
                    add_nb((s * n + up) * n + v);
                    add_nb((s * n + u) * n + vm);
                    add_nb((s * n + u) * n + vp);
                    if s > 0 {
                        add_nb(((s - 1) * n + u) * n + v);
                    }
                    if s + 1 < slab_ext {
                        add_nb(((s + 1) * n + u) * n + v);
                    }
                    if cnt > 0.0 {
                        for val in &mut acc {
                            *val /= cnt;
                        }
                        newly_filled.push((idx_s, acc));
                    }
                }
            }
        }
        if newly_filled.is_empty() {
            break;
        }
        for (idx_s, acc) in newly_filled {
            vu_ext[idx_s] = acc[0];
            vv_ext[idx_s] = acc[1];
            vw_ext[idx_s] = acc[2];
            if has_ws {
                omr_ext[idx_s] = acc[3];
                hb_ext[idx_s] = acc[4];
                omq_ext[idx_s] = acc[5];
                void_ext[idx_s] = acc[6];
            }
            occupied[idx_s] = true;
        }
    }

    // 3. Exact 3D central finite differences across interior planes s = 1..=slab_cells
    let inv_2dr = 0.5 / dx_phys_mpc;
    let h_safe = h_eff_kmsmpc.max(1e-6);
    let inv_3h = 1.0 / (3.0 * h_safe);
    let inv_6h2 = 1.0 / (6.0 * h_safe * h_safe);

    let mut vel_2d = vec![0.0_f32; n2 * 3];
    let mut theta_over_3h_2d = vec![0.0_f32; n2];
    let mut exp_var_2d = vec![0.0_f32; n2];
    let mut shear2_2d = vec![0.0_f32; n2];
    let mut omq_kin_2d = vec![0.0_f32; n2];

    for u in 0..n {
        let um = (u + n - 1) % n;
        let up = (u + 1) % n;
        for v in 0..n {
            let vm = (v + n - 1) % n;
            let vp = (v + 1) % n;

            let mut vx_sum = 0.0_f64;
            let mut vy_sum = 0.0_f64;
            let mut vz_sum = 0.0_f64;
            let mut th_sum = 0.0_f64;
            let mut ev_sum = 0.0_f64;
            let mut sh_sum = 0.0_f64;

            for s in 1..=slab_cells {
                let idx_c = (s * n + u) * n + v;
                let idx_um = (s * n + um) * n + v;
                let idx_up = (s * n + up) * n + v;
                let idx_vm = (s * n + u) * n + vm;
                let idx_vp = (s * n + u) * n + vp;
                let idx_sm = ((s - 1) * n + u) * n + v;
                let idx_sp = ((s + 1) * n + u) * n + v;

                if normal_axis == 2 {
                    vx_sum += vu_ext[idx_c];
                    vy_sum += vv_ext[idx_c];
                    vz_sum += vw_ext[idx_c];
                } else {
                    vx_sum += vu_ext[idx_c];
                    vy_sum += vw_ext[idx_c];
                    vz_sum += vv_ext[idx_c];
                }

                // 3D physical velocity gradient tensor d_a v_b [km/s/Mpc]
                let du_vu = (vu_ext[idx_up] - vu_ext[idx_um]) * inv_2dr;
                let du_vv = (vv_ext[idx_up] - vv_ext[idx_um]) * inv_2dr;
                let du_vw = (vw_ext[idx_up] - vw_ext[idx_um]) * inv_2dr;

                let dv_vu = (vu_ext[idx_vp] - vu_ext[idx_vm]) * inv_2dr;
                let dv_vv = (vv_ext[idx_vp] - vv_ext[idx_vm]) * inv_2dr;
                let dv_vw = (vw_ext[idx_vp] - vw_ext[idx_vm]) * inv_2dr;

                let dw_vu = (vu_ext[idx_sp] - vu_ext[idx_sm]) * inv_2dr;
                let dw_vv = (vv_ext[idx_sp] - vv_ext[idx_sm]) * inv_2dr;
                let dw_vw = (vw_ext[idx_sp] - vw_ext[idx_sm]) * inv_2dr;

                let theta_pec = du_vu + dv_vv + dw_vw;
                let third_th = theta_pec / 3.0;
                let s_uu = du_vu - third_th;
                let s_vv = dv_vv - third_th;
                let s_ww = dw_vw - third_th;
                let s_uv = 0.5 * (du_vv + dv_vu);
                let s_uw = 0.5 * (du_vw + dw_vu);
                let s_vw = 0.5 * (dv_vw + dw_vv);

                // 2 * \sigma^2 = \sigma_{ab} \sigma^{ab} (since 2\sigma^2 \equiv \sigma_{ab}\sigma^{ab} in Buchert convention: Q_D = 2/3 Var(\theta) - 2\sigma^2, where 2\sigma^2 = \sum_{a,b} \sigma_{ab}^2!)
                let two_sigma2 = s_uu * s_uu
                    + s_vv * s_vv
                    + s_ww * s_ww
                    + 2.0 * (s_uv * s_uv + s_uw * s_uw + s_vw * s_vw);
                let two_thirds_theta2 = (2.0 / 3.0) * theta_pec * theta_pec;

                th_sum += theta_pec * inv_3h;
                ev_sum += two_thirds_theta2 * inv_6h2;
                sh_sum += two_sigma2 * inv_6h2;
            }

            let out2 = u * n + v;
            vel_2d[3 * out2] = (vx_sum * inv_slab) as f32;
            vel_2d[3 * out2 + 1] = (vy_sum * inv_slab) as f32;
            vel_2d[3 * out2 + 2] = (vz_sum * inv_slab) as f32;
            theta_over_3h_2d[out2] = (th_sum * inv_slab) as f32;
            let ev_val = ev_sum * inv_slab;
            let sh_val = sh_sum * inv_slab;
            exp_var_2d[out2] = ev_val as f32;
            shear2_2d[out2] = sh_val as f32;
            omq_kin_2d[out2] = (sh_val - ev_val) as f32;
        }
    }

    write_dataset_f32(grp_id, "vel_kms", &[n as u64, n as u64, 3], &vel_2d)?;
    write_dataset_f32(
        grp_id,
        "theta_pec_over_3h",
        &[n as u64, n as u64],
        &theta_over_3h_2d,
    )?;
    write_dataset_f32(
        grp_id,
        "exp_var_over_6h2",
        &[n as u64, n as u64],
        &exp_var_2d,
    )?;
    write_dataset_f32(
        grp_id,
        "shear2_over_6h2",
        &[n as u64, n as u64],
        &shear2_2d,
    )?;
    write_dataset_f32(
        grp_id,
        "omega_q_kin_loc",
        &[n as u64, n as u64],
        &omq_kin_2d,
    )?;

    if has_ws {
        let mut omr_2d = vec![0.0_f32; n2];
        let mut hb_2d = vec![0.0_f32; n2];
        let mut omq_b_2d = vec![0.0_f32; n2];
        let mut void_2d = vec![0.0_f32; n2];
        for u in 0..n {
            for v in 0..n {
                let mut r_s = 0.0_f64;
                let mut h_s = 0.0_f64;
                let mut q_s = 0.0_f64;
                let mut v_s = 0.0_f64;
                for s in 1..=slab_cells {
                    let idx_c = (s * n + u) * n + v;
                    r_s += omr_ext[idx_c];
                    h_s += hb_ext[idx_c];
                    q_s += omq_ext[idx_c];
                    v_s += void_ext[idx_c];
                }
                let out2 = u * n + v;
                omr_2d[out2] = (r_s * inv_slab) as f32;
                hb_2d[out2] = (h_s * inv_slab) as f32;
                omq_b_2d[out2] = (q_s * inv_slab) as f32;
                void_2d[out2] = (v_s * inv_slab) as f32;
            }
        }
        write_dataset_f32(grp_id, "omega_r_basin", &[n as u64, n as u64], &omr_2d)?;
        write_dataset_f32(grp_id, "h_basin_kmsmpc", &[n as u64, n as u64], &hb_2d)?;
        write_dataset_f32(grp_id, "omega_q_basin", &[n as u64, n as u64], &omq_b_2d)?;
        write_dataset_f32(grp_id, "void_mask", &[n as u64, n as u64], &void_2d)?;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::deposit::generate_kuhn_mesh;

    #[test]
    fn test_hdf5_snapshot_write_and_exact_restart() {
        let n_grid = 8usize;
        let box_size = 16.0_f64;
        let total_mass = 1.0e12_f64;
        let (mut pos, tets) = generate_kuhn_mesh(n_grid);
        for p in &mut pos {
            p[0] *= box_size;
            p[1] *= box_size;
            p[2] *= box_size;
        }
        let n_total = pos.len();
        let mut vel = vec![[0.0, 0.0, 0.0]; n_total];
        for (i, p) in pos.iter().enumerate() {
            vel[i] = [
                0.02 * (2.0 * std::f64::consts::PI * p[0] / box_size).sin(),
                0.01 * (2.0 * std::f64::consts::PI * p[1] / box_size).cos(),
                -0.015 * (2.0 * std::f64::consts::PI * p[2] / box_size).sin(),
            ];
        }

        let h0 = 37.7 * crate::vqza_native::COSM_H_0_INV_GYR;
        let mut sim_full = TetPmSimulation::new_with_params(
            n_grid,
            box_size,
            total_mass,
            pos,
            vel,
            tets,
            h0,
            1.0,
            0.1,
            0.5,
            CosmologyMode::EdS,
            ApsdConfig::disabled(),
        );

        // Advance 3 steps
        for _ in 0..3 {
            sim_full.step(Some(0.02));
        }

        let tmp_h5 = std::env::temp_dir().join("test_phase_scalav_checkpoint.h5");
        write_hdf5_checkpoint(
            &tmp_h5,
            &sim_full,
            1.0,
            10.0,
            Some((2, 0.55, 8.5)),
            &[],
            None,
        )
        .expect("Failed to write HDF5 checkpoint");

        // Load from HDF5 checkpoint into a fresh simulation instance (forces recomputed on load)
        let loaded = load_hdf5_snapshot(&tmp_h5, None, None).expect("Failed to load HDF5 snapshot");
        let mut sim_restarted = loaded.sim;

        assert_eq!(sim_restarted.step_count, sim_full.step_count);
        assert_eq!(loaded.first_sc, Some((2, 0.55, 8.5)));
        assert!((sim_restarted.a_d - sim_full.a_d).abs() == 0.0);
        assert!((sim_restarted.t_cosmic_gyr - sim_full.t_cosmic_gyr).abs() == 0.0);

        // Advance both simulations by 3 more steps and verify bitwise identical trajectories
        for _ in 0..3 {
            let d1 = sim_full.step(Some(0.02));
            let d2 = sim_restarted.step(Some(0.02));
            assert_eq!(d1.step, d2.step);
            assert!((d1.a_d - d2.a_d).abs() < 1e-15);
            assert!((d1.t_cosmic_gyr - d2.t_cosmic_gyr).abs() < 1e-15);
            assert!((d1.max_velocity_kms - d2.max_velocity_kms).abs() < 1e-12);
        }

        for i in 0..n_total {
            for c in 0..3 {
                assert!((sim_full.pos[i][c] - sim_restarted.pos[i][c]).abs() < 1e-15);
                assert!((sim_full.vel[i][c] - sim_restarted.vel[i][c]).abs() < 1e-15);
            }
        }

        let _ = std::fs::remove_file(&tmp_h5);
    }

    #[test]
    fn test_hdf5_tracker_subdomain_virial_persistence() {
        use crate::boundary::LagrangianBoundaryMesh;
        use crate::hybrid::DomainTracker;
        use crate::vqza_native::DomainInput;

        let n_grid = 4usize;
        let box_size = 16.0_f64;
        let d_part = 2usize;
        let init_i = vec![-0.1_f64; d_part * d_part * d_part];
        let bmesh = LagrangianBoundaryMesh::from_cubic_partition(n_grid, box_size, d_part, &init_i);
        let nb = bmesh.n_basins;
        let dom_inputs = vec![
            DomainInput {
                w_lagrangian: 1.0 / (nb as f64),
                i_av: -0.1,
                ii_av: 0.002,
                iii_av: -1e-5,
                sigma_v_kms: 120.0,
                l_eff_mpc: 8.0,
            };
            nb
        ];
        let h0 = 70.0 * crate::vqza_native::COSM_H_0_INV_GYR;
        let a_init = 0.05_f64;

        let mut tracker = DomainTracker::new(
            format!("cld_d{}", d_part),
            d_part,
            bmesh.clone(),
            &dom_inputs,
            a_init,
            h0,
            box_size,
        );
        tracker.is_virialised[0] = true;
        tracker.min_vol_halo[0] = 0.25;
        let sub = &mut tracker.subdomains[0];
        sub.will_collapse = true;
        sub.a_turn = 0.28;
        sub.a_vir_base = 0.16;
        sub.a_vir_safe = 0.19;
        sub.omega_vir = 1.45;
        sub.t_gate = 2.3;
        sub.gate_w = 0.42;
        sub.pi_trace_pec = 0.085;
        sub.pi_aniso = 0.77;
        sub.virial_ratio_2k_w = 1.38;
        sub.phi_well_depth = -0.14;
        sub.has_live_virial = true;

        let (mut pos, tets) = generate_kuhn_mesh(n_grid);
        for p in &mut pos {
            p[0] *= box_size;
            p[1] *= box_size;
            p[2] *= box_size;
        }
        let vel = vec![[0.0; 3]; pos.len()];
        let sim = TetPmSimulation::new_with_params(
            n_grid,
            box_size,
            1.0e12,
            pos,
            vel,
            tets,
            h0,
            1.0,
            0.2,
            0.5,
            CosmologyMode::Backreaction,
            ApsdConfig::disabled(),
        );

        let tmp_h5 = std::env::temp_dir().join("test_phase_scalav_subdomain_persist.h5");
        write_hdf5_checkpoint(
            &tmp_h5,
            &sim,
            1.0,
            10.0,
            None,
            std::slice::from_ref(&tracker),
            None,
        )
        .expect("Failed to write subdomain checkpoint");

        let restored_base = DomainTracker::new(
            format!("cld_d{}", d_part),
            d_part,
            bmesh,
            &dom_inputs,
            a_init,
            h0,
            box_size,
        );
        let mut restored_list = vec![restored_base];
        load_hdf5_snapshot(&tmp_h5, Some(&mut restored_list), None)
            .expect("Failed to reload subdomain checkpoint");

        let r_sub = &restored_list[0].subdomains[0];
        assert!(restored_list[0].is_virialised[0]);
        assert!((restored_list[0].min_vol_halo[0] - 0.25).abs() < 1e-15);
        assert_eq!(r_sub.will_collapse, true);
        assert!((r_sub.a_turn - 0.28).abs() < 1e-15);
        assert!((r_sub.a_vir_base - 0.16).abs() < 1e-15);
        assert!((r_sub.a_vir_safe - 0.19).abs() < 1e-15);
        assert!((r_sub.omega_vir - 1.45).abs() < 1e-15);
        assert!((r_sub.t_gate - 2.3).abs() < 1e-15);
        assert!((r_sub.gate_w - 0.42).abs() < 1e-15);
        assert!((r_sub.pi_trace_pec - 0.085).abs() < 1e-15);
        assert!((r_sub.pi_aniso - 0.77).abs() < 1e-15);
        assert!((r_sub.virial_ratio_2k_w - 1.38).abs() < 1e-15);
        assert!((r_sub.phi_well_depth - (-0.14)).abs() < 1e-15);
        assert_eq!(r_sub.has_live_virial, true);

        let _ = std::fs::remove_file(&tmp_h5);
    }

    #[test]
    fn test_hdf5_stage9_psi_and_ricci_export_in_snapshot_and_morph_slice() {
        let n_grid = 8usize;
        let box_size = 64.0_f64;
        let h0 = 70.0 * crate::vqza_native::COSM_H_0_INV_GYR;
        let k = 2.0 * std::f64::consts::PI / box_size;

        let (mut pos, tets) = generate_kuhn_mesh(n_grid);
        for p in &mut pos {
            p[0] *= box_size;
            p[1] *= box_size;
            p[2] *= box_size;
            p[0] = (p[0] - 0.1 * (k * p[0]).sin()).rem_euclid(box_size);
        }
        let vel = vec![[0.0; 3]; pos.len()];
        let mut sim = TetPmSimulation::new_with_params(
            n_grid,
            box_size,
            1.0e14,
            pos,
            vel,
            tets,
            h0,
            1.0,
            0.25,
            1.0,
            CosmologyMode::ClosedLoopBuchert,
            ApsdConfig::disabled(),
        );
        sim.set_curvature_coupling(
            CurvatureCouplingTier::Tier2Codazzi,
            HamiltonianSlicing::SynchronousComoving,
        );
        assert!(sim.last_curvature_state.is_some());

        let snap_path = std::env::temp_dir().join("test_stage9_curv_snap.h5");
        let slice_path = std::env::temp_dir().join("test_stage9_curv_slice.h5");

        write_hdf5_snapshot(&snap_path, &sim, 1.0, 10.0, None, &[], None, None, false)
            .expect("Failed to write Stage 9 HDF5 snapshot");
        write_hdf5_morph_slice(&slice_path, &sim, 3.0, 0.25, 140.0, 1.0, 0.0, 0.0, 0.5, None, None)
            .expect("Failed to write Stage 9 HDF5 morph slice");

        // Verify datasets exist in snapshot and morph slice
        {
            let h5 = Hdf5File::open_read(&snap_path).unwrap();
            let ef = h5.open_group("EulerianFields").unwrap();
            assert!(ef.link_exists("conformal_factor_psi"));
            assert!(ef.link_exists("conformal_volume_psi6"));
            assert!(ef.link_exists("ricci_scalar_3d_gyr2"));
            assert!(ef.link_exists("codazzi_shear_sq_gyr2"));
            let psi_read = read_dataset_f64(ef.id, "conformal_factor_psi").unwrap();
            assert_eq!(psi_read.len(), n_grid * n_grid * n_grid);
            assert!((psi_read[0] - sim.last_curvature_state.as_ref().unwrap().psi_grid[0]).abs() < 1e-15);
        }
        {
            let h5 = Hdf5File::open_read(&slice_path).unwrap();
            let xy = h5.open_group("SlicesXY").unwrap();
            assert!(xy.link_exists("conformal_factor_psi"));
            assert!(xy.link_exists("ricci_scalar_3d_gyr2"));
        }

        // Verify restart restores curvature_tier and recomputes curvature state
        let loaded = load_hdf5_snapshot(&snap_path, None, None).unwrap();
        assert_eq!(loaded.sim.curvature_tier, CurvatureCouplingTier::Tier2Codazzi);
        assert!(loaded.sim.last_curvature_state.is_some());

        let _ = std::fs::remove_file(&snap_path);
        let _ = std::fs::remove_file(&slice_path);
    }

    #[test]
    fn test_hdf5_restart_after_hierarchical_merge() {
        let n_grid = 8usize;
        let box_size = 20.0_f64;
        let n_tot = n_grid * n_grid * n_grid;
        let h0 = 70.0 * crate::vqza_native::COSM_H_0_INV_GYR;

        let (mut pos, tets) = generate_kuhn_mesh(n_grid);
        for p in &mut pos {
            p[0] *= box_size;
            p[1] *= box_size;
            p[2] *= box_size;
        }
        let vel = vec![[0.0; 3]; n_tot];
        let sim = TetPmSimulation::new_with_params(
            n_grid,
            box_size,
            1.0e14,
            pos,
            vel,
            tets,
            h0,
            1.0,
            0.5,
            5.0,
            CosmologyMode::ClosedLoopBuchert,
            ApsdConfig::disabled(),
        );

        let make_unmerged_tracker = || {
            let mut cell_basin_id = vec![0usize; n_tot];
            let mut counts = vec![0usize; 8];
            for ix in 0..n_grid {
                let bx = if ix < n_grid / 2 { 0 } else { 1 };
                for iy in 0..n_grid {
                    let by = if iy < n_grid / 2 { 0 } else { 1 };
                    for iz in 0..n_grid {
                        let bz = if iz < n_grid / 2 { 0 } else { 1 };
                        let b = bx * 4 + by * 2 + bz;
                        cell_basin_id[crate::poisson::idx3d(ix, iy, iz, n_grid)] = b;
                        counts[b] += 1;
                    }
                }
            }
            let w_lag: Vec<f64> = counts.iter().map(|&c| (c as f64) / (n_tot as f64)).collect();
            let is_void = vec![false, false, false, false, true, true, true, true];
            let bmesh = LagrangianBoundaryMesh::from_cell_partition(
                n_grid,
                box_size,
                8,
                cell_basin_id,
                w_lag.clone(),
                is_void,
            );
            let dom_inputs: Vec<crate::vqza_native::DomainInput> = (0..8)
                .map(|k| crate::vqza_native::DomainInput {
                    w_lagrangian: w_lag[k],
                    i_av: if k < 4 { -0.05 } else { 0.05 },
                    ii_av: 0.001,
                    iii_av: 0.0,
                    sigma_v_kms: 15.0,
                    l_eff_mpc: (w_lag[k] * box_size.powi(3)).cbrt(),
                })
                .collect();
            DomainTracker::new("twd".to_string(), 2, bmesh, &dom_inputs, 0.1, h0, box_size)
        };

        let mut merged_tr = make_unmerged_tracker();
        for k in 0..8 {
            merged_tr.a_sub[k] = 0.35 + 0.04 * (k as f64);
            merged_tr.adot_sub[k] = merged_tr.a_sub[k] * (0.08 - 0.01 * (k as f64));
            merged_tr.addot_sub[k] = -0.015 * merged_tr.a_sub[k];
            merged_tr.q_sub_gyr2[k] = 0.003 * (k as f64) - 0.004;
            merged_tr.r_curv_sub_gyr2[k] = 0.01 - 0.003 * (k as f64);
            merged_tr.is_virialised[k] = k < 4;
        }
        // Contract 8 basins -> 6 basins
        merged_tr.apply_hierarchical_merge(
            &[0, 0, 1, 1, 2, 3, 4, 5],
            6,
            5.0,
            crate::hybrid::DomainEvolutionMode::TetpmDirect,
        );
        merged_tr.total_hierarchical_merges = 2;
        assert_eq!(merged_tr.boundary_mesh.n_basins, 6);
        assert_eq!(merged_tr.subdomains.len(), 6);

        let tmp_h5 = std::env::temp_dir().join("test_stage9_merged_restart.h5");
        write_hdf5_snapshot(
            &tmp_h5,
            &sim,
            0.5,
            1.0,
            None,
            &[],
            Some(&merged_tr),
            None,
            false,
        )
        .expect("Failed to write merged checkpoint");

        // Restore into a fresh unmerged 8-basin tracker (simulating --restart after merge!)
        let mut restored_tr = make_unmerged_tracker();
        assert_eq!(restored_tr.boundary_mesh.n_basins, 8);
        load_hdf5_snapshot(&tmp_h5, None, Some(&mut restored_tr))
            .expect("Failed to load merged checkpoint");

        assert_eq!(restored_tr.boundary_mesh.n_basins, 6);
        assert_eq!(restored_tr.subdomains.len(), 6);
        assert_eq!(restored_tr.total_hierarchical_merges, 2);
        assert_eq!(
            restored_tr.boundary_mesh.vertex_basin_id,
            merged_tr.boundary_mesh.vertex_basin_id
        );
        assert_eq!(
            restored_tr.boundary_mesh.faces.len(),
            merged_tr.boundary_mesh.faces.len()
        );
        for k in 0..6 {
            assert!((restored_tr.a_sub[k] - merged_tr.a_sub[k]).abs() < 1e-14);
            assert!((restored_tr.adot_sub[k] - merged_tr.adot_sub[k]).abs() < 1e-14);
            assert!((restored_tr.q_sub_gyr2[k] - merged_tr.q_sub_gyr2[k]).abs() < 1e-14);
            assert!((restored_tr.r_curv_sub_gyr2[k] - merged_tr.r_curv_sub_gyr2[k]).abs() < 1e-14);
            assert!(
                (restored_tr.subdomains[k].q_merge_mem - merged_tr.subdomains[k].q_merge_mem).abs()
                    < 1e-14
            );
            assert!(
                (restored_tr.subdomains[k].t_merge - merged_tr.subdomains[k].t_merge).abs() < 1e-14
            );
            assert!(
                (restored_tr.subdomains[k].tau_merge_mem - merged_tr.subdomains[k].tau_merge_mem)
                    .abs()
                    < 1e-14
            );
        }

        let _ = std::fs::remove_file(&tmp_h5);
    }
}
