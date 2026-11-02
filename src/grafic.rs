//! Reader for GRAFIC / mpgrafic Fortran unformatted files.

use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;

#[derive(Debug, Clone)]
pub struct GraficHeader {
    pub nx: usize,
    pub ny: usize,
    pub nz: usize,
    pub dx: f64,
    pub lx: f64,
    pub ly: f64,
    pub lz: f64,
    pub astart: f64,
    pub omegam: f64,
    pub omegav: f64,
    pub h0: f64,
}

pub fn read_grafic_header(path: &Path) -> Result<GraficHeader, String> {
    let mut file = File::open(path).map_err(|e| format!("Failed to open {:?}: {}", path, e))?;
    let mut buf = [0u8; 4];

    file.read_exact(&mut buf)
        .map_err(|e| format!("Failed to read header reclen: {}", e))?;
    let reclen = u32::from_le_bytes(buf);
    if reclen != 44 {
        return Err(format!(
            "Unexpected GRAFIC header reclen: expected 44, got {}",
            reclen
        ));
    }

    let mut data = [0u8; 44];
    file.read_exact(&mut data)
        .map_err(|e| format!("Failed to read header data: {}", e))?;

    let nx = i32::from_le_bytes(data[0..4].try_into().unwrap()) as usize;
    let ny = i32::from_le_bytes(data[4..8].try_into().unwrap()) as usize;
    let nz = i32::from_le_bytes(data[8..12].try_into().unwrap()) as usize;

    let dx = f32::from_le_bytes(data[12..16].try_into().unwrap()) as f64;
    let lx = f32::from_le_bytes(data[16..20].try_into().unwrap()) as f64;
    let ly = f32::from_le_bytes(data[20..24].try_into().unwrap()) as f64;
    let lz = f32::from_le_bytes(data[24..28].try_into().unwrap()) as f64;
    let astart = f32::from_le_bytes(data[28..32].try_into().unwrap()) as f64;
    let omegam = f32::from_le_bytes(data[32..36].try_into().unwrap()) as f64;
    let omegav = f32::from_le_bytes(data[36..40].try_into().unwrap()) as f64;
    let h0 = f32::from_le_bytes(data[40..44].try_into().unwrap()) as f64;

    Ok(GraficHeader {
        nx,
        ny,
        nz,
        dx,
        lx,
        ly,
        lz,
        astart,
        omegam,
        omegav,
        h0,
    })
}

/// Reads a 3D float32 field from a single GRAFIC file.
/// Layout returned: slice by slice, where index = (ix * ny + iy) * nz + iz or standard row-major.
/// Specifically in Fortran grafic:
/// do i3=1,nz
///   read(10)((init_plane(i1,i2),i1=1,nx),i2=1,ny)
/// So within plane i3 (0-based iz): element (ix, iy) has index (ix + iy * nx).
pub fn read_grafic_cube(path: &Path) -> Result<(GraficHeader, Vec<f64>), String> {
    let header = read_grafic_header(path)?;
    let mut file = BufReader::new(
        File::open(path).map_err(|e| format!("Failed to open {:?}: {}", path, e))?,
    );

    // Skip the 44-byte record + 8 bytes of record length wrappers
    file.seek(SeekFrom::Start(44 + 8))
        .map_err(|e| format!("Failed to seek past header: {}", e))?;

    let n_total = header.nx * header.ny * header.nz;
    let mut cube = vec![0.0_f64; n_total];
    let plane_size = header.nx * header.ny;
    let plane_bytes = plane_size * 4;

    let mut plane_buf = vec![0u8; plane_bytes];
    let mut reclen_buf = [0u8; 4];

    for iz in 0..header.nz {
        file.read_exact(&mut reclen_buf)
            .map_err(|e| format!("Plane {} start reclen: {}", iz, e))?;
        file.read_exact(&mut plane_buf)
            .map_err(|e| format!("Plane {} data: {}", iz, e))?;
        file.read_exact(&mut reclen_buf)
            .map_err(|e| format!("Plane {} end reclen: {}", iz, e))?;

        for iy in 0..header.ny {
            for ix in 0..header.nx {
                let in_idx = (ix + iy * header.nx) * 4;
                let val = f32::from_le_bytes(plane_buf[in_idx..in_idx + 4].try_into().unwrap()) as f64;
                // Store in standard flat Cartesian ordering: (ix * ny + iy) * nz + iz
                let out_idx = (ix * header.ny + iy) * header.nz + iz;
                cube[out_idx] = val;
            }
        }
    }

    Ok((header, cube))
}
