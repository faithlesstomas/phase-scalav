use std::env;
use std::os::unix::fs::symlink;
use std::path::PathBuf;

fn main() {
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let hdf5_so = PathBuf::from("/usr/lib/x86_64-linux-gnu/libhdf5_serial.so.310");
    let link_target = out_dir.join("libhdf5_serial.so");
    if hdf5_so.exists() && !link_target.exists() {
        let _ = symlink(&hdf5_so, &link_target);
    }

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-search=native=/home/tomasz/scratch/silent-universe/usr/lib");
    println!("cargo:rustc-link-lib=static=inhomog");
    println!("cargo:rustc-link-lib=gsl");
    println!("cargo:rustc-link-lib=gslcblas");
    println!("cargo:rustc-link-lib=gomp");
    println!("cargo:rustc-link-lib=m");
    println!("cargo:rustc-link-lib=hdf5_serial");
    println!("cargo:rerun-if-changed=build.rs");
}
