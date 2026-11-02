fn main() {
    println!("cargo:rustc-link-search=native=/home/tomasz/scratch/silent-universe/usr/lib");
    println!("cargo:rustc-link-lib=static=inhomog");
    println!("cargo:rustc-link-lib=gsl");
    println!("cargo:rustc-link-lib=gslcblas");
    println!("cargo:rustc-link-lib=gomp");
    println!("cargo:rustc-link-lib=m");
    println!("cargo:rerun-if-changed=build.rs");
}
