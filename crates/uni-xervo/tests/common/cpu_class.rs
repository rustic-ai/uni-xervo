//! The class of x86_64 instructions ONNX Runtime's INT8 kernels run on.
//!
//! ONNX Runtime picks its quantised matrix kernels by CPU feature: AMX, then
//! AVX-512 VNNI, AVX-512, AVX-VNNI and AVX2. Each reduces in its own order, so
//! the same library on two x86_64 CPUs can move an INT8 score enough to flip a
//! decision near a threshold. The golden generators record this class in
//! `provenance.json` as `cpu_class`, and the golden tests compare exactly only
//! on a CPU of the same class.
//!
//! Included with `#[path = "common/cpu_class.rs"] mod cpu_class;` rather than
//! through `common/mod.rs`, so suites do not compile the HTTP mocks. The names
//! match `cpu_class()` in `scripts/gen-kniv-v7-goldens.py` and
//! `scripts/gen-kniv-v8-goldens.py`.

/// This CPU's class: `amx`, `avx512vnni`, `avx512`, `avxvnni`, `avx2` or
/// `x86_64`; `None` on other architectures, whose kernels do not vary this way
/// within one platform.
pub fn cpu_class() -> Option<&'static str> {
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::is_x86_feature_detected as has;
        // `is_x86_feature_detected!("amx-int8")` is unstable, so read AMX-INT8
        // from CPUID leaf 7 (EDX bit 25) directly.
        #[allow(unused_unsafe)]
        let amx = unsafe {
            std::arch::x86_64::__cpuid(0).eax >= 7
                && std::arch::x86_64::__cpuid_count(7, 0).edx & (1 << 25) != 0
        };
        Some(if amx && has!("avx512vnni") {
            "amx"
        } else if has!("avx512vnni") {
            "avx512vnni"
        } else if has!("avx512bw") {
            "avx512"
        } else if has!("avxvnni") {
            "avxvnni"
        } else if has!("avx2") {
            "avx2"
        } else {
            "x86_64"
        })
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        None
    }
}
