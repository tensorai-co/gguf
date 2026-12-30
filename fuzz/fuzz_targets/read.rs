#![no_main]

use gguf::{Conformance, Gguf, Header, ReadOptions};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let _ = Header::from_bytes_with(data, ReadOptions::new().skip_arrays());
    if let Ok(file) = Gguf::from_bytes_with(data, Conformance::Spec) {
        for (_, view) in file.tensors() {
            let _ = view.data().len();
        }
    }
    if let Ok(file) = Gguf::from_bytes_with(data, Conformance::Reference) {
        for (_, view) in file.tensors() {
            let _ = view.data().len();
        }
    }
});
