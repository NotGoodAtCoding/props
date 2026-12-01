fn main() {
    let json = op_core_wasm::openapi::openapi_json().expect("OpenAPI JSON serialization failed");
    println!("{json}");
}
