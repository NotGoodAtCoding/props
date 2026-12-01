fn main() {
    let json = op_rve::openapi::openapi_json().expect("OpenAPI JSON serialization failed");
    println!("{json}");
}
