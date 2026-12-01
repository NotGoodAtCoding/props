fn main() {
    let json = op_ui::openapi::openapi_json().expect("OpenAPI JSON serialization failed");
    println!("{json}");
}
