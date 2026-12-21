#[path = "../demo/src/renderer.rs"]
mod renderer;
fn main() {
    print!("{}", renderer::render().0);
}
