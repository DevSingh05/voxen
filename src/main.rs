mod app;
mod block;
mod camera;
mod headless;
mod input;
mod mesh;
mod renderer;
mod texture;
mod world;

fn main() -> anyhow::Result<()> {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("warn,voxen=info"))
        .init();

    let args: Vec<String> = std::env::args().collect();
    if let Some(i) = args.iter().position(|a| a == "--screenshot") {
        let path = args.get(i + 1).map_or("screenshot.png", String::as_str);
        return headless::screenshot(path, 1280, 720);
    }

    app::run()
}
