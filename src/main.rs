mod alloc;
mod app;
mod bench;
mod block;
mod camera;
mod chunk;
mod chunk_store;
mod cli;
mod frustum;
mod headless;
mod input;
mod mesh;
mod noise;
mod parallel;
mod renderer;
mod texture;
mod world;
mod worldgen;

use cli::Command;

fn main() -> anyhow::Result<()> {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("warn,voxen=info"))
        .init();

    let args: Vec<String> = std::env::args().skip(1).collect();
    match cli::parse(&args)? {
        Command::Play => app::run(),
        Command::Screenshot { path, cam, scene } => headless::screenshot(&path, cam, scene),
        Command::Bench { frames, scene } => bench::run(frames, scene),
    }
}
