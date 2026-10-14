mod alloc;
mod app;
mod atmosphere;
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
mod qos;
mod renderer;
mod stream;
mod texture;
mod workers;
mod world;
mod worldgen;

use cli::Command;

fn main() -> anyhow::Result<()> {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("warn,voxen=info"))
        .init();

    // The main thread runs every frame (and the bench's paced loop).
    qos::set_frame_thread_qos();
    let args: Vec<String> = std::env::args().skip(1).collect();
    match cli::parse(&args)? {
        Command::Play { world } => app::run(world),
        Command::Screenshot {
            path,
            cam,
            scene,
            world,
        } => headless::screenshot(&path, cam, scene, world),
        Command::Bench {
            frames,
            scene,
            world,
            fly_seconds,
        } => bench::run(frames, scene, world, fly_seconds),
        Command::Poses { seed } => {
            headless::print_poses(seed);
            Ok(())
        }
    }
}
