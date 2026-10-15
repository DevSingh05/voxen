mod alloc;
mod app;
mod atmosphere;
mod autopilot;
mod bench;
mod block;
mod camera;
mod chunk;
mod chunk_store;
mod cli;
mod frame_log;
mod frustum;
mod gpu_cull;
mod hdr;
mod headless;
mod input;
mod light;
mod lod;
mod mesh;
mod meshlet;
mod noise;
mod parallel;
mod post;
mod qos;
mod renderer;
mod save;
mod script;
mod session;
mod settings;
mod shadow;
mod shadow_pass;
mod sim;
mod stream;
mod sync_mesh;
mod texture;
mod ui;
mod ui_pass;
mod user_settings;
mod workers;
mod world;
mod worldgen;

use cli::Command;
use std::io::IsTerminal;

fn main() -> anyhow::Result<()> {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("warn,voxen=info"))
        .init();

    // The main thread runs every frame (and the bench's paced loop).
    qos::set_frame_thread_qos();
    let args: Vec<String> = std::env::args().skip(1).collect();
    match cli::parse(&args)? {
        Command::Play { world, play, save } => {
            // AI agents work headlessly; a window would pop up over the
            // user's desktop. A human sets VOXEN_ALLOW_WINDOW=1 to opt in.
            let agent_env = ["CLAUDECODE", "CLAUDE_CODE_ENTRYPOINT", "AI_AGENT"]
                .iter()
                .any(|v| std::env::var_os(v).is_some());
            let interactive = std::io::stdin().is_terminal();
            let allow = std::env::var("VOXEN_ALLOW_WINDOW").as_deref() == Ok("1");
            if !cli::window_allowed(agent_env, interactive, allow) {
                anyhow::bail!(
                    "refusing to open a window: not run from an interactive terminal \
                     (or run from an AI agent shell). Use --screenshot, --script or \
                     --bench (see AGENTS.md); a human launching from elsewhere sets \
                     VOXEN_ALLOW_WINDOW=1"
                );
            }
            app::run(world, play, save)
        }
        Command::Script {
            path,
            world,
            ui_scale,
            save,
            settings,
        } => headless::run_script(&path, world, ui_scale, &save, settings.as_deref()),
        Command::Screenshot {
            path,
            cam,
            scene,
            world,
            save,
        } => headless::screenshot(&path, cam, scene, world, &save),
        Command::Bench {
            frames,
            scene,
            world,
            fly_seconds,
            save,
        } => bench::run(frames, scene, world, fly_seconds, &save),
        Command::Poses { seed } => {
            headless::print_poses(seed);
            Ok(())
        }
    }
}
