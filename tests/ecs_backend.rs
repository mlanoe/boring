// Copyright (C) 2026 Mickaël LANOË
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Integration tests for the in-house Boring ECS backend (`stdlib/ecs.br` +
// interpreter + transpiler) and backend selection (`--ecs bevy|boring` and
// `boring.toml`'s `[project] ecs = ...`).

use std::process::Command;

const NATIVE_ECS_PROGRAM: &str = r#"
@component
data Position:
    var float x = 0.0
    var float y = 0.0

    @schedule(Update)
    def movement(Velocity vel) where not Frozen:
        self.x += vel.dx * time.delta
        self.y += vel.dy * time.delta

@component
data Velocity:
    float dx = 0.0
    float dy = 0.0

@component
data Frozen:
    pass

@component
data Enemy:
    var int hp = 10

@resource
data Score:
    var int count = 0

@game
data MiniGame:
    string title = "Mini ECS"

@schedule(Startup)
def setup():
    commands.spawn((Position(x = 0.0, y = 0.0), Velocity(dx = 100.0, dy = 50.0)))
    commands.spawn((Position(x = 5.0, y = 5.0), Velocity(dx = 10.0, dy = 10.0), Frozen()))
    commands.spawn((Enemy(hp = 0),))

@schedule(Update)
def check_enemies(mut Score score):
    for entity, Enemy e:
        if e.hp <= 0:
            score.count += 1
            despawn()

@schedule(PostUpdate)
def report(Score score):
    let p = query single (Position) where not Frozen
    let any_enemy = query any where Enemy
    print("moved=({p.x:.1}, {p.y:.1}) score={score.count} any_enemy={any_enemy}")
"#;

#[test]
fn interpreter_runs_native_ecs_with_boring_backend() {
    let dir = std::env::temp_dir().join(format!("boring_ecs_interp_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("game.br");
    std::fs::write(&file, NATIVE_ECS_PROGRAM).unwrap();

    let out = Command::new(env!("CARGO_BIN_EXE_boring"))
        .args(["run", "--ecs", "boring", file.to_str().unwrap()])
        .output()
        .expect("failed to run boring");
    assert!(out.status.success(), "stderr: {}", String::from_utf8_lossy(&out.stderr));
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert_eq!(stdout.trim(), "moved=(1.6, 0.8) score=1 any_enemy=false");

    // Explicit `--ecs bevy` in `boring run` must fail with a clear hint.
    let bevy_out = Command::new(env!("CARGO_BIN_EXE_boring"))
        .args(["run", "--ecs", "bevy", file.to_str().unwrap()])
        .output()
        .expect("failed to run boring");
    assert!(!bevy_out.status.success());
    let stderr = String::from_utf8_lossy(&bevy_out.stderr);
    assert!(stderr.contains("--ecs boring"), "unexpected stderr: {stderr}");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn build_switches_between_bevy_and_boring_ecs_backends() {
    let dir = std::env::temp_dir().join(format!("boring_ecs_switch_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("game.br");
    std::fs::write(&file, NATIVE_ECS_PROGRAM).unwrap();

    // Default (no option) -> Bevy
    let bevy_out = Command::new(env!("CARGO_BIN_EXE_boring"))
        .current_dir(&dir)
        .args(["build", "--emit-rust", "game.br"])
        .output()
        .expect("failed to build with default backend");
    assert!(bevy_out.status.success(), "stderr: {}", String::from_utf8_lossy(&bevy_out.stderr));
    let bevy_rs = String::from_utf8_lossy(&bevy_out.stdout);
    assert!(bevy_rs.contains("use bevy::prelude::*;"), "expected bevy prelude in default output");
    assert!(bevy_rs.contains("Component)]") || bevy_rs.contains("Component,"), "expected Bevy Component derive");

    // `--ecs boring` -> Boring ECS
    let boring_out = Command::new(env!("CARGO_BIN_EXE_boring"))
        .current_dir(&dir)
        .args(["build", "--ecs", "boring", "--emit-rust", "game.br"])
        .output()
        .expect("failed to build with boring ecs");
    assert!(boring_out.status.success(), "stderr: {}", String::from_utf8_lossy(&boring_out.stderr));
    let boring_rs = String::from_utf8_lossy(&boring_out.stdout);
    assert!(!boring_rs.contains("use bevy::prelude::*;"), "unexpected bevy prelude with --ecs boring");
    assert!(boring_rs.contains("impl Component for Position"), "expected Boring Component impl");
    assert!(boring_rs.contains("pub fn run_ecs_app("), "expected Boring run_ecs_app");

    // `boring.toml` `ecs = "boring"` is honoured in both `run` and `build`,
    // and `--ecs bevy` on CLI overrides `boring.toml`.
    std::fs::write(
        dir.join("boring.toml"),
        "[project]\nname = \"mini\"\nversion = \"0.1.0\"\nmain = \"game.br\"\necs = \"boring\"\n",
    )
    .unwrap();

    let toml_run = Command::new(env!("CARGO_BIN_EXE_boring"))
        .current_dir(&dir)
        .args(["run"])
        .output()
        .expect("failed to run project with ecs=boring");
    assert!(toml_run.status.success(), "stderr: {}", String::from_utf8_lossy(&toml_run.stderr));
    assert_eq!(String::from_utf8_lossy(&toml_run.stdout).trim(), "moved=(1.6, 0.8) score=1 any_enemy=false");

    let toml_build = Command::new(env!("CARGO_BIN_EXE_boring"))
        .current_dir(&dir)
        .args(["build", "--emit-rust"])
        .output()
        .expect("failed to build project with ecs=boring");
    assert!(toml_build.status.success(), "stderr: {}", String::from_utf8_lossy(&toml_build.stderr));
    assert!(!String::from_utf8_lossy(&toml_build.stdout).contains("use bevy::prelude::*;"));

    let override_build = Command::new(env!("CARGO_BIN_EXE_boring"))
        .current_dir(&dir)
        .args(["build", "--ecs", "bevy", "--emit-rust"])
        .output()
        .expect("failed to override ecs=boring with --ecs bevy");
    assert!(override_build.status.success(), "stderr: {}", String::from_utf8_lossy(&override_build.stderr));
    assert!(String::from_utf8_lossy(&override_build.stdout).contains("use bevy::prelude::*;"));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn stdlib_boring_ecs_direct_import_works_in_interpreter() {
    let dir = std::env::temp_dir().join(format!("boring_ecs_stdlib_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("direct.br");
    std::fs::write(
        &file,
        r#"
use boring.ecs.*

struct Pos as Component:
    var float32 x = 0.0
    var float32 y = 0.0

def void main() throws:
    mut world = World()
    let e = world.spawnEmpty()
    let p'shared = Pos(x = 3.0, y = 4.0)
    world.insertComponent(e, "Pos", p)
    let ents = world.queryEntities(["Pos"], [])
    print("entities={ents.count()}")
"#,
    )
    .unwrap();

    let out = Command::new(env!("CARGO_BIN_EXE_boring"))
        .args(["run", file.to_str().unwrap()])
        .output()
        .expect("failed to run boring.ecs direct import");
    assert!(out.status.success(), "stderr: {}", String::from_utf8_lossy(&out.stderr));
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "entities=1");

    let _ = std::fs::remove_dir_all(&dir);
}

const ADVANCED_ECS_PROGRAM: &str = r#"
enum GameState:
    Menu
    Playing

@component
data Item:
    var int val = 0

@resource
data Log:
    var string text = ""

struct Ping as Event:
    int code = 0

@game
data AdvGame:
    string title = "Advanced"

@schedule(Startup)
def init_world():
    commands.spawn((Item(val = 10),))

@schedule(Update)
@after(step_one)
def step_two(mut Log log):
    log.text = "{log.text}2"
    commands.trigger(Ping(code = 42))

@schedule(Update)
def step_one(mut Log log):
    log.text = "{log.text}1"

@schedule(Update)
@state(GameState.Playing)
def only_in_playing(mut Log log):
    log.text = "{log.text}P"

@schedule(Update)
@state(GameState.Menu)
@after(step_two)
def only_in_menu(mut Log log):
    log.text = "{log.text}M"

pub def on_ping(On<Ping> ev, mut Log log):
    log.text = "{log.text}[ping:{ev.event.code}]"

@schedule(PostUpdate)
def check_added(Log log):
    let added_count = query (Item) where added Item
    print("log={log.text} added={added_count.count()}")
"#;

#[test]
fn advanced_ecs_features_work_in_interpreter_and_transpiler() {
    let dir = std::env::temp_dir().join(format!("boring_ecs_adv_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("adv.br");
    std::fs::write(&file, ADVANCED_ECS_PROGRAM).unwrap();

    let interp_out = Command::new(env!("CARGO_BIN_EXE_boring"))
        .args(["run", "--ecs", "boring", file.to_str().unwrap()])
        .output()
        .expect("failed to run advanced ecs in interpreter");
    assert!(interp_out.status.success(), "interp stderr: {}", String::from_utf8_lossy(&interp_out.stderr));
    let interp_stdout = String::from_utf8_lossy(&interp_out.stdout);
    assert_eq!(interp_stdout.trim(), "log=12[ping:42]M added=1");

    let build_out = Command::new(env!("CARGO_BIN_EXE_boring"))
        .current_dir(&dir)
        .args(["build", "--ecs", "boring", "--emit-rust", "adv.br"])
        .output()
        .expect("failed to emit rust for advanced ecs");
    assert!(build_out.status.success(), "build stderr: {}", String::from_utf8_lossy(&build_out.stderr));
    let rs = String::from_utf8_lossy(&build_out.stdout);
    assert!(rs.contains("pub fn __boring_trigger_Ping("), "expected observer dispatcher:\n{rs}");
    assert!(rs.contains("GameState::Menu"), "expected state check:\n{rs}");
    assert!(rs.contains("isAdded"), "expected Added filter:\n{rs}");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn breakout_boring_runs_headless_in_interpreter() {
    let breakout = std::path::Path::new("../breakout-boring/boring/breakout.br");
    if !breakout.exists() {
        return;
    }
    let out = Command::new(env!("CARGO_BIN_EXE_boring"))
        .env("BORING_ECS_FRAMES", "5")
        .args(["run", "--ecs", "boring", breakout.to_str().unwrap()])
        .output()
        .expect("failed to run breakout.br in interpreter");
    assert!(out.status.success(), "stderr: {}", String::from_utf8_lossy(&out.stderr));
}
