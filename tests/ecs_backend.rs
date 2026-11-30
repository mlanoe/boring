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

    // Default (no option) -> Boring
    let default_out = Command::new(env!("CARGO_BIN_EXE_boring"))
        .current_dir(&dir)
        .args(["build", "--emit-rust", "game.br"])
        .output()
        .expect("failed to build with default backend");
    assert!(default_out.status.success(), "stderr: {}", String::from_utf8_lossy(&default_out.stderr));
    let default_rs = String::from_utf8_lossy(&default_out.stdout);
    assert!(!default_rs.contains("use bevy::prelude::*;"), "unexpected bevy prelude in default output");
    assert!(default_rs.contains("impl Component for Position"), "expected Boring Component impl in default output");

    // Explicit `--ecs bevy` -> Bevy
    let bevy_out = Command::new(env!("CARGO_BIN_EXE_boring"))
        .current_dir(&dir)
        .args(["build", "--ecs", "bevy", "--emit-rust", "game.br"])
        .output()
        .expect("failed to build with --ecs bevy");
    assert!(bevy_out.status.success(), "stderr: {}", String::from_utf8_lossy(&bevy_out.stderr));
    let bevy_rs = String::from_utf8_lossy(&bevy_out.stdout);
    assert!(bevy_rs.contains("use bevy::prelude::*;"), "expected bevy prelude with --ecs bevy");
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

// Regression test for a real bug found while porting the sibling `scratch-boring`
// project to `--ecs boring`: a system parameter explicitly declared `mut SomeResource
// paramName` (not the ambient ad hoc `score += 10` resource-by-name sugar) used to be
// bound to a mutable Rust local by `emit_boring_ecs_fn` without that mutability ever
// being registered in Boring's own `fn_current_params`/`fn_current_params_mut`
// bookkeeping — the same bookkeeping the Bevy-backend path (`emit_ecs_fn`) populates
// from `f.params` directly. The result was a false "not declared `mut`" checker error
// on both a `def` method call *and* a field reassignment through such a parameter,
// under `--ecs boring` only (the identical source built with zero errors under the
// default Bevy backend, confirming this was a backend-parity bug, not a source bug).
#[test]
fn mut_resource_param_method_call_and_field_assign_transpile_under_boring_backend() {
    const PROGRAM: &str = r#"
@resource
data Tally:
    var int count = 0

    def bump():
        count += 1

@component
data Marker:
    pass

@game
data MutParamGame:
    string title = "MutParam"

@schedule(Startup)
def setup():
    commands.spawn((Marker(),))

@schedule(Update)
def touch(mut Tally tally):
    tally.bump()
    tally.count += 10
"#;
    let dir = std::env::temp_dir().join(format!("boring_ecs_mut_param_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("game.br");
    std::fs::write(&file, PROGRAM).unwrap();

    let boring_out = Command::new(env!("CARGO_BIN_EXE_boring"))
        .args(["build", "--ecs", "boring", "--emit-rust", file.to_str().unwrap()])
        .output()
        .expect("failed to build with --ecs boring");
    assert!(
        boring_out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&boring_out.stderr)
    );

    // Same source must also build cleanly under the default Bevy backend — both
    // backends should agree, since the parameter genuinely is declared `mut`.
    let bevy_out = Command::new(env!("CARGO_BIN_EXE_boring"))
        .args(["build", "--emit-rust", file.to_str().unwrap()])
        .output()
        .expect("failed to build with default (bevy) backend");
    assert!(
        bevy_out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&bevy_out.stderr)
    );

    let run_out = Command::new(env!("CARGO_BIN_EXE_boring"))
        .env("BORING_ECS_FRAMES", "3")
        .args(["run", "--ecs", "boring", file.to_str().unwrap()])
        .output()
        .expect("failed to run with --ecs boring");
    assert!(run_out.status.success(), "stderr: {}", String::from_utf8_lossy(&run_out.stderr));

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
fn late_insert_via_entity_commands_satisfies_added_filter_same_tick() {
    // `commands.entity(e).insert(X)` used to never mark `X` as "added" in the interpreter
    // (only "changed"), unlike a fresh `commands.spawn((X(),))` or the transpiler's own
    // `World.insertComponent` — so `where added X` never fired after a late insert, even on
    // its very first tick. Fixed by guarding `added_ticks` behind the same "did this entity
    // already have the component" check `World.insertComponent` (stdlib/ecs.br) uses.
    let dir = std::env::temp_dir().join(format!("boring_ecs_late_insert_added_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("li.br");
    std::fs::write(
        &file,
        r#"
@component
data Tracked:
    pass

@component
data Buffed:
    pass

@resource
data SimState:
    var int frame = 0

@game
data LateInsertGame:
    string title = "LI"

@schedule(Startup)
def setup():
    commands.spawn((Tracked(),))

@schedule(Update)
def tick(mut SimState sim):
    sim.frame += 1

@schedule(Update)
@after(tick)
def apply_buff(SimState sim):
    if sim.frame == 2:
        let e = query first (Entity) where Tracked
        commands.entity(e).insert(Buffed())

@schedule(PostUpdate)
def report(SimState sim):
    let newly_buffed = query (Buffed) where added Buffed
    print("f={sim.frame} newly_buffed={newly_buffed.count()}")
"#,
    )
    .unwrap();

    let out = Command::new(env!("CARGO_BIN_EXE_boring"))
        .env("BORING_ECS_FRAMES", "3")
        .args(["run", "--ecs", "boring", file.to_str().unwrap()])
        .output()
        .expect("failed to run late-insert-added sim");
    assert!(out.status.success(), "stderr: {}", String::from_utf8_lossy(&out.stderr));
    let stdout = String::from_utf8_lossy(&out.stdout);
    let lines: Vec<&str> = stdout.lines().map(|l| l.trim()).filter(|l| !l.is_empty()).collect();
    assert_eq!(
        lines,
        vec!["f=1 newly_buffed=0", "f=2 newly_buffed=1", "f=3 newly_buffed=0"]
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn despawn_via_entity_commands_removes_entity_from_later_queries() {
    // `commands.entity(e).despawn()` on an entity captured from a `query first` fetch (rather
    // than from a `for entity, ...:` loop binder, the only shape exercised elsewhere) — checks
    // the despawned entity stops matching any query the very next frame, while a second,
    // untouched entity is unaffected throughout.
    let dir = std::env::temp_dir().join(format!("boring_ecs_despawn_entity_cmd_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("de.br");
    std::fs::write(
        &file,
        r#"
@component
data Tracked:
    pass

@component
data Doomed:
    pass

@resource
data SimState:
    var int frame = 0

@game
data DespawnGame:
    string title = "DE"

@schedule(Startup)
def setup():
    commands.spawn((Tracked(), Doomed()))
    commands.spawn((Tracked(),))

@schedule(Update)
def tick(mut SimState sim):
    sim.frame += 1

@schedule(Update)
@after(tick)
def reap(SimState sim):
    if sim.frame == 1:
        let e = query first (Entity) where Doomed
        commands.entity(e).despawn()

@schedule(PostUpdate)
def report(SimState sim):
    let alive = query (Tracked) where Tracked
    print("f={sim.frame} alive={alive.count()}")
"#,
    )
    .unwrap();

    let out = Command::new(env!("CARGO_BIN_EXE_boring"))
        .env("BORING_ECS_FRAMES", "3")
        .args(["run", "--ecs", "boring", file.to_str().unwrap()])
        .output()
        .expect("failed to run despawn-via-entity-commands sim");
    assert!(out.status.success(), "stderr: {}", String::from_utf8_lossy(&out.stderr));
    let stdout = String::from_utf8_lossy(&out.stdout);
    let lines: Vec<&str> = stdout.lines().map(|l| l.trim()).filter(|l| !l.is_empty()).collect();
    assert_eq!(
        lines,
        vec!["f=1 alive=1", "f=2 alive=1", "f=3 alive=1"]
    );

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

#[test]
fn deterministic_multiframe_input_and_collision_simulation() {
    let dir = std::env::temp_dir().join(format!("boring_ecs_sim_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("sim.br");
    std::fs::write(
        &file,
        r#"
@component
data Ball:
    pass

@component
data Brick:
    pass

@component
data Pos:
    var float x = 0.0
    var float y = 0.0

@component
data Vel:
    var float dx = 0.0
    var float dy = 0.0

@resource
data SimState:
    var int frame = 0
    var int score = 0
    var int collisions = 0

struct Hit as Event:
    pass

@game
data SimGame:
    string title = "Sim"

@schedule(Startup)
def setup():
    commands.spawn((Ball(), Pos(x = 0.0, y = 0.0), Vel(dx = 0.0, dy = 0.0)))
    commands.spawn((Brick(), Pos(x = 0.0, y = 4.0)))

@schedule(Update)
def drive_input(mut SimState sim):
    sim.frame += 1
    if sim.frame == 1:
        input.press(KeyCode.Space)
    if sim.frame == 2:
        input.release(KeyCode.Space)

@schedule(Update)
@after(drive_input)
def launch_and_move(SimState sim, mut Vel v, mut Pos p) where Ball:
    let jp = input.justPressed(KeyCode.Space)
    let held = input.pressed(KeyCode.Space)
    if sim.frame == 1:
        assert(jp)
        assert(held)
        v.dy = 100.0
    if sim.frame == 2:
        assert(!jp)
        assert(!held)
    p.x += v.dx * time.delta
    p.y += v.dy * time.delta

@schedule(Update)
@after(launch_and_move)
def collide(mut SimState sim):
    mut ball_v = query single (mut Vel) where Ball
    let ball_p = query single (Pos) where Ball
    for entity, Pos bp where Brick:
        if (ball_p.y - bp.y).abs() < 1.5:
            commands.entity(entity).despawn()
            commands.trigger(Hit())
            sim.score += 1
            ball_v.dy = -ball_v.dy

pub def on_hit(On<Hit> ev, mut SimState sim):
    sim.collisions += 1

@schedule(PostUpdate)
def report(SimState sim):
    let v = query single (Vel) where Ball
    let any_brick = query any where Brick
    print("f={sim.frame} score={sim.score} hits={sim.collisions} vy={v.dy:.1} brick={any_brick}")
"#,
    )
    .unwrap();

    let out = Command::new(env!("CARGO_BIN_EXE_boring"))
        .env("BORING_ECS_FRAMES", "3")
        .args(["run", "--ecs", "boring", file.to_str().unwrap()])
        .output()
        .expect("failed to run deterministic sim");
    assert!(out.status.success(), "stderr: {}", String::from_utf8_lossy(&out.stderr));
    let stdout = String::from_utf8_lossy(&out.stdout);
    let lines: Vec<&str> = stdout.lines().map(|l| l.trim()).filter(|l| !l.is_empty()).collect();
    assert_eq!(
        lines,
        vec![
            "f=1 score=0 hits=0 vy=100.0 brick=true",
            "f=2 score=1 hits=1 vy=-100.0 brick=false",
            "f=3 score=1 hits=1 vy=-100.0 brick=false",
        ]
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn mutable_first_any_and_nested_query_fetches_write_back() {
    // `query single (mut T)` at the top level of a system body already wrote its
    // mutation back to `__world`; `query first`/`query any` did not, and neither did
    // a `query single/first/any (mut T)` fetch declared inside a nested `if` block —
    // both mutations were silently dropped. Exercises all three gaps together.
    let dir = std::env::temp_dir().join(format!("boring_ecs_fetch_writeback_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("wb.br");
    std::fs::write(
        &file,
        r#"
@component
data TrackedA:
    pass

@component
data TrackedB:
    pass

@component
data TrackedC:
    pass

@component
data CounterA:
    var int n = 0

@component
data CounterB:
    var int n = 0

@component
data CounterC:
    var int n = 0

@resource
data SimState:
    var int frame = 0

@game
data WBGame:
    string title = "WB"

@schedule(Startup)
def setup():
    commands.spawn((TrackedA(), CounterA(n = 0)))
    commands.spawn((TrackedB(), CounterB(n = 0)))
    commands.spawn((TrackedC(), CounterC(n = 0)))

@schedule(Update)
def tick(mut SimState sim):
    sim.frame += 1

@schedule(Update)
@after(tick)
def bump_first(mut SimState sim):
    mut a = query first (mut CounterA) where TrackedA
    a.n += 1

@schedule(Update)
@after(tick)
def bump_any(mut SimState sim):
    mut b = query any (mut CounterB) where TrackedB
    b.n += 1

@schedule(Update)
@after(tick)
def bump_nested(SimState sim):
    if sim.frame >= 2:
        mut c = query first (mut CounterC) where TrackedC
        c.n += 1

@schedule(PostUpdate)
def report(SimState sim):
    let a = query single (CounterA) where TrackedA
    let b = query single (CounterB) where TrackedB
    let c = query single (CounterC) where TrackedC
    print("f={sim.frame} a={a.n} b={b.n} c={c.n}")
"#,
    )
    .unwrap();

    let out = Command::new(env!("CARGO_BIN_EXE_boring"))
        .env("BORING_ECS_FRAMES", "3")
        .args(["run", "--ecs", "boring", file.to_str().unwrap()])
        .output()
        .expect("failed to run fetch-writeback sim");
    assert!(out.status.success(), "stderr: {}", String::from_utf8_lossy(&out.stderr));
    let stdout = String::from_utf8_lossy(&out.stdout);
    let lines: Vec<&str> = stdout.lines().map(|l| l.trim()).filter(|l| !l.is_empty()).collect();
    assert_eq!(
        lines,
        vec![
            "f=1 a=1 b=1 c=0",
            "f=2 a=2 b=2 c=1",
            "f=3 a=3 b=3 c=2",
        ]
    );

    // The interpreter above (`boring run`) never exercises the transpiler's own write-back
    // codegen (`Transpiler::collect_ecs_fetch_writebacks`/`emit_ecs_fetch_writebacks`) — only
    // `boring build` does. Check the generated Rust directly: each of the three bodies must
    // capture its matched entity (`__wbe_<let name>`) once and `insertComponent` its mutated
    // counter straight through it (no re-query), and `bump_nested`'s write-back must land
    // *inside* the `if` block (same scope as the `let`), not after it.
    let build_out = Command::new(env!("CARGO_BIN_EXE_boring"))
        .current_dir(&dir)
        .args(["build", "--ecs", "boring", "--emit-rust", "wb.br"])
        .output()
        .expect("failed to emit rust for fetch-writeback sim");
    assert!(build_out.status.success(), "build stderr: {}", String::from_utf8_lossy(&build_out.stderr));
    let rs = String::from_utf8_lossy(&build_out.stdout);
    for (fn_name, let_name, ty) in [
        ("bump_first", "a", "CounterA"),
        ("bump_any", "b", "CounterB"),
        ("bump_nested", "c", "CounterC"),
    ] {
        let fn_start = rs.find(&format!("pub fn {fn_name}(")).unwrap_or_else(|| panic!("missing fn {fn_name}:\n{rs}"));
        let fn_end = rs[fn_start..].find("\n}\n").map(|i| fn_start + i).unwrap_or(rs.len());
        let fn_src = &rs[fn_start..fn_end];
        assert!(
            fn_src.contains(&format!("let __wbe_{let_name} = ")),
            "{fn_name} should capture its matched entity once:\n{fn_src}"
        );
        assert!(
            fn_src.contains(&format!("insertComponent(&__wbe_{let_name}, Arc::<str>::from(\"{ty}\")")),
            "{fn_name} should write {ty} back to __world through its captured entity:\n{fn_src}"
        );
    }
    let nested_start = rs.find("pub fn bump_nested(").expect("missing fn bump_nested");
    let nested_src = &rs[nested_start..];
    let if_pos = nested_src.find("if (sim.frame").expect("missing nested if in bump_nested");
    let writeback_pos = nested_src.find("insertComponent(&__wbe_c, Arc::<str>::from(\"CounterC\")").expect("missing CounterC writeback");
    let if_close_pos = nested_src[if_pos..].find("\n    }\n").map(|i| if_pos + i).unwrap_or(nested_src.len());
    assert!(
        writeback_pos > if_pos && writeback_pos < if_close_pos,
        "CounterC write-back must be inside the nested `if` block, same scope as the `let`:\n{nested_src}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn writeback_never_requeries_even_when_a_second_entity_would_also_match() {
    // The write-back used to re-run the SAME query (`with`/`without` from the fetch's own
    // `where` clause) to find where to write a mutated component back — if a second entity
    // started matching that same query between the fetch and the write-back (spawned, or
    // simply always present), the re-query could silently write to the wrong entity instead of
    // the one actually fetched. Fixed by capturing the entity once, at the fetch, and reusing
    // it directly for the write-back — never re-querying. Two `Tracked` entities exist up
    // front here specifically so a re-query (`query first ... where Tracked`) would not
    // reliably land back on the one `bump` actually fetched.
    let dir = std::env::temp_dir().join(format!("boring_ecs_writeback_no_requery_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("nr.br");
    std::fs::write(
        &file,
        r#"
@component
data Tracked:
    pass

@component
data Counter:
    var int n = 0

@resource
data SimState:
    var int frame = 0

@game
data NoRequeryGame:
    string title = "NR"

@schedule(Startup)
def setup():
    commands.spawn((Tracked(), Counter(n = 0)))
    commands.spawn((Tracked(), Counter(n = 100)))

@schedule(Update)
def tick(mut SimState sim):
    sim.frame += 1

@schedule(Update)
@after(tick)
def bump():
    mut c = query first (mut Counter) where Tracked
    c.n += 1

@schedule(PostUpdate)
def report(SimState sim):
    let counters = query all (Counter) where Tracked
    print("f={sim.frame} c0={counters[0].n} c1={counters[1].n}")
"#,
    )
    .unwrap();

    let out = Command::new(env!("CARGO_BIN_EXE_boring"))
        .env("BORING_ECS_FRAMES", "3")
        .args(["run", "--ecs", "boring", file.to_str().unwrap()])
        .output()
        .expect("failed to run no-requery write-back sim");
    assert!(out.status.success(), "stderr: {}", String::from_utf8_lossy(&out.stderr));
    let stdout = String::from_utf8_lossy(&out.stdout);
    let lines: Vec<&str> = stdout.lines().map(|l| l.trim()).filter(|l| !l.is_empty()).collect();
    // `query first` always resolves to the lowest-index `Tracked` entity (counter 0 here),
    // on both the interpreter path above and the transpiler path checked below — so the
    // mutation must land only on it, every frame, never touching the second counter (100).
    assert_eq!(
        lines,
        vec!["f=1 c0=1 c1=100", "f=2 c0=2 c1=100", "f=3 c0=3 c1=100"]
    );

    // The interpreter above never exercises the transpiler's own write-back codegen (mutations
    // on a live `Rc<RefCell<_>>`-backed component in the interpreter persist without any
    // explicit write-back step at all) — only `boring build` does. Check the generated Rust
    // directly: `bump` must capture its entity once (`__wbe_c`) and write back through it
    // directly, with no second `queryEntities` call.
    let build_out = Command::new(env!("CARGO_BIN_EXE_boring"))
        .current_dir(&dir)
        .args(["build", "--ecs", "boring", "--emit-rust", "nr.br"])
        .output()
        .expect("failed to emit rust for no-requery sim");
    assert!(build_out.status.success(), "build stderr: {}", String::from_utf8_lossy(&build_out.stderr));
    let rs = String::from_utf8_lossy(&build_out.stdout);
    let fn_start = rs.find("pub fn bump(").expect("missing fn bump");
    let fn_end = rs[fn_start..].find("\n}\n").map(|i| fn_start + i).unwrap_or(rs.len());
    let fn_src = &rs[fn_start..fn_end];
    assert_eq!(
        fn_src.matches("queryEntities(").count(),
        1,
        "bump should query exactly once (fetch only, no second query for write-back):\n{fn_src}"
    );
    assert!(
        fn_src.contains("insertComponent(&__wbe_c, Arc::<str>::from(\"Counter\")"),
        "bump should write Counter back through its captured entity:\n{fn_src}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

const REQUIRE_PROGRAM: &str = r#"
@component
data Transform:
    var float x = 0.0

@component
data Collider:
    pass

@require(Transform, Collider)
@component
data Wall:
    pass

@schedule(Startup)
def setup():
    commands.spawn((Wall(),))

@schedule(PostUpdate)
def report():
    let w = query single (Transform) where Wall
    let c = query any where Collider
    print("x={w.x} collider={c}")
"#;

#[test]
fn query_single_distinguishes_no_match_from_multi_match_panics() {
    // `query single (mut T)` used to panic with the SAME `assert_eq!` message whether zero or
    // several entities matched, unlike the interpreter (which already has two distinct
    // messages). Compiled code now matches: one panic for "no matching entity", a different
    // one for "found multiple" — checked directly in the generated Rust.
    let dir = std::env::temp_dir().join(format!("boring_ecs_single_messages_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("sg.br");
    std::fs::write(
        &file,
        r#"
@component
data Tracked:
    pass

@game
data SingleMsgGame:
    string title = "SG"

@schedule(Update)
def check():
    let t = query single (Tracked) where Tracked
    print("{t}")
"#,
    )
    .unwrap();

    let build_out = Command::new(env!("CARGO_BIN_EXE_boring"))
        .current_dir(&dir)
        .args(["build", "--ecs", "boring", "--emit-rust", "sg.br"])
        .output()
        .expect("failed to emit rust for single-message check");
    assert!(build_out.status.success(), "build stderr: {}", String::from_utf8_lossy(&build_out.stderr));
    let rs = String::from_utf8_lossy(&build_out.stdout);
    assert!(
        rs.contains("query single: no matching entity found"),
        "expected a distinct no-match message:\n{rs}"
    );
    assert!(
        rs.contains("query single: expected at most one matching entity, found multiple"),
        "expected a distinct multi-match message:\n{rs}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn require_attribute_auto_inserts_missing_components_on_both_backends() {
    // `@require(Transform, Collider)` on a `@component` replaces the old hardcoded
    // Mesh2d/Sprite/Camera2d/Wall -> Transform/Collider check in emit_expr.rs: spawning
    // `(Wall(),)` alone must still end up with Transform and Collider too, driven by the
    // declared attribute instead of a name the transpiler used to hardcode.
    let dir = std::env::temp_dir().join(format!("boring_ecs_require_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("req.br");
    std::fs::write(&file, REQUIRE_PROGRAM).unwrap();

    // Interpreter (`boring run`) — confirms the spawned entity really carries both
    // auto-inserted components, not just that the generated Rust mentions them.
    let interp_out = Command::new(env!("CARGO_BIN_EXE_boring"))
        .args(["run", "--ecs", "boring", file.to_str().unwrap()])
        .output()
        .expect("failed to run require program in interpreter");
    assert!(interp_out.status.success(), "interp stderr: {}", String::from_utf8_lossy(&interp_out.stderr));
    assert_eq!(String::from_utf8_lossy(&interp_out.stdout).trim(), "x=0 collider=true");

    // `--ecs boring` transpiler: generalized `component_requires` lookup (emit_expr.rs).
    let boring_build = Command::new(env!("CARGO_BIN_EXE_boring"))
        .current_dir(&dir)
        .args(["build", "--ecs", "boring", "--emit-rust", "req.br"])
        .output()
        .expect("failed to build require program (boring backend)");
    assert!(boring_build.status.success(), "build stderr: {}", String::from_utf8_lossy(&boring_build.stderr));
    let boring_rs = String::from_utf8_lossy(&boring_build.stdout);
    assert!(
        boring_rs.contains("insertComponent(&__e, Arc::<str>::from(\"Transform\")")
            && boring_rs.contains("insertComponent(&__e, Arc::<str>::from(\"Collider\")"),
        "expected Transform and Collider auto-inserted on spawn:\n{boring_rs}"
    );

    // `--ecs bevy`: real Bevy's own native `#[require(...)]`, emitted verbatim.
    let bevy_build = Command::new(env!("CARGO_BIN_EXE_boring"))
        .current_dir(&dir)
        .args(["build", "--ecs", "bevy", "--emit-rust", "req.br"])
        .output()
        .expect("failed to build require program (bevy backend)");
    assert!(bevy_build.status.success(), "build stderr: {}", String::from_utf8_lossy(&bevy_build.stderr));
    let bevy_rs = String::from_utf8_lossy(&bevy_build.stdout);
    assert!(bevy_rs.contains("#[require(Transform, Collider)]"), "expected native Bevy #[require(...)]:\n{bevy_rs}");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn require_attribute_rejected_without_component() {
    let dir = std::env::temp_dir().join(format!("boring_ecs_require_bad_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("bad.br");
    std::fs::write(
        &file,
        r#"
@require(Transform)
pub struct NotAComponent:
    pass
"#,
    )
    .unwrap();

    let out = Command::new(env!("CARGO_BIN_EXE_boring"))
        .args(["build", "--ecs", "boring", "--emit-rust", file.to_str().unwrap()])
        .output()
        .expect("failed to run boring build");
    assert!(!out.status.success(), "expected a checker error, got success");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("`@require` is only legal on a `@component` type"), "stderr: {stderr}");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn ecs_2d_render_draws_sprites_and_circles_to_framebuffer() {
    let dir = std::env::temp_dir().join(format!("boring_ecs_render2d_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("render2d.br");
    std::fs::write(
        &file,
        r#"
@game
data RenderTest:
    int width = 100
    int height = 100
    Color clear_color = Color.srgb(0.0, 0.0, 0.0)

@schedule(Startup)
def setup():
    commands.spawn((
        Sprite.from_color(Color.srgb(1.0, 0.0, 0.0), Vec2.ONE),
        Transform(translation = Vec3(x = 0.0, y = 0.0, z = 0.0), scale = Vec3(x = 20.0, y = 20.0, z = 1.0), _),
    ))
    commands.spawn((
        Mesh2d(mesh = Handle<Mesh>(id = 1)),
        Transform(translation = Vec3(x = 30.0, y = 0.0, z = 1.0), scale = Vec3(x = 10.0, y = 10.0, z = 1.0), _),
    ))
    commands.spawn((
        Text.new("I"),
        TextColor(color = Color.srgb(0.0, 1.0, 0.0)),
        Node(position_type = PositionType.Absolute, top = Val.Px(10.0), left = Val.Px(10.0)),
    ))

@schedule(Update)
def check_fb(Framebuffer fb):
    if fb.pixels.count() > 0:
        let bg = fb.pixelAt(5, 5)
        let rect_px = fb.pixelAt(50, 50)
        let circle_px = fb.pixelAt(80, 50)
        let text_px = fb.pixelAt(14, 10)
        print("bg={bg} rect={rect_px} circle={circle_px} text={text_px}")
"#,
    )
    .unwrap();

    let out = Command::new(env!("CARGO_BIN_EXE_boring"))
        .env("BORING_ECS_FRAMES", "2")
        .env("BORING_ECS_RENDER", "1")
        .args(["run", "--ecs", "boring", file.to_str().unwrap()])
        .output()
        .expect("failed to run render2d in interpreter");
    assert!(out.status.success(), "stderr: {}", String::from_utf8_lossy(&out.stderr));
    let stdout = String::from_utf8_lossy(&out.stdout);
    let bg = 0xFF000000u32;
    let red = 0xFFFF0000u32;
    let circle_col = 0xFFFF8080u32;
    let green = 0xFF00FF00u32;
    assert_eq!(stdout.trim(), format!("bg={bg} rect={red} circle={circle_col} text={green}"));

    let ppm_path = dir.join("render2d_ecs_screen.ppm");
    assert!(ppm_path.is_file(), "expected PPM output at {}", ppm_path.display());

    let build_out = Command::new(env!("CARGO_BIN_EXE_boring"))
        .current_dir(&dir)
        .args(["build", "--ecs", "boring", "--emit-rust", "render2d.br"])
        .output()
        .expect("failed to emit rust for render2d");
    assert!(build_out.status.success(), "stderr: {}", String::from_utf8_lossy(&build_out.stderr));
    let rs = String::from_utf8_lossy(&build_out.stdout);
    assert!(rs.contains("pub fn render_ecs_2d("), "expected render_ecs_2d in transpiled code");

    // Verify `--window` emits `run_ecs_window` and adds `winit` + `softbuffer` to `Cargo.toml`.
    let win_dir = dir.join("win_out");
    let win_out = Command::new(env!("CARGO_BIN_EXE_boring"))
        .current_dir(&dir)
        .args(["build", "--ecs", "boring", "--window", "--output-dir", win_dir.to_str().unwrap(), "render2d.br"])
        .output()
        .expect("failed to build windowed ecs");
    assert!(win_out.status.success(), "stderr: {}", String::from_utf8_lossy(&win_out.stderr));
    let win_rs = std::fs::read_to_string(win_dir.join("src/main.rs")).unwrap();
    assert!(win_rs.contains("pub fn run_ecs_window("), "expected run_ecs_window");
    assert!(win_rs.contains("run_ecs_window(&mut app);"), "expected main to call run_ecs_window");
    let win_cargo = std::fs::read_to_string(win_dir.join("Cargo.toml")).unwrap();
    assert!(win_cargo.contains("winit = \"0.28\""), "expected winit dep:\n{win_cargo}");
    assert!(win_cargo.contains("softbuffer = \"0.3\""), "expected softbuffer dep:\n{win_cargo}");

    let _ = std::fs::remove_dir_all(&dir);
}

// Regression test for two silent losses of stdlib codegen under `--ecs boring` that only a
// real `cargo build` of `breakout-boring` caught (the sibling-project tests below skip in a
// git worktree, so this one needs no sibling):
//  - the hardcoded `Vec2::ONE` / `Mul<f32> for Vec2` injection is guarded on the real
//    stdlib `Vec2`'s `float32` fields (so a user's own float-fielded `Vec2` is left alone), but
//    the stdlib's field types reach that guard as `Named("float32")`, which a strict
//    `Type::Float32` match never accepted: E0599 `Vec2::ONE`, E0369 `Vec2 * f32`.
//  - a component only ever mentioned inside a trailing-block `Entity(..., X(), ...):` call
//    (`ExprKind::TrailingArrayBlock` when `infer_ecs_components` runs, before the block is
//    desugared into a plain `Call`) was never inferred as a component: E0277 `X: Component`.
#[test]
fn stdlib_vec2_constants_and_trailing_block_entity_components_under_boring_backend() {
    let dir = std::env::temp_dir().join(format!("boring_ecs_stdlib_guards_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("game.br");
    std::fs::write(
        &file,
        r#"
data Marker:
    pass

data Child:
    pass

let root = Entity(Marker()):
    Entity(Child())

@game
data G:
    string title = "g"
"#,
    )
    .unwrap();

    let out = Command::new(env!("CARGO_BIN_EXE_boring"))
        .current_dir(&dir)
        .args(["build", "--ecs", "boring", "--emit-rust", "game.br"])
        .output()
        .expect("failed to build with --ecs boring");
    assert!(out.status.success(), "stderr: {}", String::from_utf8_lossy(&out.stderr));
    let rs = String::from_utf8_lossy(&out.stdout);
    assert!(rs.contains("impl Vec2 { pub const ONE: Vec2"), "stdlib Vec2 lost its ONE constant");
    assert!(rs.contains("impl std::ops::Mul<f32> for Vec2"), "stdlib Vec2 lost its Mul<f32> impl");
    assert!(rs.contains("impl Component for Marker {}"), "component used only in a trailing-block Entity(...) not inferred");
    assert!(rs.contains("impl Component for Child {}"), "component in the nested child Entity(...) not inferred");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn breakout_boring_window_transpiles_cleanly() {
    let breakout_src = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .join("breakout-boring/boring/breakout.br");
    // `CARGO_MANIFEST_DIR`'s parent is only the real sibling-projects root in an
    // ordinary checkout — inside a git worktree (`.claude/worktrees/<name>`) it
    // resolves one level too shallow, so skip rather than hard-fail there, same
    // as `breakout_boring_runs_headless_in_interpreter` above.
    if !breakout_src.exists() {
        return;
    }

    let dir = std::env::temp_dir().join("boring_ecs_breakout_win_test");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let out = Command::new(env!("CARGO_BIN_EXE_boring"))
        .args([
            "build",
            "--ecs",
            "boring",
            "--window",
            "--output-dir",
            dir.to_str().unwrap(),
            breakout_src.to_str().unwrap(),
        ])
        .output()
        .expect("failed to build breakout with --ecs boring --window");
    assert!(out.status.success(), "stderr: {}", String::from_utf8_lossy(&out.stderr));

    let main_rs = std::fs::read_to_string(dir.join("src/main.rs")).unwrap();
    assert!(main_rs.contains("pub fn run_ecs_window("), "expected run_ecs_window");
    assert!(main_rs.contains("pub fn render_ecs_2d("), "expected render_ecs_2d");
    // `breakout.br` declares its ball/paddle/walls as declarative `let ball = Entity(...)`
    // Startup entities (no `spawn_ball` function any more); `spawn_bricks` is still a real
    // `@schedule(Startup)` function and `__e_ball` is the declarative entity's spawn block.
    assert!(main_rs.contains("pub fn spawn_bricks("), "expected spawn_bricks");
    assert!(main_rs.contains("let __e_ball = "), "expected the declarative `ball` Startup entity");
    assert!(main_rs.contains("pub fn play_collision_sound("), "expected play_collision_sound");

    let ecs_rs = std::fs::read_to_string(dir.join("src/ecs.rs")).unwrap();
    assert!(ecs_rs.contains("pub struct Framebuffer"), "expected Framebuffer in ecs.rs");
    assert!(ecs_rs.contains("impl Vec2 { pub const ONE: Vec2"), "expected Vec2::ONE");

    let _ = std::fs::remove_dir_all(&dir);
}

// Strictly stronger than `breakout_boring_window_transpiles_cleanly` above: that test
// only checks the generated Rust *text* for expected substrings, which would stay green
// even if the generated code didn't actually compile. This one runs a real `cargo build`
// (via `boring build --ecs boring --window --compile`) against the real sibling
// `breakout-boring` project's own source, proving the whole game — including its
// `AssetServer`/`Handle<AudioSource>`/`Assets<Mesh>`/`Assets<ColorMaterial>`/`AudioPlayer`
// usage, all backed by `stdlib/ecs.br`'s headless stubs rather than real Bevy — compiles
// end to end with zero `bevy`/`bevy_ecs` dependency (confirmed via `cargo build`, no
// network access needed beyond the generated `winit`/`softbuffer` deps already proven by
// `windowed_2d_render_build_adds_window_deps` above).
#[test]
fn breakout_boring_window_compiles_with_cargo() {
    let breakout_src = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .join("breakout-boring/boring/breakout.br");
    if !breakout_src.exists() {
        return;
    }

    let dir = std::env::temp_dir().join("boring_ecs_breakout_win_compile_test");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let out = Command::new(env!("CARGO_BIN_EXE_boring"))
        .args([
            "build",
            "--ecs",
            "boring",
            "--window",
            "--compile",
            "--output-dir",
            dir.to_str().unwrap(),
            breakout_src.to_str().unwrap(),
        ])
        .output()
        .expect("failed to build+compile breakout with --ecs boring --window --compile");
    assert!(out.status.success(), "stderr: {}", String::from_utf8_lossy(&out.stderr));

    let cargo_toml = std::fs::read_to_string(dir.join("Cargo.toml")).unwrap();
    assert!(!cargo_toml.contains("bevy"), "expected zero bevy dependency:\n{cargo_toml}");

    let _ = std::fs::remove_dir_all(&dir);
}

// Regression test for the real sibling `scratch-boring` project (11k lines) against
// `--ecs boring`. A real `cargo build` of it still fails (it needs real raster image/
// texture compositing and real audio playback, neither of which this 2D-flat-color-only
// software backend provides — a separate, much larger gap than anything fixed here), but
// the checker/transpile pass itself — found, while investigating this, to hit a cluster
// of real backend-parity bugs despite building clean under the default Bevy backend —
// must succeed with zero errors. Each bug below was found via this exact project and is
// also covered by its own minimal standalone repro further down in this file; this test
// is the strong, low-maintenance guard that the whole combination keeps working together
// on real, independently-authored source, the same role `breakout_boring_window_
// transpiles_cleanly` above plays for breakout-boring:
//   - a `mut Resource param`/`mut Component param` system parameter's mutability wasn't
//     registered in Boring's own checker bookkeeping (`emit_boring_ecs_fn`'s own fix,
//     committed separately — see `mut_resource_param_method_call_and_field_assign_
//     transpile_under_boring_backend` below).
//   - `EcsContext` (ambient resource bundling for a non-system helper function, e.g.
//     `step_thread`) was Bevy-only in three different ways: the struct definition itself,
//     `&*res_x`-style deref at the call site (Boring's own resource locals are plain
//     owned values, never a `Res<T>`/`ResMut<T>` wrapper), and a missing resource-binding
//     bridge for a caller that never reads an EcsContext-bundled resource itself.
//   - an enum-typed component (`Visibility`-style, `enum X as Component:`) got a real
//     `E0119` conflicting-impl error from two pre-existing, already-correct generic
//     mechanisms both firing for the same type.
//   - `.pointee` (Boring's dereference sugar for an opaque external `Mut<T>`-shaped Bevy
//     guard) unconditionally emitted `*expr`, breaking a `mut ComponentType param`
//     reassigned wholesale — under `--ecs boring`, such a parameter is always a plain
//     owned local, never a real reference.
#[test]
fn scratch_boring_transpiles_cleanly_under_boring_backend() {
    let scratch_src = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .join("scratch-boring/boring/scratch.br");
    if !scratch_src.exists() {
        return;
    }

    let dir = std::env::temp_dir().join("boring_ecs_scratch_transpile_test");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let out = Command::new(env!("CARGO_BIN_EXE_boring"))
        .args([
            "build",
            "--ecs",
            "boring",
            "--output-dir",
            dir.to_str().unwrap(),
            scratch_src.to_str().unwrap(),
        ])
        .output()
        .expect("failed to build scratch-boring with --ecs boring");
    assert!(out.status.success(), "stderr: {}", String::from_utf8_lossy(&out.stderr));

    let _ = std::fs::remove_dir_all(&dir);
}

// Minimal standalone repro for the `EcsContext` bridge fix above: `touch_vars` never reads
// `Vars` itself, but it calls `helper`, which needs the ambient `EcsContext` — without the
// `needs_ecs_context` bridge in `emit_boring_ecs_fn`, `touch_vars` never bound its own
// `res_vars` local, producing a real "cannot find value `res_vars`" compile error building
// the `&mut EcsContext { vars: &mut res_vars }` argument to `helper`.
#[test]
fn ecs_context_bridges_transitive_resource_need_under_boring_backend() {
    // Same shape as `transpiler::tests::test_ecs_context_local_provider_stops_propagation`
    // (which only ever runs under the default Bevy backend) — `touch_vars` never reads
    // `Vars` itself, but calls `step_thread`, which needs the ambient `EcsContext` via
    // `ecs.resource.vars...`. Without the `needs_ecs_context` bridge in
    // `emit_boring_ecs_fn`, `touch_vars` never bound its own `res_vars` local, producing a
    // real "cannot find value `res_vars`" compile error building the
    // `&mut EcsContext { vars: &mut res_vars }` argument to `step_thread` — found via
    // scratch-boring's own `step_thread`/`run_pending_threads` (same real pattern).
    const PROGRAM: &str = r#"
@resource
data Vars:
    [int] globals

    def void set(int slot, int val):
        self.globals[slot] = val

def step_thread(int slot):
    ecs.resource.vars.set(slot, 42)

def touch_vars():
    step_thread(0)
"#;
    let dir = std::env::temp_dir().join(format!("boring_ecs_context_bridge_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("game.br");
    std::fs::write(&file, PROGRAM).unwrap();

    let out = Command::new(env!("CARGO_BIN_EXE_boring"))
        .args(["build", "--ecs", "boring", "--emit-rust", file.to_str().unwrap()])
        .output()
        .expect("failed to build with --ecs boring");
    assert!(out.status.success(), "stderr: {}", String::from_utf8_lossy(&out.stderr));
    let rs = String::from_utf8_lossy(&out.stdout);
    assert!(rs.contains("pub struct EcsContext"), "expected EcsContext struct:\n{rs}");
    assert!(rs.contains("fn touch_vars(ecs: &mut EcsContext)"), "expected touch_vars to need ecs:\n{rs}");

    let _ = std::fs::remove_dir_all(&dir);
}

// Minimal standalone repro for the enum-as-Component (`E0119` duplicate impl) fix: a
// `Visibility`-style unit enum declared `as Component` used as a real system parameter,
// reassigned wholesale through `.pointee` (the other fix this exercises together, since
// that's the exact shape scratch-boring's own `Visibility`/`Text2d` usage takes).
#[test]
fn enum_component_and_pointee_reassign_transpile_under_boring_backend() {
    const PROGRAM: &str = r#"
@derive(Debug, Clone, Copy, PartialEq, Eq)
enum Flag as Component:
    Off
    On

@component
data Marker:
    pass

@game
data FlagGame:
    string title = "FlagGame"

@schedule(Startup)
def setup():
    commands.spawn((Marker(), Flag.Off))

@schedule(Update)
def toggle(mut Flag flag):
    flag.pointee = Flag.On
"#;
    let dir = std::env::temp_dir().join(format!("boring_ecs_enum_component_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("game.br");
    std::fs::write(&file, PROGRAM).unwrap();

    let out = Command::new(env!("CARGO_BIN_EXE_boring"))
        .args(["build", "--ecs", "boring", "--compile", "--output-dir", dir.join("out").to_str().unwrap(), file.to_str().unwrap()])
        .output()
        .expect("failed to build+compile with --ecs boring --compile");
    assert!(out.status.success(), "stderr: {}", String::from_utf8_lossy(&out.stderr));

    let _ = std::fs::remove_dir_all(&dir);
}

// Regression test for `ButtonInput<T>` genericization (stdlib/ecs.br) + the `MouseButton`
// enum it unlocks, both needed to port the sibling `scratch-boring` project's mouse-input
// systems to `--ecs boring` (real Bevy keeps keyboard/mouse as two distinct
// `ButtonInput<KeyCode>`/`ButtonInput<MouseButton>` resources). This hit what looked like a
// real language limitation at first — a generic struct's own method couldn't call any method
// on its type parameter `T`, not even built-in `Display`/`Debug` via string interpolation
// (`"{key}"`/`"{key:?}"`, which need `T: Display`/`T: Debug`) — but turned out to already be
// solved: `<T as Trait>` (docs/book.md's "Qualifier parameters" chapter, `struct S<T as
// Drawable>`) bounds a struct's own type parameter exactly like this, already fully
// implemented (`parser/mod.rs`'s `parse_type_params`, `helpers.rs`'s
// `type_params_impl_bounded_str`) — nobody had tried it for this case before. `ButtonInput<T
// as Debug>` plus `"{key:?}"` (instead of the old KeyCode-only `.keyName()`) is all stdlib/
// ecs.br needed; every Boring-declared enum gets `#[derive(Debug)]` by default, and a plain
// fieldless enum variant's Debug output is exactly its own name (`"KeyW"`, `"ArrowLeft"`),
// matching the hardcoded strings `emit_game.rs`'s real winit keyboard-event handling already
// uses. Also needed the same `Handle<T>`/`Assets<T>`-style `PhantomData` bridge
// (`emit_struct.rs`) — `T` otherwise appears nowhere in `ButtonInput<T>`'s own fields, a
// `T: ... is never used` compile error in real Rust independent of the trait-bound question.
#[test]
fn button_input_generic_over_keycode_and_mousebutton_compiles() {
    const PROGRAM: &str = r#"
@component
data Marker:
    pass

@resource
data ClickCount:
    var int count = 0

@game
data ButtonInputGame:
    string title = "ButtonInputGame"

@schedule(Startup)
def setup():
    commands.spawn((Marker(),))

@schedule(Update)
def tick(ButtonInput<KeyCode> keyboard, ButtonInput<MouseButton> mouse_buttons, mut ClickCount clicks):
    if keyboard.justPressed(KeyCode.Space):
        print("space pressed")
    if mouse_buttons.justPressed(MouseButton.Left):
        clicks.count += 1
"#;
    let dir = std::env::temp_dir().join(format!("boring_ecs_button_input_generic_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("game.br");
    std::fs::write(&file, PROGRAM).unwrap();

    let out = Command::new(env!("CARGO_BIN_EXE_boring"))
        .args(["build", "--ecs", "boring", "--compile", "--output-dir", dir.join("out").to_str().unwrap(), file.to_str().unwrap()])
        .output()
        .expect("failed to build+compile with --ecs boring --compile");
    assert!(out.status.success(), "stderr: {}", String::from_utf8_lossy(&out.stderr));

    // Same source must also build cleanly under the default Bevy backend (real Bevy's own
    // ButtonInput<T> is exactly this shape already) — both backends should agree.
    let bevy_out = Command::new(env!("CARGO_BIN_EXE_boring"))
        .args(["build", "--emit-rust", file.to_str().unwrap()])
        .output()
        .expect("failed to build with default (bevy) backend");
    assert!(bevy_out.status.success(), "stderr: {}", String::from_utf8_lossy(&bevy_out.stderr));

    let _ = std::fs::remove_dir_all(&dir);
}

// Regression test for a second batch of real-world stub gaps found via
// scratch-boring's own remaining Bevy API usage: `Window` methods (no real OS
// window exists headlessly, so these are fixed-resolution/`nil` stand-ins —
// see stdlib/ecs.br's own comment), `Color.with_alpha`, `Volume` as a real
// enum (`Linear(f32)`, not a struct — real Bevy's own shape),
// `PlaybackSettings.DESPAWN` (a bare associated constant, same convention as
// `Transform.IDENTITY`), and the raw per-keystroke event trio
// (`KeyboardInput`/`ButtonState`/`MessageReader<T>` — `read()` always yields
// nothing, a real event queue is a separate, larger follow-up; see that
// struct's own doc comment in stdlib/ecs.br).
#[test]
fn window_color_volume_playback_and_keyboard_event_stubs_compile_under_boring_backend() {
    const PROGRAM: &str = r#"
@component
data Marker:
    pass

@resource
data Vars:
    var int count = 0

@game
data StubBatchGame:
    string title = "StubBatch"

@schedule(Startup)
def setup(mut Commands commands):
    commands.spawn((Marker(),))

float32 read_window(Window w):
    w.width() + w.height()

@schedule(Update)
def sync_mouse_state(ButtonInput<MouseButton> mouse_buttons):
    let _ = mouse_buttons.pressed(MouseButton.Left)

@schedule(Update)
def tint(mut Marker m):
    let c = Color.srgb(1.0, 0.0, 0.0).with_alpha(0.5)
    let _ = c.a

@schedule(Update)
def play_a_sound(mut Commands commands, AssetServer asset_server):
    let handle = asset_server.load("sounds/beep.ogg")
    let base_settings = PlaybackSettings.DESPAWN
    let settings = base_settings.with_volume(Volume.Linear(0.5))
    commands.spawn((AudioPlayer(source = handle), settings))

@schedule(Update)
def handle_text_input(mut MessageReader<KeyboardInput> events, mut Vars vars):
    for event in events.read():
        if event.state == ButtonState.Pressed:
            vars.count += 1
"#;
    let dir = std::env::temp_dir().join(format!("boring_ecs_stub_batch2_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("game.br");
    std::fs::write(&file, PROGRAM).unwrap();

    let out = Command::new(env!("CARGO_BIN_EXE_boring"))
        .args(["build", "--ecs", "boring", "--compile", "--output-dir", dir.join("out").to_str().unwrap(), file.to_str().unwrap()])
        .output()
        .expect("failed to build+compile with --ecs boring --compile");
    assert!(out.status.success(), "stderr: {}", String::from_utf8_lossy(&out.stderr));

    let _ = std::fs::remove_dir_all(&dir);
}

// Regression test for a real bug found while testing the `ButtonInput<T>` fix above: an ECS
// system's own `mut Resource` parameter is bound to a plain OWNED value (fetched from the
// World by clone, `emit_boring_ecs_fn`'s own convention — real resource storage has no safe
// `&mut T` to hand out), unlike the SAME `mut T param` convention on an ordinary (non-system)
// function, which really is `&mut T`. Forwarding the system's own parameter by name into such
// a function used to emit it bare (`check_mouse(mouse_buttons.clone(), clicks)`), a real
// E0308 "expected `&mut ClickCount`, found `ClickCount`" — `emit_args_coerced_vec`
// (emit_methods.rs) had no way to see that this particular `mut`-tracked variable, unlike an
// ordinary function's own `mut T` parameter, was never actually a reference to begin with.
// This also applies to (and was already being exercised correctly by) the default Bevy
// backend's own system parameters (`Res`/`ResMut`), which share the same `in_ecs_query`/
// `fn_current_params_mut` bookkeeping — both backends are checked here.
#[test]
fn mut_resource_param_forwarded_to_plain_function_gets_mut_ref() {
    const PROGRAM: &str = r#"
@resource
data ClickCount:
    var int count = 0

@component
data Marker:
    pass

@game
data ForwardGame:
    string title = "ForwardGame"

@schedule(Startup)
def setup():
    commands.spawn((Marker(),))

pub def check_mouse(ButtonInput<MouseButton> mouse_buttons, mut ClickCount clicks):
    if mouse_buttons.justPressed(MouseButton.Left):
        clicks.count += 1

@schedule(Update)
def tick(ButtonInput<MouseButton> mouse_buttons, mut ClickCount clicks):
    check_mouse(mouse_buttons.clone(), clicks)
"#;
    let dir = std::env::temp_dir().join(format!("boring_ecs_mut_res_forward_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("game.br");
    std::fs::write(&file, PROGRAM).unwrap();

    let out = Command::new(env!("CARGO_BIN_EXE_boring"))
        .args(["build", "--ecs", "boring", "--compile", "--output-dir", dir.join("out_boring").to_str().unwrap(), file.to_str().unwrap()])
        .output()
        .expect("failed to build+compile with --ecs boring --compile");
    assert!(out.status.success(), "stderr: {}", String::from_utf8_lossy(&out.stderr));

    // Transpile-only check for the default Bevy backend (matching
    // `button_input_generic_over_keycode_and_mousebutton_compiles`'s own convention above) —
    // a real `cargo build` would pull in the actual `bevy` crate, far slower than this test
    // needs to prove the fix doesn't regress Bevy's own (already-correct) argument emission.
    let bevy_out = Command::new(env!("CARGO_BIN_EXE_boring"))
        .args(["build", "--emit-rust", file.to_str().unwrap()])
        .output()
        .expect("failed to build with the default (bevy) backend");
    assert!(bevy_out.status.success(), "stderr: {}", String::from_utf8_lossy(&bevy_out.stderr));
    let bevy_rs = String::from_utf8_lossy(&bevy_out.stdout);
    assert!(bevy_rs.contains("check_mouse(mouse_buttons.clone(), &mut clicks)"), "expected &mut clicks in bevy output:\n{bevy_rs}");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn schedule_startup_let_entity_compiles_and_runs_under_ecs_backends() {
    const PROGRAM: &str = r#"
@component
data Position:
    var float x = 0.0
    var float y = 0.0

    @schedule(Update)
    def movement(Velocity vel):
        self.x += vel.dx * time.delta
        self.y += vel.dy * time.delta

@component
data Velocity:
    float dx = 0.0
    float dy = 0.0

@component
data Player:
    pass

@game
data StartupEntityGame:
    string title = "StartupEntityGame"

@schedule(Startup)
let player = Entity(Player(), Position(x = 1.0, y = 2.0), Velocity(dx = 10.0, dy = 20.0))

@schedule(PostUpdate)
def report():
    let p = query single (Position) where Player
    print("pos=({p.x:.1}, {p.y:.1}) id={player.id}")
"#;
    let dir = std::env::temp_dir().join(format!("boring_ecs_startup_entity_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("game.br");
    std::fs::write(&file, PROGRAM).unwrap();

    // 1. Boring ECS backend (`--ecs boring --emit-rust`)
    let boring_out = Command::new(env!("CARGO_BIN_EXE_boring"))
        .args(["build", "--ecs", "boring", "--emit-rust", file.to_str().unwrap()])
        .output()
        .expect("failed to build with --ecs boring --emit-rust");
    assert!(boring_out.status.success(), "stderr: {}", String::from_utf8_lossy(&boring_out.stderr));
    let boring_rs = String::from_utf8_lossy(&boring_out.stdout);
    assert!(boring_rs.contains("pub struct Res_player(pub Entity);"), "expected Res_player resource in boring output:\n{boring_rs}");
    assert!(boring_rs.contains("pub fn __boring_spawn_startup_entities(__world: &mut World)"), "expected __boring_spawn_startup_entities in boring output:\n{boring_rs}");
    assert!(boring_rs.contains("res_player.0"), "expected player binding to resolve to res_player.0 in boring output:\n{boring_rs}");

    // 2. Bevy ECS backend (`--ecs bevy --emit-rust`)
    let bevy_out = Command::new(env!("CARGO_BIN_EXE_boring"))
        .args(["build", "--ecs", "bevy", "--emit-rust", file.to_str().unwrap()])
        .output()
        .expect("failed to build with --ecs bevy --emit-rust");
    assert!(bevy_out.status.success(), "stderr: {}", String::from_utf8_lossy(&bevy_out.stderr));
    let bevy_rs = String::from_utf8_lossy(&bevy_out.stdout);
    assert!(bevy_rs.contains("pub struct Res_player(pub Entity);"), "expected Res_player resource:\n{bevy_rs}");
    assert!(bevy_rs.contains("pub fn __boring_spawn_startup_entities("), "expected __boring_spawn_startup_entities:\n{bevy_rs}");
    assert!(bevy_rs.contains("app.add_systems(PreStartup, __boring_spawn_startup_entities);"), "expected PreStartup registration:\n{bevy_rs}");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn schedule_update_on_let_entity_is_rejected() {
    const BAD_PROGRAM: &str = r#"
@component
data Position:
    float x = 0.0

@game
data BadGame:
    string title = "BadGame"

@schedule(Update)
let player = Entity(Position(x = 0.0))
"#;
    let dir = std::env::temp_dir().join(format!("boring_ecs_bad_sched_let_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("game.br");
    std::fs::write(&file, BAD_PROGRAM).unwrap();

    let out = Command::new(env!("CARGO_BIN_EXE_boring"))
        .args(["build", "--emit-rust", file.to_str().unwrap()])
        .output()
        .expect("failed to invoke boring");
    assert!(!out.status.success(), "expected @schedule(Update) on let to fail");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("only supports `Startup`"), "unexpected stderr: {stderr}");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn schedule_startup_entity_trailing_children_block_emits_for_both_backends() {
    const PROGRAM: &str = r#"
@component
data RootTag:
    pass

@component
data ChildTag:
    int slot = 0

@game
data HierarchyGame:
    string title = "HierarchyGame"

@schedule(Startup)
let ui_root = Entity(RootTag()):
    Entity(ChildTag(slot = 1))
    Entity(ChildTag(slot = 2))
"#;
    let dir = std::env::temp_dir().join(format!("boring_ecs_entity_children_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("game.br");
    std::fs::write(&file, PROGRAM).unwrap();

    // 1. Bevy ECS backend (`--ecs bevy --emit-rust`)
    let bevy_out = Command::new(env!("CARGO_BIN_EXE_boring"))
        .args(["build", "--ecs", "bevy", "--emit-rust", file.to_str().unwrap()])
        .output()
        .expect("failed to build with --ecs bevy --emit-rust");
    assert!(bevy_out.status.success(), "stderr: {}", String::from_utf8_lossy(&bevy_out.stderr));
    let bevy_rs = String::from_utf8_lossy(&bevy_out.stdout);
    assert!(bevy_rs.contains("children!["), "expected children![...] in bevy output:\n{bevy_rs}");

    // 2. Boring ECS backend (`--ecs boring --emit-rust`)
    let boring_out = Command::new(env!("CARGO_BIN_EXE_boring"))
        .args(["build", "--ecs", "boring", "--emit-rust", file.to_str().unwrap()])
        .output()
        .expect("failed to build with --ecs boring --emit-rust");
    assert!(boring_out.status.success(), "stderr: {}", String::from_utf8_lossy(&boring_out.stderr));
    let boring_rs = String::from_utf8_lossy(&boring_out.stdout);
    assert!(boring_rs.contains("ChildOf"), "expected ChildOf in boring output:\n{boring_rs}");
    assert!(boring_rs.contains("Children"), "expected Children in boring output:\n{boring_rs}");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn asset_add_ambient_injection_works_in_both_backends() {
    const PROGRAM: &str = r#"
@game
data AssetGame:
    string title = "AssetGame"

@schedule(Startup)
let ground = Entity(
    Mesh3d(Asset.add(Plane3d.default().mesh().size(10.0, 10.0))),
    MeshMaterial3d(Asset.add(StandardMaterial(base_color = Color.srgb(0.2, 0.3, 0.4), _))))
"#;
    let dir = std::env::temp_dir().join(format!("boring_ecs_asset_add_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("game.br");
    std::fs::write(&file, PROGRAM).unwrap();

    // 1. Bevy ECS backend (`--ecs bevy --emit-rust`)
    let bevy_out = Command::new(env!("CARGO_BIN_EXE_boring"))
        .args(["build", "--ecs", "bevy", "--emit-rust", file.to_str().unwrap()])
        .output()
        .expect("failed to build with --ecs bevy --emit-rust");
    assert!(bevy_out.status.success(), "stderr: {}", String::from_utf8_lossy(&bevy_out.stderr));
    let bevy_rs = String::from_utf8_lossy(&bevy_out.stdout);
    assert!(bevy_rs.contains("ResMut<Assets<Mesh>>"), "expected ResMut<Assets<Mesh>> in bevy output:\n{bevy_rs}");
    assert!(bevy_rs.contains("ResMut<Assets<StandardMaterial>>"), "expected ResMut<Assets<StandardMaterial>> in bevy output:\n{bevy_rs}");
    assert!(bevy_rs.contains("res_assets_mesh.add("), "expected res_assets_mesh.add(...) in bevy output:\n{bevy_rs}");
    assert!(bevy_rs.contains("res_assets_standard_material.add("), "expected res_assets_standard_material.add(...) in bevy output:\n{bevy_rs}");

    // 2. Boring ECS backend (`--ecs boring --emit-rust`)
    let boring_out = Command::new(env!("CARGO_BIN_EXE_boring"))
        .args(["build", "--ecs", "boring", "--emit-rust", file.to_str().unwrap()])
        .output()
        .expect("failed to build with --ecs boring --emit-rust");
    assert!(boring_out.status.success(), "stderr: {}", String::from_utf8_lossy(&boring_out.stderr));
    let boring_rs = String::from_utf8_lossy(&boring_out.stdout);
    assert!(boring_rs.contains("Assets<Mesh>"), "expected Assets<Mesh> in boring output:\n{boring_rs}");
    assert!(boring_rs.contains("Assets<StandardMaterial>"), "expected Assets<StandardMaterial> in boring output:\n{boring_rs}");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn module_level_asset_add_shared_without_explicit_clone() {
    const PROGRAM: &str = r#"
@game
data SharedAssetGame:
    string title = "SharedAssetGame"

let sphere_mesh = Asset.add(Sphere(0.45))

@schedule(Startup)
let a = Entity(Mesh3d(sphere_mesh), Transform.from_xyz(1.0, 0.0, 0.0))

@schedule(Startup)
let b = Entity(Mesh3d(sphere_mesh), Transform.from_xyz(-1.0, 0.0, 0.0))
"#;
    let dir = std::env::temp_dir().join(format!("boring_ecs_shared_asset_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("game.br");
    std::fs::write(&file, PROGRAM).unwrap();

    // 1. Bevy ECS backend (`--ecs bevy --emit-rust`)
    let bevy_out = Command::new(env!("CARGO_BIN_EXE_boring"))
        .args(["build", "--ecs", "bevy", "--emit-rust", file.to_str().unwrap()])
        .output()
        .expect("failed to build with --ecs bevy --emit-rust");
    assert!(bevy_out.status.success(), "stderr: {}", String::from_utf8_lossy(&bevy_out.stderr));
    let bevy_rs = String::from_utf8_lossy(&bevy_out.stdout);
    assert!(bevy_rs.contains("pub struct Res_sphere_mesh(pub Handle<Mesh>);"), "expected Res_sphere_mesh in bevy output:\n{bevy_rs}");
    assert!(bevy_rs.contains("res_sphere_mesh.0.clone()"), "expected auto-cloned res_sphere_mesh.0.clone() in bevy output:\n{bevy_rs}");

    // 2. Boring ECS backend (`--ecs boring --emit-rust`)
    let boring_out = Command::new(env!("CARGO_BIN_EXE_boring"))
        .args(["build", "--ecs", "boring", "--emit-rust", file.to_str().unwrap()])
        .output()
        .expect("failed to build with --ecs boring --emit-rust");
    assert!(boring_out.status.success(), "stderr: {}", String::from_utf8_lossy(&boring_out.stderr));
    let boring_rs = String::from_utf8_lossy(&boring_out.stdout);
    assert!(boring_rs.contains("pub struct Res_sphere_mesh(pub Handle<Mesh>);"), "expected Res_sphere_mesh in boring output:\n{boring_rs}");
    assert!(boring_rs.contains("res_sphere_mesh.0.clone()"), "expected auto-cloned res_sphere_mesh.0.clone() in boring output:\n{boring_rs}");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn unannotated_global_entity_and_inferred_components_work_in_interp_and_backends() {
    const PROGRAM: &str = r#"
data Offset:
    float dx = 0.0
    float dy = 0.0

data Position:
    var float x = 0.0
    var float y = 0.0
    Offset off = Offset()

    @schedule(Update)
    def movement(Velocity vel):
        self.x += vel.dx * time.delta
        self.y += vel.dy * time.delta

data Velocity:
    float dx = 0.0
    float dy = 0.0

data Player:
    pass

@require(Position)
data Enemy:
    pass

@game
data BareEntityGame:
    string title = "BareEntityGame"

let player = Entity(Player(), Position(x = 1.0, y = 2.0), Velocity(dx = 10.0, dy = 20.0))

@schedule(Startup)
def spawn_enemy():
    commands.spawn(Enemy())

@schedule(PostUpdate)
def report():
    let p = query single (Position) where Player
    let has_enemy = query any where Enemy
    print("pos=({p.x:.1}, {p.y:.1}) id={player.id} enemy={has_enemy}")
"#;
    let dir = std::env::temp_dir().join(format!("boring_ecs_bare_entity_comp_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("game.br");
    std::fs::write(&file, PROGRAM).unwrap();

    // 1. Interpreter (`boring run --ecs boring`)
    let interp_out = Command::new(env!("CARGO_BIN_EXE_boring"))
        .args(["run", "--ecs", "boring", file.to_str().unwrap()])
        .output()
        .expect("failed to run in interpreter");
    assert!(interp_out.status.success(), "interp stderr: {}", String::from_utf8_lossy(&interp_out.stderr));
    let stdout = String::from_utf8_lossy(&interp_out.stdout);
    assert!(stdout.contains("enemy=true"), "expected enemy=true in stdout:\n{stdout}");

    // 2. Boring ECS backend (`--ecs boring --emit-rust`)
    let boring_out = Command::new(env!("CARGO_BIN_EXE_boring"))
        .args(["build", "--ecs", "boring", "--emit-rust", file.to_str().unwrap()])
        .output()
        .expect("failed to build with --ecs boring --emit-rust");
    assert!(boring_out.status.success(), "stderr: {}", String::from_utf8_lossy(&boring_out.stderr));
    let boring_rs = String::from_utf8_lossy(&boring_out.stdout);
    assert!(boring_rs.contains("pub struct Res_player(pub Entity);"), "expected Res_player in boring output:\n{boring_rs}");
    assert!(boring_rs.contains("pub fn __boring_spawn_startup_entities(__world: &mut World)"), "expected __boring_spawn_startup_entities in boring output:\n{boring_rs}");
    assert!(boring_rs.contains("impl Component for Position"), "expected Component impl for Position:\n{boring_rs}");
    assert!(boring_rs.contains("impl Component for Velocity"), "expected Component impl for Velocity:\n{boring_rs}");
    assert!(boring_rs.contains("impl Component for Player"), "expected Component impl for Player:\n{boring_rs}");
    assert!(boring_rs.contains("impl Component for Enemy"), "expected Component impl for Enemy:\n{boring_rs}");
    assert!(!boring_rs.contains("impl Component for Offset"), "Offset is a plain field struct, not a Component:\n{boring_rs}");

    // 3. Bevy ECS backend (`--ecs bevy --emit-rust`)
    let bevy_out = Command::new(env!("CARGO_BIN_EXE_boring"))
        .args(["build", "--ecs", "bevy", "--emit-rust", file.to_str().unwrap()])
        .output()
        .expect("failed to build with --ecs bevy --emit-rust");
    assert!(bevy_out.status.success(), "stderr: {}", String::from_utf8_lossy(&bevy_out.stderr));
    let bevy_rs = String::from_utf8_lossy(&bevy_out.stdout);
    assert!(bevy_rs.contains("pub struct Res_player(pub Entity);"), "expected Res_player:\n{bevy_rs}");
    assert!(bevy_rs.contains("app.add_systems(PreStartup, __boring_spawn_startup_entities);"), "expected PreStartup registration:\n{bevy_rs}");
    assert!(bevy_rs.contains("Component") && bevy_rs.contains("struct Position"), "expected Component derive on Position:\n{bevy_rs}");

    let _ = std::fs::remove_dir_all(&dir);
}
