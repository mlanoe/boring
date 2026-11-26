use crate::ast::*;
use crate::ast_walk::Walker;
use super::Transpiler;
use super::escape_str;
use super::helpers::{camel_to_snake, escape_rust_keyword};

struct ScheduledSystem {
    rendered: String,
    chain: bool,
}

fn collect_all_items<'a>(items: &'a [Item], out: &mut Vec<&'a Item>) {
    for item in items {
        out.push(item);
        if let Item::Mod(m) = item {
            collect_all_items(&m.items, out);
        }
    }
}

impl Transpiler {
    pub(crate) fn emit_game_main(&mut self, program: &Program, game: &StructDecl, extra_stmts: &[&Item]) {
        if self.config.ecs_backend == crate::transpiler::EcsBackend::Boring {
            self.emit_boring_game_main(program, game, extra_stmts);
            return;
        }
        let mut all_items = Vec::new();
        collect_all_items(&program.items, &mut all_items);
        for prog in &self.imported_programs {
            collect_all_items(&prog.items, &mut all_items);
        }

        let mut resources = Vec::new();
        for item in &all_items {
            if let Item::Struct(s) = item {
                if (s.is_resource || s.is_game) && (s.fields.is_empty() || s.fields.iter().all(|f| f.default.is_some())) {
                    resources.push(s.name.clone());
                }
            }
        }

        let mut startup_systems: Vec<ScheduledSystem> = Vec::new();
        let mut update_systems: Vec<ScheduledSystem> = Vec::new();
        let mut fixed_update_systems: Vec<ScheduledSystem> = Vec::new();
        let mut observers: Vec<String> = Vec::new();
        let mut has_camera_in_startup = false;

        let check_camera = |body: &[Stmt]| -> bool {
            let mut mentions = false;
            let mut on_expr = |e: &mut Expr| {
                match &e.kind {
                    ExprKind::Var(v) if v.eq_ignore_ascii_case("camera2d") || v.eq_ignore_ascii_case("camera3d") => {
                        mentions = true;
                    }
                    ExprKind::Call(callee, _) => {
                        if let ExprKind::Var(v) = &callee.kind {
                            if v.eq_ignore_ascii_case("camera2d") || v.eq_ignore_ascii_case("camera3d") {
                                mentions = true;
                            }
                        }
                    }
                    _ => {}
                }
            };
            let mut on_stmt = |_s: &mut Stmt| {};
            Walker { expr: &mut on_expr, stmt: &mut on_stmt }.stmts(&mut body.to_vec());
            mentions
        };

        let process_system = |
            attrs: &[Attr],
            fn_name: String,
            is_query: bool,
            is_obs_by_param: bool,
            body: &[Stmt],
            startup_systems: &mut Vec<ScheduledSystem>,
            update_systems: &mut Vec<ScheduledSystem>,
            fixed_update_systems: &mut Vec<ScheduledSystem>,
            observers: &mut Vec<String>,
            has_camera: &mut bool,
        | {
            let is_observer = is_obs_by_param || attrs.iter().any(|a| {
                a.name.eq_ignore_ascii_case("observer") || a.name.eq_ignore_ascii_case("observe")
            });

            let is_startup = attrs.iter().any(|a| {
                a.name.eq_ignore_ascii_case("startup")
                    || (a.name.eq_ignore_ascii_case("schedule") && a.args.iter().any(|x| x.eq_ignore_ascii_case("startup")))
            });

            let is_fixed = attrs.iter().any(|a| {
                a.name.eq_ignore_ascii_case("fixedupdate")
                    || a.name.eq_ignore_ascii_case("fixed_update")
                    || (a.name.eq_ignore_ascii_case("schedule") && a.args.iter().any(|x| x.eq_ignore_ascii_case("fixedupdate") || x.eq_ignore_ascii_case("fixed_update")))
            });

            let is_update = attrs.iter().any(|a| {
                a.name.eq_ignore_ascii_case("update")
                    || (a.name.eq_ignore_ascii_case("schedule") && a.args.iter().any(|x| x.eq_ignore_ascii_case("update")))
            }) || (is_query && !is_startup && !is_fixed && !is_observer);

            if !is_observer && !is_startup && !is_fixed && !is_update {
                return;
            }

            let is_chain = attrs.iter().any(|a| {
                a.name.eq_ignore_ascii_case("chain")
                    || (a.name.eq_ignore_ascii_case("schedule") && a.args.iter().any(|x| x.eq_ignore_ascii_case("chain")))
            });

            let after: Vec<String> = attrs.iter()
                .filter(|a| a.name.eq_ignore_ascii_case("after"))
                .flat_map(|a| a.args.clone())
                .map(|s| escape_rust_keyword(&camel_to_snake(&s)))
                .collect();

            let before: Vec<String> = attrs.iter()
                .filter(|a| a.name.eq_ignore_ascii_case("before"))
                .flat_map(|a| a.args.clone())
                .map(|s| escape_rust_keyword(&camel_to_snake(&s)))
                .collect();

            let mut rendered = fn_name.clone();
            for a in after {
                rendered = format!("{}.after({})", rendered, a);
            }
            for b in before {
                rendered = format!("{}.before({})", rendered, b);
            }

            if is_observer {
                observers.push(fn_name);
            } else if is_startup {
                if check_camera(body) {
                    *has_camera = true;
                }
                startup_systems.push(ScheduledSystem { rendered, chain: is_chain });
            } else if is_fixed {
                fixed_update_systems.push(ScheduledSystem { rendered, chain: is_chain });
            } else {
                update_systems.push(ScheduledSystem { rendered, chain: is_chain });
            }
        };

        for item in &all_items {
            match item {
                Item::Struct(s) => {
                    for m in &s.methods {
                        if self.is_ecs_fn(m) {
                            let fn_name = escape_rust_keyword(&format!("{}_{}", camel_to_snake(&s.name), camel_to_snake(&m.name)));
                            let is_obs_by_param = m.params.first().and_then(|p| p.ty.as_ref()).map(|ty| {
                                match ty {
                                    Type::Generic(g, _) => g == "On" || g == "Trigger",
                                    Type::Named(n) => n.starts_with("On<") || n.starts_with("Trigger<"),
                                    _ => false,
                                }
                            }).unwrap_or(false);
                            process_system(
                                &m.attrs,
                                fn_name,
                                true,
                                is_obs_by_param,
                                &m.body,
                                &mut startup_systems,
                                &mut update_systems,
                                &mut fixed_update_systems,
                                &mut observers,
                                &mut has_camera_in_startup,
                            );
                        }
                    }
                }
                Item::Fn(f) => {
                    let is_obs_by_param = f.params.first().and_then(|p| p.ty.as_ref()).map(|ty| {
                        match ty {
                            Type::Generic(g, _) => g == "On" || g == "Trigger",
                            Type::Named(n) => n.starts_with("On<") || n.starts_with("Trigger<"),
                            _ => false,
                        }
                    }).unwrap_or(false);

                    let is_ecs = self.is_ecs_fn(f);
                    let fn_name = escape_rust_keyword(&camel_to_snake(&f.name));
                    process_system(
                        &f.attrs,
                        fn_name,
                        is_ecs,
                        is_obs_by_param,
                        &f.body,
                        &mut startup_systems,
                        &mut update_systems,
                        &mut fixed_update_systems,
                        &mut observers,
                        &mut has_camera_in_startup,
                    );
                }
                _ => {}
            }
        }

        if !has_camera_in_startup {
            self.line("fn __boring_default_camera(mut commands: Commands) {");
            self.indent += 1;
            self.line("commands.spawn(Camera2d::default());");
            self.indent -= 1;
            self.line("}");
            self.blank();
            startup_systems.insert(0, ScheduledSystem {
                rendered: "__boring_default_camera".to_string(),
                chain: false,
            });
        }

        let mut title = game.name.clone();
        let mut width = 800.0f64;
        let mut height = 600.0f64;
        let mut clear_color_expr: Option<String> = None;

        for f in &game.fields {
            match f.name.as_str() {
                "title" => {
                    if let Some(Expr { kind: ExprKind::Str(s), .. }) = &f.default {
                        title = s.clone();
                    }
                }
                "width" => {
                    if let Some(Expr { kind: ExprKind::Int(w), .. }) = &f.default {
                        width = *w as f64;
                    } else if let Some(Expr { kind: ExprKind::Float(w), .. }) = &f.default {
                        width = *w;
                    }
                }
                "height" => {
                    if let Some(Expr { kind: ExprKind::Int(h), .. }) = &f.default {
                        height = *h as f64;
                    } else if let Some(Expr { kind: ExprKind::Float(h), .. }) = &f.default {
                        height = *h;
                    }
                }
                "clear_color" | "clearColor" | "background_color" | "backgroundColor" => {
                    if let Some(default_expr) = &f.default {
                        clear_color_expr = Some(self.emit_expr(default_expr));
                    }
                }
                _ => {}
            }
        }

        self.line("pub fn build_app() -> App {");
        self.indent += 1;
        self.line("let mut app = App::new();");
        self.line("app.add_plugins(DefaultPlugins.set(WindowPlugin {");
        self.indent += 1;
        self.line("primary_window: Some(Window {");
        self.indent += 1;
        self.line(&format!("title: \"{}\".into(),", escape_str(&title)));
        self.line(&format!("resolution: ({}u32, {}u32).into(),", width as u32, height as u32));
        self.line("..default()");
        self.indent -= 1;
        self.line("}),");
        self.line("..default()");
        self.indent -= 1;
        self.line("}));");

        if let Some(cc) = clear_color_expr {
            self.line(&format!("app.insert_resource(ClearColor({}));", cc));
        }

        for res in &resources {
            self.line(&format!("app.init_resource::<{}>();", res));
        }

        let emit_systems = |this: &mut Self, schedule: &str, systems: &[ScheduledSystem]| {
            if systems.is_empty() { return; }
            for chunk in systems.chunks(15) {
                let names: Vec<String> = chunk.iter().map(|s| s.rendered.clone()).collect();
                let any_chain = chunk.iter().any(|s| s.chain);
                if names.len() == 1 {
                    this.line(&format!("app.add_systems({}, {});", schedule, names[0]));
                } else if any_chain {
                    this.line(&format!("app.add_systems({}, ({}).chain());", schedule, names.join(", ")));
                } else {
                    this.line(&format!("app.add_systems({}, ({}));", schedule, names.join(", ")));
                }
            }
        };

        emit_systems(self, "Startup", &startup_systems);
        emit_systems(self, "Update", &update_systems);
        emit_systems(self, "FixedUpdate", &fixed_update_systems);

        for obs in &observers {
            self.line(&format!("app.add_observer({});", obs));
        }

        for s in extra_stmts {
            if matches!(s, Item::Stmt(Stmt::Comment(_))) {
                continue;
            }
            self.emit_item(s);
        }

        self.line("app");
        self.indent -= 1;
        self.line("}");
    }

    pub(crate) fn emit_boring_game_main(&mut self, program: &Program, _game: &StructDecl, extra_stmts: &[&Item]) {
        let mut all_items = Vec::new();
        collect_all_items(&program.items, &mut all_items);
        for prog in &self.imported_programs {
            collect_all_items(&prog.items, &mut all_items);
        }

        #[derive(Clone)]
        struct BoringSystemEntry {
            fn_name: String,
            raw_name: String,
            after: Vec<String>,
            before: Vec<String>,
            states: Vec<(String, String)>,
        }

        let mut resources = Vec::new();
        let mut state_enums: Vec<String> = Vec::new();
        for item in &all_items {
            match item {
                Item::Struct(s) if (s.is_resource || s.is_game) && (s.fields.is_empty() || s.fields.iter().all(|f| f.default.is_some())) => {
                    resources.push(s.name.clone());
                }
                Item::Let(l) if l.is_resource => {
                    resources.push(format!("Res_{}", l.name));
                }
                _ => {}
            }
        }

        let mut startup_systems: Vec<BoringSystemEntry> = Vec::new();
        let mut fixed_update_systems: Vec<BoringSystemEntry> = Vec::new();
        let mut update_systems: Vec<BoringSystemEntry> = Vec::new();
        let mut post_update_systems: Vec<BoringSystemEntry> = Vec::new();
        let mut observers: std::collections::HashMap<String, Vec<String>> = std::collections::HashMap::new();

        let observer_event_of = |f: &FnDecl| -> Option<String> {
            f.params.first().and_then(|p| p.ty.as_ref()).and_then(|ty| match ty {
                Type::Generic(g, args) if (g == "On" || g == "Trigger") && args.len() == 1 => {
                    args[0].name().map(|s| s.to_string())
                }
                Type::Named(n) if n.starts_with("On<") && n.ends_with('>') => {
                    Some(n[3..n.len() - 1].trim().to_string())
                }
                Type::Named(n) if n.starts_with("Trigger<") && n.ends_with('>') => {
                    Some(n[8..n.len() - 1].trim().to_string())
                }
                _ => None,
            })
        };

        let parse_states = |attrs: &[Attr], state_enums: &mut Vec<String>| -> Vec<(String, String)> {
            let mut out = Vec::new();
            for a in attrs {
                if a.name.eq_ignore_ascii_case("state") || a.name.eq_ignore_ascii_case("instate") || a.name.eq_ignore_ascii_case("in_state") {
                    for arg in &a.args {
                        let parts: Vec<&str> = arg.split(&['.', ':'][..]).filter(|s| !s.is_empty()).collect();
                        if parts.len() == 2 {
                            if !state_enums.iter().any(|e| e == parts[0]) {
                                state_enums.push(parts[0].to_string());
                            }
                            out.push((parts[0].to_string(), parts[1].to_string()));
                        }
                    }
                }
            }
            out
        };

        let classify = |attrs: &[Attr], fn_name: String, raw_name: String, is_ecs: bool,
                        state_enums: &mut Vec<String>,
                        startup: &mut Vec<BoringSystemEntry>, fixed: &mut Vec<BoringSystemEntry>,
                        update: &mut Vec<BoringSystemEntry>, post: &mut Vec<BoringSystemEntry>| {
            let is_startup = attrs.iter().any(|a| {
                a.name.eq_ignore_ascii_case("startup")
                    || (a.name.eq_ignore_ascii_case("schedule") && a.args.iter().any(|x| x.eq_ignore_ascii_case("startup")))
            });
            let is_fixed = attrs.iter().any(|a| {
                a.name.eq_ignore_ascii_case("fixedupdate")
                    || a.name.eq_ignore_ascii_case("fixed_update")
                    || (a.name.eq_ignore_ascii_case("schedule") && a.args.iter().any(|x| x.eq_ignore_ascii_case("fixedupdate") || x.eq_ignore_ascii_case("fixed_update")))
            });
            let is_post = attrs.iter().any(|a| {
                a.name.eq_ignore_ascii_case("postupdate")
                    || a.name.eq_ignore_ascii_case("post_update")
                    || (a.name.eq_ignore_ascii_case("schedule") && a.args.iter().any(|x| x.eq_ignore_ascii_case("postupdate") || x.eq_ignore_ascii_case("post_update")))
            });
            let is_update = attrs.iter().any(|a| {
                a.name.eq_ignore_ascii_case("update")
                    || (a.name.eq_ignore_ascii_case("schedule") && a.args.iter().any(|x| x.eq_ignore_ascii_case("update")))
            }) || (is_ecs && !is_startup && !is_fixed && !is_post);

            let after: Vec<String> = attrs.iter()
                .filter(|a| a.name.eq_ignore_ascii_case("after"))
                .flat_map(|a| a.args.iter().map(|s| escape_rust_keyword(&camel_to_snake(s))))
                .collect();
            let before: Vec<String> = attrs.iter()
                .filter(|a| a.name.eq_ignore_ascii_case("before"))
                .flat_map(|a| a.args.iter().map(|s| escape_rust_keyword(&camel_to_snake(s))))
                .collect();
            let states = parse_states(attrs, state_enums);

            let entry = BoringSystemEntry { fn_name, raw_name, after, before, states };
            if is_startup {
                startup.push(entry);
            } else if is_fixed {
                fixed.push(entry);
            } else if is_post {
                post.push(entry);
            } else if is_update {
                update.push(entry);
            }
        };

        for item in &all_items {
            match item {
                Item::Struct(s) => {
                    for m in &s.methods {
                        if self.is_ecs_fn(m) {
                            let fn_name = escape_rust_keyword(&format!("{}_{}", camel_to_snake(&s.name), camel_to_snake(&m.name)));
                            if let Some(ev) = observer_event_of(m) {
                                observers.entry(ev).or_default().push(fn_name);
                            } else {
                                classify(&m.attrs, fn_name, m.name.clone(), true, &mut state_enums, &mut startup_systems, &mut fixed_update_systems, &mut update_systems, &mut post_update_systems);
                            }
                        }
                    }
                }
                Item::Fn(f) => {
                    let is_ecs = self.is_ecs_fn(f);
                    let fn_name = escape_rust_keyword(&camel_to_snake(&f.name));
                    if let Some(ev) = observer_event_of(f) {
                        observers.entry(ev).or_default().push(fn_name);
                    } else {
                        classify(&f.attrs, fn_name, f.name.clone(), is_ecs, &mut state_enums, &mut startup_systems, &mut fixed_update_systems, &mut update_systems, &mut post_update_systems);
                    }
                }
                _ => {}
            }
        }

        let topo_sort = |systems: Vec<BoringSystemEntry>| -> Vec<BoringSystemEntry> {
            let n = systems.len();
            if n <= 1 { return systems; }
            let mut map = std::collections::HashMap::new();
            for (i, s) in systems.iter().enumerate() {
                map.insert(s.fn_name.to_ascii_lowercase(), i);
                map.insert(s.raw_name.to_ascii_lowercase(), i);
            }
            let mut adj = vec![Vec::new(); n];
            let mut in_deg = vec![0usize; n];
            for (i, s) in systems.iter().enumerate() {
                for a in &s.after {
                    if let Some(&j) = map.get(&a.to_ascii_lowercase()) {
                        if i != j && !adj[j].contains(&i) { adj[j].push(i); in_deg[i] += 1; }
                    }
                }
                for b in &s.before {
                    if let Some(&j) = map.get(&b.to_ascii_lowercase()) {
                        if i != j && !adj[i].contains(&j) { adj[i].push(j); in_deg[j] += 1; }
                    }
                }
            }
            let mut order = Vec::with_capacity(n);
            let mut visited = vec![false; n];
            loop {
                let next = (0..n).find(|&i| !visited[i] && in_deg[i] == 0);
                let Some(u) = next else { break };
                visited[u] = true;
                order.push(u);
                for &v in &adj[u] { in_deg[v] -= 1; }
            }
            for i in 0..n { if !visited[i] { order.push(i); } }
            let mut opts: Vec<Option<BoringSystemEntry>> = systems.into_iter().map(Some).collect();
            order.into_iter().filter_map(|i| opts[i].take()).collect()
        };

        let startup_systems = topo_sort(startup_systems);
        let fixed_update_systems = topo_sort(fixed_update_systems);
        let update_systems = topo_sort(update_systems);
        let post_update_systems = topo_sort(post_update_systems);

        // Emit observer dispatchers
        let mut obs_events: Vec<String> = observers.keys().cloned().collect();
        obs_events.sort();
        for ev in &obs_events {
            self.line(&format!("pub fn __boring_trigger_{ev}(__world: &mut World, __event: &{ev}) {{"));
            self.indent += 1;
            self.line(&format!("let __trigger = On {{ event: __event.clone() }};"));
            if let Some(fns) = observers.get(ev) {
                for fn_name in fns {
                    self.line(&format!("{fn_name}(__world, &__trigger);"));
                }
            }
            self.indent -= 1;
            self.line("}");
            self.blank();
        }

        self.line("pub fn build_app() -> App {");
        self.indent += 1;
        self.line("let mut app = App::new();");
        self.line("app.world.insertResource(Arc::<str>::from(\"Time\"), Arc::new(Time::new()) as Arc<dyn Resource>);");
        self.line("app.world.insertResource(Arc::<str>::from(\"ButtonInput\"), Arc::new(ButtonInput::new()) as Arc<dyn Resource>);");
        for res in &resources {
            if res == "Time" || res == "ButtonInput" {
                continue;
            }
            self.line(&format!("app.world.insertResource(Arc::<str>::from(\"{res}\"), Arc::new({res}::default()) as Arc<dyn Resource>);"));
        }
        for st_enum in &state_enums {
            if !resources.iter().any(|r| r == st_enum) {
                self.line(&format!("app.world.insertResource(Arc::<str>::from(\"{st_enum}\"), Arc::new({st_enum}::default()) as Arc<dyn Resource>);"));
            }
        }
        for s in extra_stmts {
            if matches!(s, Item::Stmt(Stmt::Comment(_))) {
                continue;
            }
            self.emit_item(s);
        }
        self.line("app");
        self.indent -= 1;
        self.line("}");
        self.blank();

        let emit_sys_call = |this: &mut Self, sys: &BoringSystemEntry| {
            if sys.states.is_empty() {
                this.line(&format!("{}(&mut app.world);", sys.fn_name));
            } else {
                let conds: Vec<String> = sys.states.iter().map(|(en, var)| {
                    format!("app.world.getResource(Arc::<str>::from(\"{en}\")).and_then(|r| r.boring_as_any().downcast_ref::<{en}>().cloned()) == Some({en}::{var})")
                }).collect();
                this.line(&format!("if {} {{ {}(&mut app.world); }}", conds.join(" && "), sys.fn_name));
            }
        };

        self.line("pub fn run_ecs_app(app: &mut App) {");
        self.indent += 1;
        for sys in &startup_systems {
            emit_sys_call(self, sys);
        }
        self.line("let max_frames: isize = std::env::var(\"BORING_ECS_FRAMES\").ok().and_then(|s| s.parse().ok()).unwrap_or(app.max_frames);");
        self.line("for _ in 0..max_frames {");
        self.indent += 1;
        for sys in &fixed_update_systems {
            emit_sys_call(self, sys);
        }
        for sys in &update_systems {
            emit_sys_call(self, sys);
        }
        for sys in &post_update_systems {
            emit_sys_call(self, sys);
        }
        self.line("app.world.advanceTick();");
        self.indent -= 1;
        self.line("}");
        self.indent -= 1;
        self.line("}");
    }
}
