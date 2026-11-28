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

    pub(crate) fn emit_boring_game_main(&mut self, program: &Program, game: &StructDecl, extra_stmts: &[&Item]) {
        let mut fb_width: i64 = 800;
        let mut fb_height: i64 = 600;
        let mut title = game.name.clone();
        let mut clear_color_expr = "Color::srgb(0.1, 0.1, 0.1)".to_string();
        for f in &game.fields {
            match f.name.as_str() {
                "title" => if let Some(Expr { kind: ExprKind::Str(s), .. }) = &f.default { title = s.clone(); }
                "width" => if let Some(Expr { kind: ExprKind::Int(w), .. }) = &f.default { fb_width = *w; }
                "height" => if let Some(Expr { kind: ExprKind::Int(h), .. }) = &f.default { fb_height = *h; }
                "clear_color" | "clearColor" | "background_color" | "backgroundColor" => {
                    if let Some(def_e) = &f.default {
                        clear_color_expr = self.emit_expr(def_e);
                    }
                }
                _ => {}
            }
        }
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
        self.line("app.world.insertResource(Arc::<str>::from(\"ButtonInput\"), Arc::new(ButtonInput::<KeyCode>::new()) as Arc<dyn Resource>);");
        self.line(&format!("app.world.insertResource(Arc::<str>::from(\"Framebuffer\"), Arc::new(Framebuffer {{ width: {fb_width}, height: {fb_height}, pixels: vec![] }}) as Arc<dyn Resource>);"));
        for res in &resources {
            if matches!(res.as_str(), "Time" | "ButtonInput" | "Framebuffer" | "Assets" | "MessageReader") {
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

        self.line("pub fn render_ecs_2d(__world: &mut World, clear_color: &Color) {");
        self.indent += 1;
        self.line("let mut fb: Framebuffer = __world.getResource(Arc::<str>::from(\"Framebuffer\")).and_then(|r| r.boring_as_any().downcast_ref::<Framebuffer>().cloned()).unwrap_or_default();");
        self.line("let __entities = __world.queryEntities(&vec![Arc::<str>::from(\"Transform\")], &vec![]);");
        self.line("let mut __draw: Vec<(f32, f32, f32, f32, f32, Color, bool)> = Vec::new();");
        self.line("for __e in __entities {");
        self.indent += 1;
        self.line("let Some(t) = __world.getComponent(&__e, Arc::<str>::from(\"Transform\")).and_then(|c| c.boring_as_any().downcast_ref::<Transform>().cloned()) else { continue; };");
        self.line("if let Some(sp) = __world.getComponent(&__e, Arc::<str>::from(\"Sprite\")).and_then(|c| c.boring_as_any().downcast_ref::<Sprite>().cloned()) {");
        self.indent += 1;
        self.line("let (rw, rh) = match sp.custom_size { Some(sz) => (sz.x * t.scale.x, sz.y * t.scale.y), None => (t.scale.x, t.scale.y) };");
        self.line("__draw.push((t.translation.z, t.translation.x, t.translation.y, rw, rh, sp.color, false));");
        self.indent -= 1;
        self.line("} else if __world.hasComponent(&__e, Arc::<str>::from(\"Mesh2d\")) {");
        self.indent += 1;
        self.line("__draw.push((t.translation.z, t.translation.x, t.translation.y, t.scale.x, t.scale.y, Color::srgb(1.0, 0.5, 0.5), true));");
        self.indent -= 1;
        self.line("}");
        self.indent -= 1;
        self.line("}");
        self.line("let __text_entities = __world.queryEntities(&vec![Arc::<str>::from(\"Text\")], &vec![]);");
        self.line("if !__draw.is_empty() || !__text_entities.is_empty() {");
        self.indent += 1;
        self.line("fb.clear(clear_color);");
        self.line("__draw.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));");
        self.line("for (_, cx, cy, rw, rh, col, is_circle) in __draw {");
        self.indent += 1;
        self.line("if is_circle { fb.fillCircle((cx) as f32, (cy) as f32, (rw.abs() / 2.0) as f32, &col); } else { fb.fillRect((cx) as f32, (cy) as f32, (rw.abs()) as f32, (rh.abs()) as f32, &col); }");
        self.indent -= 1;
        self.line("}");
        self.line("for __te in __text_entities {");
        self.indent += 1;
        self.line("if let Some(t) = __world.getComponent(&__te, Arc::<str>::from(\"Text\")).and_then(|c| c.boring_as_any().downcast_ref::<Text>().cloned()) {");
        self.indent += 1;
        self.line("let col = __world.getComponent(&__te, Arc::<str>::from(\"TextColor\")).and_then(|c| c.boring_as_any().downcast_ref::<TextColor>().cloned()).map(|tc| tc.color).unwrap_or_else(|| Color::white());");
        self.line("let (tx, ty) = __world.getComponent(&__te, Arc::<str>::from(\"Node\")).and_then(|c| c.boring_as_any().downcast_ref::<Node>().cloned()).map(|n| (match n.left { Val::Px(v) => v as isize, _ => 12 }, match n.top { Val::Px(v) => v as isize, _ => 12 })).unwrap_or((12, 12));");
        self.line("fb.drawText(tx, ty, t.value, &col, 2);");
        self.indent -= 1;
        self.line("}");
        self.indent -= 1;
        self.line("}");
        self.line("__world.insertResource(Arc::<str>::from(\"Framebuffer\"), Arc::new(fb) as Arc<dyn Resource>);");
        self.indent -= 1;
        self.line("}");
        self.indent -= 1;
        self.line("}");
        self.blank();

        self.line("pub fn run_ecs_app(app: &mut App) {");
        self.indent += 1;
        self.line(&format!("let __clear_color = {clear_color_expr};"));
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
        self.line("render_ecs_2d(&mut app.world, &__clear_color);");
        self.line("if let Some(res) = app.world.getResource(Arc::<str>::from(\"ButtonInput\")) {");
        self.line("    if let Some(mut inp) = res.boring_as_any().downcast_ref::<ButtonInput<KeyCode>>().cloned() {");
        self.line("        inp.clearFrame();");
        self.line("        app.world.insertResource(Arc::<str>::from(\"ButtonInput\"), Arc::new(inp) as Arc<dyn Resource>);");
        self.line("    }");
        self.line("}");
        self.line("app.world.advanceTick();");
        self.indent -= 1;
        self.line("}");
        self.indent -= 1;
        self.line("}");

        if self.config.ecs_window {
            self.blank();
            self.line("pub fn run_ecs_window(app: &mut App) {");
            self.indent += 1;
            self.line("use winit::event::{ElementState, Event, KeyboardInput, VirtualKeyCode, WindowEvent};");
            self.line("use winit::event_loop::{ControlFlow, EventLoop};");
            self.line("use winit::platform::run_return::EventLoopExtRunReturn;");
            self.line("use std::num::NonZeroU32;");
            self.line(&format!("let __clear_color = {clear_color_expr};"));
            for sys in &startup_systems {
                emit_sys_call(self, sys);
            }
            self.line("let mut event_loop = EventLoop::new();");
            self.line("let window = winit::window::WindowBuilder::new()");
            self.line(&format!("    .with_title(\"{}\")", escape_str(&title)));
            self.line(&format!("    .with_inner_size(winit::dpi::PhysicalSize::new({}u32, {}u32))", fb_width.max(1) as u32, fb_height.max(1) as u32));
            self.line("    .build(&event_loop)");
            self.line("    .expect(\"failed to create ECS window\");");
            self.line("let context = unsafe { softbuffer::Context::new(&window) }.expect(\"softbuffer context\");");
            self.line("let mut surface = unsafe { softbuffer::Surface::new(&context, &window) }.expect(\"softbuffer surface\");");
            self.line("let mut last_frame = std::time::Instant::now();");
            self.line("let map_key = |vk: VirtualKeyCode| -> Option<&'static str> {");
            self.line("    match vk {");
            self.line("        VirtualKeyCode::Left => Some(\"ArrowLeft\"),");
            self.line("        VirtualKeyCode::Right => Some(\"ArrowRight\"),");
            self.line("        VirtualKeyCode::Up => Some(\"ArrowUp\"),");
            self.line("        VirtualKeyCode::Down => Some(\"ArrowDown\"),");
            self.line("        VirtualKeyCode::Space => Some(\"Space\"),");
            self.line("        VirtualKeyCode::Escape => Some(\"Escape\"),");
            self.line("        VirtualKeyCode::Return => Some(\"Enter\"),");
            self.line("        VirtualKeyCode::W => Some(\"KeyW\"),");
            self.line("        VirtualKeyCode::A => Some(\"KeyA\"),");
            self.line("        VirtualKeyCode::S => Some(\"KeyS\"),");
            self.line("        VirtualKeyCode::D => Some(\"KeyD\"),");
            self.line("        _ => None,");
            self.line("    }");
            self.line("};");
            self.line("event_loop.run_return(|event, _, flow| {");
            self.indent += 1;
            self.line("*flow = ControlFlow::Poll;");
            self.line("match event {");
            self.indent += 1;
            self.line("Event::WindowEvent { event: WindowEvent::CloseRequested, .. } => { *flow = ControlFlow::Exit; }");
            self.line("Event::WindowEvent { event: WindowEvent::KeyboardInput { input: KeyboardInput { virtual_keycode: Some(vk), state, .. }, .. }, .. } => {");
            self.indent += 1;
            self.line("if let Some(kname) = map_key(vk) {");
            self.line("    if let Some(res) = app.world.getResource(Arc::<str>::from(\"ButtonInput\")) {");
            self.line("        if let Some(mut inp) = res.boring_as_any().downcast_ref::<ButtonInput<KeyCode>>().cloned() {");
            self.line("            match state { ElementState::Pressed => inp.pressKey(Arc::<str>::from(kname)), ElementState::Released => inp.releaseKey(Arc::<str>::from(kname)) }");
            self.line("            app.world.insertResource(Arc::<str>::from(\"ButtonInput\"), Arc::new(inp) as Arc<dyn Resource>);");
            self.line("        }");
            self.line("    }");
            self.line("}");
            self.indent -= 1;
            self.line("}");
            self.line("Event::MainEventsCleared => { window.request_redraw(); }");
            self.line("Event::RedrawRequested(_) => {");
            self.indent += 1;
            self.line("let now = std::time::Instant::now();");
            self.line("let dt = now.duration_since(last_frame).as_secs_f64().min(0.1);");
            self.line("last_frame = now;");
            self.line("if let Some(res) = app.world.getResource(Arc::<str>::from(\"Time\")) {");
            self.line("    if let Some(mut tm) = res.boring_as_any().downcast_ref::<Time>().cloned() {");
            self.line("        tm.advanceBy(dt);");
            self.line("        app.world.insertResource(Arc::<str>::from(\"Time\"), Arc::new(tm) as Arc<dyn Resource>);");
            self.line("    }");
            self.line("}");
            for sys in &fixed_update_systems {
                emit_sys_call(self, sys);
            }
            for sys in &update_systems {
                emit_sys_call(self, sys);
            }
            for sys in &post_update_systems {
                emit_sys_call(self, sys);
            }
            self.line("render_ecs_2d(&mut app.world, &__clear_color);");
            self.line("if let Some(res) = app.world.getResource(Arc::<str>::from(\"Framebuffer\")) {");
            self.line("    if let Some(fb) = res.boring_as_any().downcast_ref::<Framebuffer>() {");
            self.line("        let w = fb.width.max(1) as u32; let h = fb.height.max(1) as u32;");
            self.line("        if let (Some(nw), Some(nh)) = (NonZeroU32::new(w), NonZeroU32::new(h)) {");
            self.line("            let _ = surface.resize(nw, nh);");
            self.line("            if let Ok(mut buf) = surface.buffer_mut() {");
            self.line("                let n = buf.len().min(fb.pixels.len());");
            self.line("                buf[..n].copy_from_slice(&fb.pixels[..n]);");
            self.line("                let _ = buf.present();");
            self.line("            }");
            self.line("        }");
            self.line("    }");
            self.line("}");
            self.line("if let Some(res) = app.world.getResource(Arc::<str>::from(\"ButtonInput\")) {");
            self.line("    if let Some(mut inp) = res.boring_as_any().downcast_ref::<ButtonInput<KeyCode>>().cloned() {");
            self.line("        inp.clearFrame();");
            self.line("        app.world.insertResource(Arc::<str>::from(\"ButtonInput\"), Arc::new(inp) as Arc<dyn Resource>);");
            self.line("    }");
            self.line("}");
            self.line("app.world.advanceTick();");
            self.indent -= 1;
            self.line("}");
            self.line("_ => {}");
            self.indent -= 1;
            self.line("}");
            self.indent -= 1;
            self.line("});");
            self.indent -= 1;
            self.line("}");
        }
    }
}
