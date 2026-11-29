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
        let mut startup_assets: Vec<LetStmt> = Vec::new();
        let mut startup_entities: Vec<LetStmt> = Vec::new();
        for item in &all_items {
            match item {
                Item::Struct(s) if (s.is_resource || s.is_game) && (s.fields.is_empty() || s.fields.iter().all(|f| f.default.is_some())) => {
                    resources.push(s.name.clone());
                }
                Item::Let(l) if l.is_resource => {
                    resources.push(format!("Res_{}", l.name));
                }
                Item::Let(l) if l.is_asset_let() => {
                    resources.push(format!("Res_{}", l.name));
                    startup_assets.push(l.clone());
                }
                Item::Let(l) if l.is_startup_entity() => {
                    resources.push(format!("Res_{}", l.name));
                    startup_entities.push(l.clone());
                }
                _ => {}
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

        for l in &startup_entities {
            if let Some(Expr { kind: ExprKind::Call(_, args), .. }) = &l.value {
                for a in args {
                    let mut expr = a.value.clone();
                    let mut mentions = false;
                    let mut on_expr = |e: &mut Expr| {
                        if let ExprKind::Var(v) = &e.kind {
                            if v.eq_ignore_ascii_case("camera2d") || v.eq_ignore_ascii_case("camera3d") {
                                mentions = true;
                            }
                        }
                    };
                    let mut on_stmt = |_s: &mut Stmt| {};
                    Walker { expr: &mut on_expr, stmt: &mut on_stmt }.expr(&mut expr);
                    if mentions {
                        has_camera_in_startup = true;
                    }
                }
            }
        }

        if !startup_assets.is_empty() || !startup_entities.is_empty() {
            let mut params = vec!["mut commands: Commands".to_string()];
            let mut seen_res = std::collections::HashSet::new();
            for l in startup_assets.iter().chain(startup_entities.iter()) {
                let snake = camel_to_snake(&l.name);
                let param = format!("res_{}", snake);
                if seen_res.insert(param.clone()) {
                    params.push(format!("mut {}: ResMut<Res_{}>", param, l.name));
                }
            }
            // Collect any additional @resource variables or Asset.add(...) calls referenced inside startup assets/entities.
            let mut extra_res = Vec::new();
            let mut asset_add_types = Vec::new();
            for l in startup_assets.iter().chain(startup_entities.iter()) {
                if let Some(val) = &l.value {
                    let mut v_clone = val.clone();
                    let mut on_expr = |e: &mut Expr| {
                        if let ExprKind::MethodCall(obj, method, args) = &e.kind {
                            if matches!(&obj.kind, ExprKind::Var(n) if n == "Asset") && method == "add" && args.len() == 1 {
                                let aty = self.resolve_asset_add_type(&args[0].value);
                                if !asset_add_types.contains(&aty) {
                                    asset_add_types.push(aty);
                                }
                            }
                        }
                        if let ExprKind::Var(v) = &e.kind {
                            if self.ecs_resource_vars.contains(v) {
                                if let Some(info) = self.ecs_resource_info.get(v) {
                                    if seen_res.insert(info.param_name.clone()) {
                                        extra_res.push((info.param_name.clone(), info.rust_type.clone()));
                                    }
                                }
                            }
                        }
                    };
                    let mut on_stmt = |_s: &mut Stmt| {};
                    Walker { expr: &mut on_expr, stmt: &mut on_stmt }.expr(&mut v_clone);
                }
            }
            for (p, rty) in extra_res {
                params.push(format!("{}: Res<{}>", p, rty));
            }
            for aty in asset_add_types {
                let pname = format!("res_assets_{}", camel_to_snake(&aty));
                params.push(format!("mut {}: ResMut<Assets<{}>>", pname, aty));
            }
            self.line(&format!("pub fn __boring_spawn_startup_entities({}) {{", params.join(", ")));
            self.indent += 1;
            let prev_in_ecs = self.in_ecs_query;
            self.in_ecs_query = true;
            for l in &startup_assets {
                let snake = camel_to_snake(&l.name);
                if let Some(val) = &l.value {
                    let emitted = self.emit_expr(val);
                    self.line(&format!("res_{}.0 = {};", snake, emitted));
                }
            }
            fn emit_bevy_entity_bundle(this: &Transpiler, args: &[Arg]) -> String {
                let mut parts: Vec<String> = args
                    .iter()
                    .filter(|a| a.label.as_deref() != Some("children"))
                    .map(|a| this.emit_expr(&a.value))
                    .collect();
                for a in args {
                    if a.label.as_deref() == Some("children") {
                        if let ExprKind::Array(items) = &a.value.kind {
                            let mut child_bundles = Vec::new();
                            for item in items {
                                if let ExprKind::Call(_, child_args) = &item.kind {
                                    child_bundles.push(emit_bevy_entity_bundle(this, child_args));
                                }
                            }
                            if !child_bundles.is_empty() {
                                parts.push(format!("children![{}]", child_bundles.join(", ")));
                            }
                        }
                    }
                }
                match parts.len() {
                    0 => "()".to_string(),
                    1 => format!("({},)", parts[0]),
                    _ => format!("({})", parts.join(", ")),
                }
            }
            for l in &startup_entities {
                let snake = camel_to_snake(&l.name);
                if let Some(Expr { kind: ExprKind::Call(_, args), .. }) = &l.value {
                    if args.is_empty() {
                        self.line(&format!("res_{}.0 = commands.spawn_empty().id();", snake));
                    } else {
                        let bundle = emit_bevy_entity_bundle(self, args);
                        self.line(&format!("res_{}.0 = commands.spawn({}).id();", snake, bundle));
                    }
                }
            }
            self.in_ecs_query = prev_in_ecs;
            self.indent -= 1;
            self.line("}");
            self.blank();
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

        if !startup_assets.is_empty() || !startup_entities.is_empty() {
            self.line("app.add_systems(PreStartup, __boring_spawn_startup_entities);");
        }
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
        let mut startup_assets: Vec<LetStmt> = Vec::new();
        let mut startup_entities: Vec<LetStmt> = Vec::new();
        let mut state_enums: Vec<String> = Vec::new();
        for item in &all_items {
            match item {
                Item::Struct(s) if (s.is_resource || s.is_game) && (s.fields.is_empty() || s.fields.iter().all(|f| f.default.is_some())) => {
                    resources.push(s.name.clone());
                }
                Item::Let(l) if l.is_resource => {
                    resources.push(format!("Res_{}", l.name));
                }
                Item::Let(l) if l.is_asset_let() => {
                    resources.push(format!("Res_{}", l.name));
                    startup_assets.push(l.clone());
                }
                Item::Let(l) if l.is_startup_entity() => {
                    resources.push(format!("Res_{}", l.name));
                    startup_entities.push(l.clone());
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
            for (i, &seen) in visited.iter().enumerate().take(n) { if !seen { order.push(i); } }
            let mut opts: Vec<Option<BoringSystemEntry>> = systems.into_iter().map(Some).collect();
            order.into_iter().filter_map(|i| opts[i].take()).collect()
        };

        let mut startup_systems = topo_sort(startup_systems);
        let fixed_update_systems = topo_sort(fixed_update_systems);
        let update_systems = topo_sort(update_systems);
        let post_update_systems = topo_sort(post_update_systems);

        if !startup_assets.is_empty() || !startup_entities.is_empty() {
            self.line("pub fn __boring_spawn_startup_entities(__world: &mut World) {");
            self.indent += 1;
            let mut seen_res: std::collections::HashSet<String> = startup_assets
                .iter()
                .chain(startup_entities.iter())
                .map(|l| format!("res_{}", camel_to_snake(&l.name)))
                .collect();
            let mut asset_add_types: Vec<String> = Vec::new();
            for l in startup_assets.iter().chain(startup_entities.iter()) {
                if let Some(val) = &l.value {
                    let mut v_clone = val.clone();
                    let mut on_expr = |e: &mut Expr| {
                        if let ExprKind::MethodCall(obj, method, args) = &e.kind {
                            if matches!(&obj.kind, ExprKind::Var(n) if n == "Asset") && method == "add" && args.len() == 1 {
                                let aty = self.resolve_asset_add_type(&args[0].value);
                                if !asset_add_types.contains(&aty) {
                                    asset_add_types.push(aty);
                                }
                            }
                        }
                        if let ExprKind::Var(v) = &e.kind {
                            if self.ecs_resource_vars.contains(v) {
                                if let Some(info) = self.ecs_resource_info.get(v) {
                                    if seen_res.insert(info.param_name.clone()) {
                                        let rty = &info.rust_type;
                                        let pname = &info.param_name;
                                        self.line(&format!(
                                            "let {pname} = __world.getResource(Arc::<str>::from(\"{rty}\")).and_then(|r| r.boring_as_any().downcast_ref::<{rty}>().cloned()).unwrap_or_default();"
                                        ));
                                    }
                                }
                            }
                        }
                    };
                    let mut on_stmt = |_s: &mut Stmt| {};
                    Walker { expr: &mut on_expr, stmt: &mut on_stmt }.expr(&mut v_clone);
                }
            }
            for aty in &asset_add_types {
                let pname = format!("res_assets_{}", camel_to_snake(aty));
                let rty = format!("Assets<{}>", aty);
                self.line(&format!(
                    "let mut {pname}: {rty} = __world.getResource(Arc::<str>::from(\"{rty}\")).and_then(|r| r.boring_as_any().downcast_ref::<{rty}>().cloned()).unwrap_or_default();"
                ));
            }
            let prev_in_ecs = self.in_ecs_query;
            self.in_ecs_query = true;
            for l in &startup_assets {
                let snake = camel_to_snake(&l.name);
                if let Some(val) = &l.value {
                    let emitted = self.emit_expr(val);
                    self.line(&format!("let res_{snake} = Res_{}({emitted});", l.name));
                    self.line(&format!(
                        "__world.insertResource(Arc::<str>::from(\"Res_{}\"), Arc::new(res_{snake}.clone()) as Arc<dyn Resource>);",
                        l.name
                    ));
                }
            }
            for l in &startup_entities {
                let snake = camel_to_snake(&l.name);
                if let Some(Expr { kind: ExprKind::Call(_, args), .. }) = &l.value {
                    let spawn_block = self.emit_boring_spawn_block(args, false);
                    self.line(&format!("let __e_{snake} = {spawn_block};"));
                    self.line(&format!("let res_{snake} = Res_{}(__e_{snake}.clone());", l.name));
                    self.line(&format!(
                        "__world.insertResource(Arc::<str>::from(\"Res_{}\"), Arc::new(res_{snake}.clone()) as Arc<dyn Resource>);",
                        l.name
                    ));
                }
            }
            self.in_ecs_query = prev_in_ecs;
            for aty in &asset_add_types {
                let pname = format!("res_assets_{}", camel_to_snake(aty));
                let rty = format!("Assets<{}>", aty);
                self.line(&format!(
                    "__world.insertResource(Arc::<str>::from(\"{rty}\"), Arc::new({pname}) as Arc<dyn Resource>);"
                ));
            }
            self.indent -= 1;
            self.line("}");
            self.blank();
            startup_systems.insert(0, BoringSystemEntry {
                fn_name: "__boring_spawn_startup_entities".to_string(),
                raw_name: "__boring_spawn_startup_entities".to_string(),
                after: Vec::new(),
                before: Vec::new(),
                states: Vec::new(),
            });
        }

        // Emit observer dispatchers
        let mut obs_events: Vec<String> = observers.keys().cloned().collect();
        obs_events.sort();
        for ev in &obs_events {
            self.line(&format!("pub fn __boring_trigger_{ev}(__world: &mut World, __event: &{ev}) {{"));
            self.indent += 1;
            self.line("let __trigger = On { event: __event.clone() };");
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
        self.line("app.world.insertResource(Arc::<str>::from(\"ButtonInput<MouseButton>\"), Arc::new(ButtonInput::<MouseButton>::new()) as Arc<dyn Resource>);");
        self.line("app.world.insertResource(Arc::<str>::from(\"MessageReader<KeyboardInput>\"), Arc::new(MessageReader::<KeyboardInput>::new()) as Arc<dyn Resource>);");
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
        self.line("let __cam3d = __world.queryEntities(&vec![Arc::<str>::from(\"Camera3d\"), Arc::<str>::from(\"Transform\")], &vec![]);");
        self.line("let __meshes3d = __world.queryEntities(&vec![Arc::<str>::from(\"Mesh3d\"), Arc::<str>::from(\"Transform\")], &vec![]);");
        self.line("let mut __cleared = false;");
        self.line("if !__cam3d.is_empty() && !__meshes3d.is_empty() {");
        self.indent += 1;
        self.line("fb.clear(clear_color.clone());");
        self.line("__cleared = true;");
        self.line("let cam_t = __world.getComponent(&__cam3d[0], Arc::<str>::from(\"Transform\")).and_then(|c| c.boring_as_any().downcast_ref::<Transform>().cloned()).unwrap_or_default();");
        self.line("let __meshes_res = __world.getResource(Arc::<str>::from(\"Assets<Mesh>\")).and_then(|r| r.boring_as_any().downcast_ref::<Assets<Mesh>>().cloned()).unwrap_or_default();");
        self.line("let __mats_res = __world.getResource(Arc::<str>::from(\"Assets<StandardMaterial>\")).and_then(|r| r.boring_as_any().downcast_ref::<Assets<StandardMaterial>>().cloned()).unwrap_or_default();");
        self.line("let w = fb.width.max(1) as usize; let h = fb.height.max(1) as usize;");
        self.line("let mut zbuf = vec![f32::INFINITY; w * h];");
        self.line("let rot_vec = |q: &Quat, v: [f32; 3]| -> [f32; 3] {");
        self.line("    let u = [q.x, q.y, q.z]; let s = q.w;");
        self.line("    let dot_uv = u[0]*v[0] + u[1]*v[1] + u[2]*v[2];");
        self.line("    let dot_uu = u[0]*u[0] + u[1]*u[1] + u[2]*u[2];");
        self.line("    let cross = [u[1]*v[2]-u[2]*v[1], u[2]*v[0]-u[0]*v[2], u[0]*v[1]-u[1]*v[0]];");
        self.line("    [2.0*dot_uv*u[0] + (s*s - dot_uu)*v[0] + 2.0*s*cross[0],");
        self.line("     2.0*dot_uv*u[1] + (s*s - dot_uu)*v[1] + 2.0*s*cross[1],");
        self.line("     2.0*dot_uv*u[2] + (s*s - dot_uu)*v[2] + 2.0*s*cross[2]]");
        self.line("};");
        self.line("let cam_inv_q = Quat { x: -cam_t.rotation.x, y: -cam_t.rotation.y, z: -cam_t.rotation.z, w: cam_t.rotation.w };");
        self.line("let cam_pos = [cam_t.translation.x, cam_t.translation.y, cam_t.translation.z];");
        self.line("let mut dir_lights: Vec<([f32; 3], [f32; 3])> = Vec::new();");
        self.line("for __le in __world.queryEntities(&vec![Arc::<str>::from(\"DirectionalLight\"), Arc::<str>::from(\"Transform\")], &vec![]) {");
        self.line("    if let (Some(dl), Some(lt)) = (__world.getComponent(&__le, Arc::<str>::from(\"DirectionalLight\")).and_then(|c| c.boring_as_any().downcast_ref::<DirectionalLight>().cloned()), __world.getComponent(&__le, Arc::<str>::from(\"Transform\")).and_then(|c| c.boring_as_any().downcast_ref::<Transform>().cloned())) {");
        self.line("        let fwd = rot_vec(&lt.rotation, [0.0, 0.0, -1.0]);");
        self.line("        let ldir = [-fwd[0], -fwd[1], -fwd[2]];");
        self.line("        let str_l = (dl.illuminance / 5000.0).clamp(0.1, 1.5);");
        self.line("        dir_lights.push((ldir, [dl.color.r * str_l, dl.color.g * str_l, dl.color.b * str_l]));");
        self.line("    }");
        self.line("}");
        self.line("let mut pt_lights: Vec<([f32; 3], f32, [f32; 3])> = Vec::new();");
        self.line("for __le in __world.queryEntities(&vec![Arc::<str>::from(\"PointLight\"), Arc::<str>::from(\"Transform\")], &vec![]) {");
        self.line("    if let (Some(pl), Some(lt)) = (__world.getComponent(&__le, Arc::<str>::from(\"PointLight\")).and_then(|c| c.boring_as_any().downcast_ref::<PointLight>().cloned()), __world.getComponent(&__le, Arc::<str>::from(\"Transform\")).and_then(|c| c.boring_as_any().downcast_ref::<Transform>().cloned())) {");
        self.line("        let str_p = (pl.intensity / 1_500_000.0).clamp(0.2, 2.0);");
        self.line("        pt_lights.push(([lt.translation.x, lt.translation.y, lt.translation.z], pl.range.max(1.0), [pl.color.r * str_p, pl.color.g * str_p, pl.color.b * str_p]));");
        self.line("    }");
        self.line("}");
        self.line("let f_scale = (h as f32) / (2.0 * (22.5_f32.to_radians()).tan());");
        self.line("for __me in __meshes3d {");
        self.line("    let Some(t) = __world.getComponent(&__me, Arc::<str>::from(\"Transform\")).and_then(|c| c.boring_as_any().downcast_ref::<Transform>().cloned()) else { continue; };");
        self.line("    let Some(m3) = __world.getComponent(&__me, Arc::<str>::from(\"Mesh3d\")).and_then(|c| c.boring_as_any().downcast_ref::<Mesh3d>().cloned()) else { continue; };");
        self.line("    let mesh = __meshes_res.get(&m3.mesh).cloned().unwrap_or_default();");
        self.line("    let base_col = __world.getComponent(&__me, Arc::<str>::from(\"MeshMaterial3d\")).and_then(|c| c.boring_as_any().downcast_ref::<MeshMaterial3d<StandardMaterial>>().cloned()).and_then(|mm| __mats_res.get(&mm.material).map(|m| m.base_color.clone())).unwrap_or_else(Color::white);");
        self.line("    let mut tris: Vec<([f32; 3], [f32; 3], [f32; 3], [f32; 3])> = Vec::new();");
        self.line("    if mesh.kind == 2 {");
        self.line("        let hx = mesh.size_x * 0.5; let hz = mesh.size_z * 0.5; let n = [0.0, 1.0, 0.0];");
        self.line("        tris.push(([-hx, 0.0, -hz], [-hx, 0.0, hz], [hx, 0.0, hz], n));");
        self.line("        tris.push(([-hx, 0.0, -hz], [hx, 0.0, hz], [hx, 0.0, -hz], n));");
        self.line("    } else if mesh.kind == 1 {");
        self.line("        let hx = mesh.size_x * 0.5; let hy = mesh.size_y * 0.5; let hz = mesh.size_z * 0.5;");
        self.line("        let faces: [([f32; 3], [f32; 3], [f32; 3], [f32; 3], [f32; 3]); 6] = [");
        self.line("            ([-hx,-hy, hz], [ hx,-hy, hz], [ hx, hy, hz], [-hx, hy, hz], [ 0.0, 0.0, 1.0]),");
        self.line("            ([ hx,-hy,-hz], [-hx,-hy,-hz], [-hx, hy,-hz], [ hx, hy,-hz], [ 0.0, 0.0,-1.0]),");
        self.line("            ([-hx, hy, hz], [ hx, hy, hz], [ hx, hy,-hz], [-hx, hy,-hz], [ 0.0, 1.0, 0.0]),");
        self.line("            ([-hx,-hy,-hz], [ hx,-hy,-hz], [ hx,-hy, hz], [-hx,-hy, hz], [ 0.0,-1.0, 0.0]),");
        self.line("            ([ hx,-hy, hz], [ hx,-hy,-hz], [ hx, hy,-hz], [ hx, hy, hz], [ 1.0, 0.0, 0.0]),");
        self.line("            ([-hx,-hy,-hz], [-hx,-hy, hz], [-hx, hy, hz], [-hx, hy,-hz], [-1.0, 0.0, 0.0]),");
        self.line("        ];");
        self.line("        for (a, b, c, d, n) in faces { tris.push((a, b, c, n)); tris.push((a, c, d, n)); }");
        self.line("    } else {");
        self.line("        let r = mesh.size_x; let stacks = 10usize; let slices = 16usize;");
        self.line("        for i in 0..stacks {");
        self.line("            let p0 = std::f32::consts::PI * (i as f32) / (stacks as f32); let p1 = std::f32::consts::PI * ((i + 1) as f32) / (stacks as f32);");
        self.line("            for j in 0..slices {");
        self.line("                let t0 = 2.0 * std::f32::consts::PI * (j as f32) / (slices as f32); let t1 = 2.0 * std::f32::consts::PI * ((j + 1) as f32) / (slices as f32);");
        self.line("                let sph = |p: f32, th: f32| -> [f32; 3] { [r * p.sin() * th.cos(), r * p.cos(), r * p.sin() * th.sin()] };");
        self.line("                let v00 = sph(p0, t0); let v10 = sph(p1, t0); let v11 = sph(p1, t1); let v01 = sph(p0, t1);");
        self.line("                let avg = |a: [f32; 3], b: [f32; 3], c: [f32; 3]| -> [f32; 3] { let nx = a[0]+b[0]+c[0]; let ny = a[1]+b[1]+c[1]; let nz = a[2]+b[2]+c[2]; let l = (nx*nx+ny*ny+nz*nz).sqrt().max(1e-5); [nx/l, ny/l, nz/l] };");
        self.line("                tris.push((v00, v10, v11, avg(v00, v10, v11))); tris.push((v00, v11, v01, avg(v00, v11, v01)));");
        self.line("            }");
        self.line("        }");
        self.line("    }");
        self.line("    for (v0, v1, v2, ln) in tris {");
        self.line("        let xf = |p: [f32; 3]| -> [f32; 3] { let sp = [p[0]*t.scale.x, p[1]*t.scale.y, p[2]*t.scale.z]; let rp = rot_vec(&t.rotation, sp); [rp[0]+t.translation.x, rp[1]+t.translation.y, rp[2]+t.translation.z] };");
        self.line("        let w0 = xf(v0); let w1 = xf(v1); let w2 = xf(v2);");
        self.line("        let wn = rot_vec(&t.rotation, ln);");
        self.line("        let to_cam = |wp: [f32; 3]| -> [f32; 3] { rot_vec(&cam_inv_q, [wp[0]-cam_pos[0], wp[1]-cam_pos[1], wp[2]-cam_pos[2]]) };");
        self.line("        let c0 = to_cam(w0); let c1 = to_cam(w1); let c2 = to_cam(w2);");
        self.line("        if c0[2] > -0.1 || c1[2] > -0.1 || c2[2] > -0.1 { continue; }");
        self.line("        let proj = |cp: [f32; 3]| -> (f32, f32, f32) { let iz = -1.0 / cp[2]; (cp[0]*iz*f_scale + (w as f32)*0.5, (h as f32)*0.5 - cp[1]*iz*f_scale, -cp[2]) };");
        self.line("        let p0 = proj(c0); let p1 = proj(c1); let p2 = proj(c2);");
        self.line("        let area = (p1.0 - p0.0) * (p2.1 - p0.1) - (p2.0 - p0.0) * (p1.1 - p0.1);");
        self.line("        if area >= 0.0 { continue; }");
        self.line("        let wc = [(w0[0]+w1[0]+w2[0])/3.0, (w0[1]+w1[1]+w2[1])/3.0, (w0[2]+w1[2]+w2[2])/3.0];");
        self.line("        let mut lr = 0.25_f32; let mut lg = 0.25_f32; let mut lb = 0.28_f32;");
        self.line("        for (ld, lc) in &dir_lights { let ndotl = (wn[0]*ld[0]+wn[1]*ld[1]+wn[2]*ld[2]).max(0.0); lr += lc[0]*ndotl; lg += lc[1]*ndotl; lb += lc[2]*ndotl; }");
        self.line("        for (lp, lrng, lc) in &pt_lights { let dx = lp[0]-wc[0]; let dy = lp[1]-wc[1]; let dz = lp[2]-wc[2]; let d = (dx*dx+dy*dy+dz*dz).sqrt().max(0.01); if d < *lrng { let att = 1.0 - (d / *lrng); let ndotl = ((wn[0]*dx+wn[1]*dy+wn[2]*dz)/d).max(0.0); lr += lc[0]*ndotl*att; lg += lc[1]*ndotl*att; lb += lc[2]*ndotl*att; } }");
        self.line("        let fr = (base_col.r * lr).clamp(0.0, 1.0); let fg = (base_col.g * lg).clamp(0.0, 1.0); let fb_c = (base_col.b * lb).clamp(0.0, 1.0);");
        self.line("        let packed = fb.packColor(&Color::srgb(fr, fg, fb_c));");
        self.line("        let min_x = p0.0.min(p1.0).min(p2.0).floor().max(0.0) as usize;");
        self.line("        let max_x = p0.0.max(p1.0).max(p2.0).ceil().min((w - 1) as f32) as usize;");
        self.line("        let min_y = p0.1.min(p1.1).min(p2.1).floor().max(0.0) as usize;");
        self.line("        let max_y = p0.1.max(p1.1).max(p2.1).ceil().min((h - 1) as f32) as usize;");
        self.line("        for py in min_y..=max_y { for px in min_x..=max_x {");
        self.line("            let fx = px as f32 + 0.5; let fy = py as f32 + 0.5;");
        self.line("            let w_0 = ((p2.0 - p1.0)*(fy - p1.1) - (p2.1 - p1.1)*(fx - p1.0)) / area;");
        self.line("            let w_1 = ((p0.0 - p2.0)*(fy - p2.1) - (p0.1 - p2.1)*(fx - p2.0)) / area;");
        self.line("            let w_2 = 1.0 - w_0 - w_1;");
        self.line("            if w_0 >= 0.0 && w_1 >= 0.0 && w_2 >= 0.0 {");
        self.line("                let pz = w_0 * p0.2 + w_1 * p1.2 + w_2 * p2.2;");
        self.line("                let idx = py * w + px;");
        self.line("                if pz < zbuf[idx] { zbuf[idx] = pz; fb.pixels[idx] = packed; }");
        self.line("            }");
        self.line("        } }");
        self.line("    }");
        self.line("}");
        self.indent -= 1;
        self.line("}");
        self.line("let __color_mats = __world.getResource(Arc::<str>::from(\"Assets<ColorMaterial>\")).and_then(|r| r.boring_as_any().downcast_ref::<Assets<ColorMaterial>>().cloned());");
        self.line("let __images_res = __world.getResource(Arc::<str>::from(\"Assets<Image>\")).and_then(|r| r.boring_as_any().downcast_ref::<Assets<Image>>().cloned());");
        self.line("let __entities = __world.queryEntities(&vec![Arc::<str>::from(\"Transform\")], &vec![]);");
        self.line("let mut __draw: Vec<(f32, f32, f32, f32, f32, Color, bool, Option<(isize, isize, Vec<u8>, bool, bool)>)> = Vec::new();");
        self.line("for __e in __entities {");
        self.indent += 1;
        self.line("if __world.getComponent(&__e, Arc::<str>::from(\"Visibility\")).and_then(|c| c.boring_as_any().downcast_ref::<Visibility>().cloned()) == Some(Visibility::Hidden) { continue; }");
        self.line("let Some(t) = __world.getComponent(&__e, Arc::<str>::from(\"Transform\")).and_then(|c| c.boring_as_any().downcast_ref::<Transform>().cloned()) else { continue; };");
        self.line("if let Some(sp) = __world.getComponent(&__e, Arc::<str>::from(\"Sprite\")).and_then(|c| c.boring_as_any().downcast_ref::<Sprite>().cloned()) {");
        self.indent += 1;
        self.line("let __img_opt = if sp.image.id > 0 { __images_res.as_ref().and_then(|im| im.get(&sp.image)).and_then(|img| img.data.as_ref().map(|d| (img.width_px, img.height_px, d.clone(), sp.flip_x, sp.flip_y))) } else { None };");
        self.line("let (rw, rh) = match sp.custom_size { Some(sz) => (sz.x * t.scale.x, sz.y * t.scale.y), None => if let Some((iw, ih, _, _, _)) = &__img_opt { ((*iw as f32) * t.scale.x, (*ih as f32) * t.scale.y) } else { (t.scale.x, t.scale.y) } };");
        self.line("__draw.push((t.translation.z, t.translation.x, t.translation.y, rw, rh, sp.color, false, __img_opt));");
        self.indent -= 1;
        self.line("} else if __world.hasComponent(&__e, Arc::<str>::from(\"Mesh2d\")) {");
        self.indent += 1;
        self.line("let __mcol = __world.getComponent(&__e, Arc::<str>::from(\"MeshMaterial2d\")).and_then(|c| c.boring_as_any().downcast_ref::<MeshMaterial2d<ColorMaterial>>().cloned()).and_then(|mm| __color_mats.as_ref().and_then(|am| am.get(&mm.material).map(|m| m.color.clone()))).unwrap_or_else(|| Color::srgb(1.0, 0.5, 0.5));");
        self.line("__draw.push((t.translation.z, t.translation.x, t.translation.y, t.scale.x, t.scale.y, __mcol, true, None));");
        self.indent -= 1;
        self.line("}");
        self.indent -= 1;
        self.line("}");
        self.line("let __text_entities = __world.queryEntities(&vec![Arc::<str>::from(\"Text\")], &vec![]);");
        self.line("let __text2d_entities = __world.queryEntities(&vec![Arc::<str>::from(\"Text2d\"), Arc::<str>::from(\"Transform\")], &vec![]);");
        self.line("let __text_writer = __world.getResource(Arc::<str>::from(\"TextUiWriter\")).and_then(|r| r.boring_as_any().downcast_ref::<TextUiWriter>().cloned());");
        self.line("if !__draw.is_empty() || !__text_entities.is_empty() || !__text2d_entities.is_empty() || __cleared {");
        self.indent += 1;
        self.line("if !__cleared { fb.clear(clear_color.clone()); }");
        self.line("__draw.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));");
        self.line("for (_, cx, cy, rw, rh, col, is_circle, img_opt) in __draw {");
        self.indent += 1;
        self.line("if let Some((iw, ih, data, flip_x, flip_y)) = img_opt {");
        self.line("    let fw = fb.width.max(1); let fh = fb.height.max(1);");
        self.line("    let dw = rw.abs().round() as isize; let dh = rh.abs().round() as isize;");
        self.line("    if dw > 0 && dh > 0 && iw > 0 && ih > 0 {");
        self.line("        let sx0 = ((fw as f32) * 0.5 + cx - (dw as f32) * 0.5).round() as isize;");
        self.line("        let sy0 = ((fh as f32) * 0.5 - cy - (dh as f32) * 0.5).round() as isize;");
        self.line("        for dy in 0..dh { let py = sy0 + dy; if py < 0 || py >= fh { continue; }");
        self.line("            let src_y = if flip_y { ih - 1 - (dy * ih / dh) } else { dy * ih / dh };");
        self.line("            for dx in 0..dw { let px = sx0 + dx; if px < 0 || px >= fw { continue; }");
        self.line("                let src_x = if flip_x { iw - 1 - (dx * iw / dw) } else { dx * iw / dw };");
        self.line("                let si = ((src_y * iw + src_x) * 4) as usize;");
        self.line("                if si + 3 < data.len() {");
        self.line("                    let sa = (data[si + 3] as f32 / 255.0) * col.a;");
        self.line("                    if sa > 0.01 {");
        self.line("                        let sr = (data[si] as f32 * col.r).min(255.0) as u32; let sg = (data[si + 1] as f32 * col.g).min(255.0) as u32; let sb = (data[si + 2] as f32 * col.b).min(255.0) as u32;");
        self.line("                        let di = (py * fw + px) as usize;");
        self.line("                        if sa >= 0.99 { fb.pixels[di] = (0xFF << 24) | (sr << 16) | (sg << 8) | sb; }");
        self.line("                        else { let dst = fb.pixels[di]; let dr = (dst >> 16) & 0xFF; let dg = (dst >> 8) & 0xFF; let db = dst & 0xFF; let ia = 1.0 - sa; let nr = ((sr as f32 * sa + dr as f32 * ia) as u32).min(255); let ng = ((sg as f32 * sa + dg as f32 * ia) as u32).min(255); let nb = ((sb as f32 * sa + db as f32 * ia) as u32).min(255); fb.pixels[di] = (0xFF << 24) | (nr << 16) | (ng << 8) | nb; }");
        self.line("                    }");
        self.line("                }");
        self.line("            }");
        self.line("        }");
        self.line("    }");
        self.line("} else if is_circle { fb.fillCircle((cx) as f32, (cy) as f32, (rw.abs() / 2.0) as f32, &col); } else { fb.fillRect((cx) as f32, (cy) as f32, (rw.abs()) as f32, (rh.abs()) as f32, &col); }");
        self.indent -= 1;
        self.line("}");
        self.line("for __t2 in __text2d_entities {");
        self.line("    if __world.getComponent(&__t2, Arc::<str>::from(\"Visibility\")).and_then(|c| c.boring_as_any().downcast_ref::<Visibility>().cloned()) == Some(Visibility::Hidden) { continue; }");
        self.line("    if let (Some(t2), Some(tf)) = (__world.getComponent(&__t2, Arc::<str>::from(\"Text2d\")).and_then(|c| c.boring_as_any().downcast_ref::<Text2d>().cloned()), __world.getComponent(&__t2, Arc::<str>::from(\"Transform\")).and_then(|c| c.boring_as_any().downcast_ref::<Transform>().cloned())) {");
        self.line("        if !t2.value.is_empty() {");
        self.line("            let col = __world.getComponent(&__t2, Arc::<str>::from(\"TextColor\")).and_then(|c| c.boring_as_any().downcast_ref::<TextColor>().cloned()).map(|tc| tc.color).unwrap_or_else(|| Color::black());");
        self.line("            let sx = ((fb.width as f32) * 0.5 + tf.translation.x) as isize;");
        self.line("            let sy = ((fb.height as f32) * 0.5 - tf.translation.y) as isize;");
        self.line("            fb.drawText(sx, sy, t2.value, &col, 2);");
        self.line("        }");
        self.line("    }");
        self.line("}");
        self.line("for __te in __text_entities {");
        self.indent += 1;
        self.line("if let Some(t) = __world.getComponent(&__te, Arc::<str>::from(\"Text\")).and_then(|c| c.boring_as_any().downcast_ref::<Text>().cloned()) {");
        self.indent += 1;
        self.line("let col = __world.getComponent(&__te, Arc::<str>::from(\"TextColor\")).and_then(|c| c.boring_as_any().downcast_ref::<TextColor>().cloned()).map(|tc| tc.color).unwrap_or_else(|| Color::white());");
        self.line("let (tx, ty) = __world.getComponent(&__te, Arc::<str>::from(\"Node\")).and_then(|c| c.boring_as_any().downcast_ref::<Node>().cloned()).map(|n| (match n.left { Val::Px(v) => v as isize, _ => 12 }, match n.top { Val::Px(v) => v as isize, _ => 12 })).unwrap_or((12, 12));");
        self.line("let mut __full_text = __text_writer.as_ref().and_then(|w| w.spans.get(&Arc::<str>::from(format!(\"{}:0\", __te.id))).cloned()).unwrap_or_else(|| t.value.clone()).to_string();");
        self.line("if let Some(ch) = __world.getComponent(&__te, Arc::<str>::from(\"Children\")).and_then(|c| c.boring_as_any().downcast_ref::<Children>().cloned()) {");
        self.line("    for (idx, ce) in ch.entities.iter().enumerate() {");
        self.line("        let span_idx = idx + 1;");
        self.line("        let span_str = __text_writer.as_ref().and_then(|w| w.spans.get(&Arc::<str>::from(format!(\"{}:{}\", __te.id, span_idx))).cloned()).or_else(|| __world.getComponent(ce, Arc::<str>::from(\"TextSpan\")).and_then(|c| c.boring_as_any().downcast_ref::<TextSpan>().map(|ts| ts.value.clone())));");
        self.line("        if let Some(s) = span_str { __full_text.push_str(&s); }");
        self.line("    }");
        self.line("}");
        self.line("fb.drawText(tx, ty, Arc::<str>::from(__full_text), &col, 2);");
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
            self.line("use winit::event::{ElementState, Event, KeyboardInput as WinitKeyboardInput, MouseButton as WinitMouseButton, VirtualKeyCode, WindowEvent};");
            self.line("use winit::event_loop::{ControlFlow, EventLoop};");
            self.line("use winit::platform::run_return::EventLoopExtRunReturn;");
            self.line("use std::num::NonZeroU32;");
            self.line(&format!("let __clear_color = {clear_color_expr};"));
            self.line("if app.world.queryEntities(&vec![Arc::<str>::from(\"Window\")], &vec![]).is_empty() {");
            self.line(&format!("    let __we = app.world.spawnEmpty(); app.world.insertComponent(&__we, Arc::<str>::from(\"Window\"), Arc::new(Window {{ title: Arc::<str>::from(\"{}\"), widthPx: {fb_width}.0, heightPx: {fb_height}.0, cursor_pos: None }}) as Arc<dyn Component>);", escape_str(&title)));
            self.line("}");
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
            self.line("        VirtualKeyCode::P => Some(\"KeyP\"),");
            self.line("        VirtualKeyCode::B => Some(\"KeyB\"),");
            self.line("        VirtualKeyCode::C => Some(\"KeyC\"),");
            self.line("        VirtualKeyCode::E => Some(\"KeyE\"),");
            self.line("        VirtualKeyCode::F => Some(\"KeyF\"),");
            self.line("        VirtualKeyCode::G => Some(\"KeyG\"),");
            self.line("        VirtualKeyCode::H => Some(\"KeyH\"),");
            self.line("        VirtualKeyCode::I => Some(\"KeyI\"),");
            self.line("        VirtualKeyCode::J => Some(\"KeyJ\"),");
            self.line("        VirtualKeyCode::K => Some(\"KeyK\"),");
            self.line("        VirtualKeyCode::L => Some(\"KeyL\"),");
            self.line("        VirtualKeyCode::M => Some(\"KeyM\"),");
            self.line("        VirtualKeyCode::N => Some(\"KeyN\"),");
            self.line("        VirtualKeyCode::O => Some(\"KeyO\"),");
            self.line("        VirtualKeyCode::Q => Some(\"KeyQ\"),");
            self.line("        VirtualKeyCode::R => Some(\"KeyR\"),");
            self.line("        VirtualKeyCode::T => Some(\"KeyT\"),");
            self.line("        VirtualKeyCode::U => Some(\"KeyU\"),");
            self.line("        VirtualKeyCode::V => Some(\"KeyV\"),");
            self.line("        VirtualKeyCode::X => Some(\"KeyX\"),");
            self.line("        VirtualKeyCode::Y => Some(\"KeyY\"),");
            self.line("        VirtualKeyCode::Z => Some(\"KeyZ\"),");
            self.line("        VirtualKeyCode::Key0 => Some(\"Digit0\"),");
            self.line("        VirtualKeyCode::Key1 => Some(\"Digit1\"),");
            self.line("        VirtualKeyCode::Key2 => Some(\"Digit2\"),");
            self.line("        VirtualKeyCode::Key3 => Some(\"Digit3\"),");
            self.line("        VirtualKeyCode::Key4 => Some(\"Digit4\"),");
            self.line("        VirtualKeyCode::Key5 => Some(\"Digit5\"),");
            self.line("        VirtualKeyCode::Key6 => Some(\"Digit6\"),");
            self.line("        VirtualKeyCode::Key7 => Some(\"Digit7\"),");
            self.line("        VirtualKeyCode::Key8 => Some(\"Digit8\"),");
            self.line("        VirtualKeyCode::Key9 => Some(\"Digit9\"),");
            self.line("        VirtualKeyCode::Back => Some(\"Backspace\"),");
            self.line("        VirtualKeyCode::Tab => Some(\"Tab\"),");
            self.line("        _ => None,");
            self.line("    }");
            self.line("};");
            self.line("event_loop.run_return(|event, _, flow| {");
            self.indent += 1;
            self.line("*flow = ControlFlow::Poll;");
            self.line("match event {");
            self.indent += 1;
            self.line("Event::WindowEvent { event: WindowEvent::CloseRequested, .. } => { *flow = ControlFlow::Exit; }");
            self.line("Event::WindowEvent { event: WindowEvent::KeyboardInput { input: WinitKeyboardInput { virtual_keycode: Some(vk), state, .. }, .. }, .. } => {");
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
            self.line("Event::WindowEvent { event: WindowEvent::MouseInput { state, button, .. }, .. } => {");
            self.line("    let mb = match button { WinitMouseButton::Left => Some(\"Left\"), WinitMouseButton::Right => Some(\"Right\"), WinitMouseButton::Middle => Some(\"Middle\"), _ => None };");
            self.line("    if let Some(mname) = mb {");
            self.line("        if let Some(res) = app.world.getResource(Arc::<str>::from(\"ButtonInput<MouseButton>\")) {");
            self.line("            if let Some(mut inp) = res.boring_as_any().downcast_ref::<ButtonInput<MouseButton>>().cloned() {");
            self.line("                match state { ElementState::Pressed => inp.pressKey(Arc::<str>::from(mname)), ElementState::Released => inp.releaseKey(Arc::<str>::from(mname)) }");
            self.line("                app.world.insertResource(Arc::<str>::from(\"ButtonInput<MouseButton>\"), Arc::new(inp) as Arc<dyn Resource>);");
            self.line("            }");
            self.line("        }");
            self.line("    }");
            self.line("}");
            self.line("Event::WindowEvent { event: WindowEvent::CursorMoved { position, .. }, .. } => {");
            self.line("    for __we in app.world.queryEntities(&vec![Arc::<str>::from(\"Window\")], &vec![]) {");
            self.line("        if let Some(mut win) = app.world.getComponent(&__we, Arc::<str>::from(\"Window\")).and_then(|c| c.boring_as_any().downcast_ref::<Window>().cloned()) {");
            self.line("            win.cursor_pos = Some(Vec2::new(position.x as f32, position.y as f32));");
            self.line("            app.world.insertComponent(&__we, Arc::<str>::from(\"Window\"), Arc::new(win) as Arc<dyn Component>);");
            self.line("        }");
            self.line("    }");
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
            self.line("if let Some(res) = app.world.getResource(Arc::<str>::from(\"ButtonInput<MouseButton>\")) {");
            self.line("    if let Some(mut inp) = res.boring_as_any().downcast_ref::<ButtonInput<MouseButton>>().cloned() {");
            self.line("        inp.clearFrame();");
            self.line("        app.world.insertResource(Arc::<str>::from(\"ButtonInput<MouseButton>\"), Arc::new(inp) as Arc<dyn Resource>);");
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
        self.blank();
        self.line("impl App {");
        self.indent += 1;
        self.line("pub fn run(&mut self) {");
        self.indent += 1;
        if self.config.ecs_window {
            self.line("run_ecs_window(self);");
        } else {
            self.line("run_ecs_app(self);");
        }
        self.indent -= 1;
        self.line("}");
        self.indent -= 1;
        self.line("}");
    }
}
