//! Per-target compile orchestrators.
//!
//! Tier 2.1 follow-up (v0.5.340) — extracts the platform-specific
//! "compile_for_*" functions (iOS / watchOS / android / wearOS / web /
//! WASM widget builds) from `compile.rs`, plus their supporting
//! helpers (`generate_js_bundle`, `find_watchos_swift_runtime`,
//! `find_visionos_swift_runtime`, `apple_sdk_version`,
//! `lookup_bundle_id_from_toml`, `compile_metallib_for_bundle`).
//!
//! All entry points are `pub(super) fn` so the parent `compile.rs`
//! orchestrator can dispatch to them via `targets::compile_for_*`.
//! The supporting helpers stay `pub(super)` for use elsewhere in
//! `compile.rs` (Apple-specific link command construction reads
//! `apple_sdk_version` etc.).

use anyhow::{anyhow, Result};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use crate::OutputFormat;

use super::{CompilationContext, CompileArgs, CompileResult};

pub(super) fn compile_for_x86_com(
    ctx: &CompilationContext,
    args: &CompileArgs,
    format: OutputFormat,
) -> Result<CompileResult> {
    let output_path = args.output.clone().unwrap_or_else(|| {
        let stem = args
            .input
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("out");
        PathBuf::from(format!("{stem}.com"))
    });
    let module = ctx
        .entry_canonical
        .as_ref()
        .and_then(|p| ctx.native_modules.get(p))
        .or_else(|| ctx.native_modules.values().next())
        .ok_or_else(|| {
            anyhow!("x86 raw binary output requires a native TypeScript entry module")
        })?;

    let mut backend = X86Raw16Backend::new();
    backend.emit_stmts(&module.init)?;
    let asm = backend.finish();

    let temp_dir = std::env::temp_dir().join(format!("perry_x86_com_{}", std::process::id()));
    fs::create_dir_all(&temp_dir)?;
    let asm_path = temp_dir.join("program.s");
    let obj_path = temp_dir.join("program.o");
    fs::write(&asm_path, asm)?;

    let as_status = Command::new("as")
        .arg("--32")
        .arg(&asm_path)
        .arg("-o")
        .arg(&obj_path)
        .status()
        .map_err(|e| anyhow!("failed to invoke `as --32`: {e}"))?;
    if !as_status.success() {
        return Err(anyhow!(
            "`as --32` failed while building {}",
            output_path.display()
        ));
    }

    let ld_status = Command::new("ld")
        .args(["-m", "elf_i386", "-Ttext", "0x100", "--oformat", "binary"])
        .arg(&obj_path)
        .arg("-o")
        .arg(&output_path)
        .status()
        .map_err(|e| anyhow!("failed to invoke `ld -m elf_i386`: {e}"))?;
    if !ld_status.success() {
        return Err(anyhow!(
            "`ld -m elf_i386` failed while building {}",
            output_path.display()
        ));
    }

    if !args.keep_intermediates {
        let _ = fs::remove_dir_all(&temp_dir);
    }
    match format {
        OutputFormat::Text => println!("Wrote x86 raw binary: {}", output_path.display()),
        OutputFormat::Json => println!(
            "{{\"output\":\"{}\",\"target\":\"x86-freestanding\"}}",
            output_path.display()
        ),
    }
    Ok(CompileResult {
        output_path,
        target: "x86-freestanding".to_string(),
        bundle_id: None,
        is_dylib: false,
        codegen_cache_stats: None,
    })
}

struct X86Raw16Backend {
    asm: String,
    data: Vec<String>,
    locals: HashMap<perry_types::LocalId, String>,
    next_label: usize,
}

impl X86Raw16Backend {
    fn new() -> Self {
        let mut asm = String::new();
        asm.push_str(".code16\n");
        asm.push_str(".intel_syntax noprefix\n");
        asm.push_str(".global _start\n");
        asm.push_str("_start:\n");
        Self {
            asm,
            data: Vec::new(),
            locals: HashMap::new(),
            next_label: 0,
        }
    }

    fn finish(mut self) -> String {
        if !self.asm.contains("int 0x20") && !self.asm.contains("int 0x21") {
            self.asm.push_str("  ret\n");
        }
        if !self.data.is_empty() {
            self.asm.push_str(".align 2\n");
            for line in self.data {
                self.asm.push_str(&line);
            }
        }
        self.asm
    }

    fn label(&mut self, prefix: &str) -> String {
        let label = format!(".L_{prefix}_{}", self.next_label);
        self.next_label += 1;
        label
    }

    fn local_label(&mut self, id: perry_types::LocalId) -> String {
        if let Some(label) = self.locals.get(&id) {
            return label.clone();
        }
        let label = format!("__perry_local_{id}");
        self.locals.insert(id, label.clone());
        self.data.push(format!("{label}: .word 0\n"));
        label
    }

    fn emit_stmts(&mut self, stmts: &[perry_hir::Stmt]) -> Result<()> {
        for stmt in stmts {
            self.emit_stmt(stmt)?;
        }
        Ok(())
    }

    fn emit_stmt(&mut self, stmt: &perry_hir::Stmt) -> Result<()> {
        match stmt {
            perry_hir::Stmt::Let { id, init, .. } => {
                let label = self.local_label(*id);
                if let Some(init) = init {
                    self.emit_expr_to_reg(init, "ax")?;
                    self.asm
                        .push_str(&format!("  mov WORD PTR [{label}], ax\n"));
                }
                Ok(())
            }
            perry_hir::Stmt::Expr(expr) => {
                self.emit_expr(expr)?;
                Ok(())
            }
            perry_hir::Stmt::Return(_) => {
                self.asm.push_str("  ret\n");
                Ok(())
            }
            perry_hir::Stmt::For {
                init,
                condition,
                update,
                body,
            } => {
                if let Some(init) = init.as_deref() {
                    self.emit_stmt(init)?;
                }
                let head = self.label("for_head");
                let done = self.label("for_done");
                self.asm.push_str(&format!("{head}:\n"));
                if let Some(condition) = condition {
                    self.emit_condition_jump_false(condition, &done)?;
                }
                self.emit_stmts(body)?;
                if let Some(update) = update {
                    self.emit_expr(update)?;
                }
                self.asm.push_str(&format!("  jmp {head}\n"));
                self.asm.push_str(&format!("{done}:\n"));
                Ok(())
            }
            other => Err(anyhow!(
                "x86 raw 16-bit backend does not support statement yet: {:?}",
                other
            )),
        }
    }

    fn emit_expr(&mut self, expr: &perry_hir::Expr) -> Result<()> {
        match expr {
            perry_hir::Expr::Void(inner) => self.emit_expr(inner),
            perry_hir::Expr::X86Interrupt {
                int_no,
                ax,
                bx,
                cx,
                dx,
                si,
                di,
            } => {
                for (reg, value) in [
                    ("ax", ax.as_ref()),
                    ("bx", bx.as_ref()),
                    ("cx", cx.as_ref()),
                    ("dx", dx.as_ref()),
                    ("si", si.as_ref()),
                    ("di", di.as_ref()),
                ] {
                    self.emit_expr_to_reg(value, reg)?;
                }
                self.asm.push_str(&format!("  int 0x{int_no:02x}\n"));
                Ok(())
            }
            perry_hir::Expr::LocalSet(id, value) => {
                let label = self.local_label(*id);
                self.emit_expr_to_reg(value, "ax")?;
                self.asm
                    .push_str(&format!("  mov WORD PTR [{label}], ax\n"));
                Ok(())
            }
            perry_hir::Expr::Update { id, op, .. } => {
                let label = self.local_label(*id);
                let instr = match op {
                    perry_hir::UpdateOp::Increment => "inc",
                    perry_hir::UpdateOp::Decrement => "dec",
                };
                self.asm
                    .push_str(&format!("  {instr} WORD PTR [{label}]\n"));
                Ok(())
            }
            other => Err(anyhow!(
                "x86 raw 16-bit backend does not support expression yet: {:?}",
                other
            )),
        }
    }

    fn emit_expr_to_reg(&mut self, expr: &perry_hir::Expr, reg: &str) -> Result<()> {
        match expr {
            perry_hir::Expr::Integer(n) if (0..=u16::MAX as i64).contains(n) => {
                self.asm
                    .push_str(&format!("  mov {reg}, 0x{:04x}\n", *n as u16));
                Ok(())
            }
            perry_hir::Expr::Number(n)
                if n.fract() == 0.0 && (0.0..=u16::MAX as f64).contains(n) =>
            {
                self.asm
                    .push_str(&format!("  mov {reg}, 0x{:04x}\n", *n as u16));
                Ok(())
            }
            perry_hir::Expr::LocalGet(id) => {
                let label = self.local_label(*id);
                self.asm
                    .push_str(&format!("  mov {reg}, WORD PTR [{label}]\n"));
                Ok(())
            }
            other => Err(anyhow!(
                "x86 raw 16-bit backend requires a 16-bit value expression, got: {:?}",
                other
            )),
        }
    }

    fn emit_condition_jump_false(&mut self, expr: &perry_hir::Expr, target: &str) -> Result<()> {
        match expr {
            perry_hir::Expr::Compare { op, left, right } => {
                self.emit_expr_to_reg(left, "ax")?;
                self.emit_expr_to_reg(right, "bx")?;
                self.asm.push_str("  cmp ax, bx\n");
                let jump = match op {
                    perry_hir::CompareOp::Eq | perry_hir::CompareOp::LooseEq => "jne",
                    perry_hir::CompareOp::Ne | perry_hir::CompareOp::LooseNe => "je",
                    perry_hir::CompareOp::Lt => "jge",
                    perry_hir::CompareOp::Le => "jg",
                    perry_hir::CompareOp::Gt => "jle",
                    perry_hir::CompareOp::Ge => "jl",
                };
                self.asm.push_str(&format!("  {jump} {target}\n"));
                Ok(())
            }
            other => Err(anyhow!(
                "x86 raw 16-bit backend supports compare conditions only, got: {:?}",
                other
            )),
        }
    }
}

pub(super) fn generate_js_bundle(ctx: &CompilationContext, output_dir: &Path) -> Result<PathBuf> {
    let bundle_path = output_dir.join("__perry_js_bundle.js");

    let mut bundle = String::new();
    bundle.push_str("// Auto-generated JS bundle by Perry\n");
    bundle.push_str("// This file contains all JavaScript modules needed at runtime\n\n");

    bundle.push_str("globalThis.__COMPILETS_MODULES = {};\n\n");

    for (specifier, module) in &ctx.js_modules {
        // Escape the source code for embedding
        let escaped_source = module
            .source
            .replace('\\', "\\\\")
            .replace('`', "\\`")
            .replace("${", "\\${");

        bundle.push_str(&format!(
            "globalThis.__COMPILETS_MODULES[{:?}] = `{}`;\n",
            specifier, escaped_source
        ));
    }

    fs::write(&bundle_path, &bundle)?;
    Ok(bundle_path)
}

/// Compile for iOS widget target: emit SwiftUI source for WidgetKit extension.
/// Auto-invokes `swiftc` to produce a built `WidgetExtension.appex/` directory
/// unless `--skip-swift-build` is passed.
pub(super) fn compile_for_ios_widget(
    ctx: &CompilationContext,
    args: &CompileArgs,
    format: OutputFormat,
) -> Result<CompileResult> {
    let app_bundle_id = args
        .app_bundle_id
        .as_deref()
        .ok_or_else(|| anyhow!("--app-bundle-id is required for ios-widget target"))?;

    // Collect all widget declarations from all modules
    let mut widgets: Vec<&perry_hir::ir::WidgetDecl> = Vec::new();
    for hir_module in ctx.native_modules.values() {
        for widget in &hir_module.widgets {
            widgets.push(widget);
        }
    }

    if widgets.is_empty() {
        return Err(anyhow!("No Widget() declarations found. Import {{ Widget }} from 'perry/widget' and call Widget({{...}})."));
    }

    match format {
        OutputFormat::Text => println!(
            "Generating WidgetKit extension ({} widget{})...",
            widgets.len(),
            if widgets.len() == 1 { "" } else { "s" }
        ),
        OutputFormat::Json => {}
    }

    // Determine output directory
    let output_dir = if let Some(ref out) = args.output {
        out.clone()
    } else {
        let stem = args
            .input
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("widget");
        PathBuf::from(format!("{}_widget", stem))
    };

    // Create output directory
    fs::create_dir_all(&output_dir)?;

    // Generate SwiftUI for each widget
    let mut all_swift_files: Vec<(String, String)> = Vec::new();
    let mut bundle_info_plist: Option<String> = None;
    let mut uses_app_intents = false;

    for widget in &widgets {
        let bundle = perry_codegen_swiftui::compile_widget(widget, app_bundle_id)?;

        if !widget.config_params.is_empty() {
            uses_app_intents = true;
        }

        for (filename, source) in &bundle.swift_files {
            let swift_path = output_dir.join(filename);
            fs::write(&swift_path, source)?;
            all_swift_files.push((filename.clone(), source.clone()));
        }

        // Write Info.plist (kept at output_dir for backwards compat with
        // hand-rolled xcodebuild pipelines that consume the unresolved template)
        let plist_path = output_dir.join("Info.plist");
        fs::write(&plist_path, &bundle.info_plist)?;
        bundle_info_plist = Some(bundle.info_plist.clone());
    }

    // Report results
    let total_size: usize = all_swift_files.iter().map(|(_, s)| s.len()).sum();
    let is_simulator = args.target.as_deref() == Some("ios-widget-simulator");
    let sdk = if is_simulator {
        "iphonesimulator"
    } else {
        "iphoneos"
    };
    let target_triple = if is_simulator {
        "arm64-apple-ios17.0-simulator"
    } else {
        "arm64-apple-ios17.0"
    };
    let mut frameworks = vec!["WidgetKit", "SwiftUI"];
    if uses_app_intents {
        frameworks.push("AppIntents");
    }

    let mut built_binary: Option<PathBuf> = None;
    if args.skip_swift_build {
        match format {
            OutputFormat::Text => {
                println!("Widget extension generated: {}/", output_dir.display());
                for (name, source) in &all_swift_files {
                    println!("  {} ({:.1} KB)", name, source.len() as f64 / 1024.0);
                }
                println!("  Info.plist");
                println!("Total: {:.1} KB SwiftUI source", total_size as f64 / 1024.0);
                println!();
                println!("To build the widget extension:");
                println!("  xcrun --sdk {} swiftc -target {} \\", sdk, target_triple);
                for (name, _) in &all_swift_files {
                    println!("    {}/{} \\", output_dir.display(), name);
                }
                let frameworks_str = frameworks
                    .iter()
                    .map(|f| format!("-framework {}", f))
                    .collect::<Vec<_>>()
                    .join(" ");
                println!("    {} \\", frameworks_str);
                println!("    -o {}/WidgetExtension", output_dir.display());
            }
            OutputFormat::Json => {
                println!(
                    "{{\"output\": \"{}\", \"widgets\": {}, \"size\": {}, \"target\": \"ios-widget\", \"built\": false}}",
                    output_dir.display(),
                    widgets.len(),
                    total_size
                );
            }
        }
    } else {
        let info_plist =
            bundle_info_plist.ok_or_else(|| anyhow!("internal: no Info.plist generated"))?;
        let appex_path = build_widget_appex(
            &output_dir,
            &all_swift_files,
            &info_plist,
            sdk,
            target_triple,
            &frameworks,
            "WidgetExtension",
            format,
        )?;
        built_binary = Some(appex_path.clone());
        match format {
            OutputFormat::Text => {
                println!("Widget extension built: {}", appex_path.display());
                for (name, source) in &all_swift_files {
                    println!("  {} ({:.1} KB)", name, source.len() as f64 / 1024.0);
                }
                println!("Total: {:.1} KB SwiftUI source", total_size as f64 / 1024.0);
            }
            OutputFormat::Json => {
                println!(
                    "{{\"output\": \"{}\", \"widgets\": {}, \"size\": {}, \"target\": \"ios-widget\", \"built\": true, \"appex\": \"{}\"}}",
                    output_dir.display(),
                    widgets.len(),
                    total_size,
                    appex_path.display()
                );
            }
        }
    }

    let target_str = args.target.as_deref().unwrap_or("ios-widget").to_string();
    Ok(CompileResult {
        output_path: built_binary.unwrap_or(output_dir),
        target: target_str,
        bundle_id: Some(app_bundle_id.to_string()),
        is_dylib: false,
        codegen_cache_stats: None,
    })
}

/// Build a WidgetKit .appex extension by invoking `xcrun swiftc` on the
/// generated SwiftUI sources. Produces `<output_dir>/<extension_name>.appex/`
/// containing the compiled mach-O binary plus a resolved Info.plist (Xcode
/// build variables like `$(EXECUTABLE_NAME)` substituted to concrete values
/// since there's no Xcode driver doing the substitution).
///
/// Returns the absolute path of the produced `.appex` directory.
fn build_widget_appex(
    output_dir: &Path,
    swift_files: &[(String, String)],
    info_plist: &str,
    sdk: &str,
    target_triple: &str,
    frameworks: &[&str],
    extension_name: &str,
    format: OutputFormat,
) -> Result<PathBuf> {
    // Resolve SDK path up-front so a missing Xcode/CLT toolchain fails with
    // a clearer message than swiftc's own diagnostic.
    let sdk_path_output = Command::new("xcrun")
        .args(["--sdk", sdk, "--show-sdk-path"])
        .output()
        .map_err(|e| {
            anyhow!(
                "Failed to invoke `xcrun --sdk {} --show-sdk-path`: {}. \
                 Install Xcode or the Command Line Tools (`xcode-select --install`), \
                 or pass --skip-swift-build to emit sources only.",
                sdk,
                e
            )
        })?;
    if !sdk_path_output.status.success() {
        return Err(anyhow!(
            "`xcrun --sdk {} --show-sdk-path` failed: {}",
            sdk,
            String::from_utf8_lossy(&sdk_path_output.stderr)
        ));
    }
    let sdk_path = String::from_utf8(sdk_path_output.stdout)?
        .trim()
        .to_string();

    let appex_dir = output_dir.join(format!("{}.appex", extension_name));
    fs::create_dir_all(&appex_dir)?;

    let resolved_plist = info_plist
        .replace("$(EXECUTABLE_NAME)", extension_name)
        .replace("$(PRODUCT_NAME)", extension_name)
        .replace("$(PRODUCT_BUNDLE_PACKAGE_TYPE)", "XPC!");
    fs::write(appex_dir.join("Info.plist"), &resolved_plist)?;

    let binary_path = appex_dir.join(extension_name);

    let mut cmd = Command::new("xcrun");
    cmd.args(["--sdk", sdk, "swiftc"])
        .args(["-target", target_triple])
        .args(["-sdk", &sdk_path])
        .arg("-emit-executable")
        .arg("-parse-as-library")
        .arg("-O");
    for (filename, _) in swift_files {
        cmd.arg(output_dir.join(filename));
    }
    for fw in frameworks {
        cmd.args(["-framework", fw]);
    }
    cmd.arg("-o").arg(&binary_path);

    if matches!(format, OutputFormat::Text) {
        println!("Invoking swiftc → {}", binary_path.display());
    }

    let status = cmd.status().map_err(|e| {
        anyhow!(
            "Failed to invoke swiftc: {}. Install Xcode or the Command Line Tools \
             (`xcode-select --install`), or pass --skip-swift-build to emit sources only.",
            e
        )
    })?;
    if !status.success() {
        return Err(anyhow!(
            "swiftc failed (exit {}). The generated SwiftUI source is at {}/ — \
             rerun with --skip-swift-build to inspect or hand off to xcodebuild.",
            status.code().unwrap_or(-1),
            output_dir.display()
        ));
    }

    Ok(appex_dir)
}

/// Compile for watchOS widget target: emit SwiftUI + native timeline (accessory families)
pub(super) fn compile_for_watchos_widget(
    ctx: &CompilationContext,
    args: &CompileArgs,
    format: OutputFormat,
) -> Result<CompileResult> {
    let app_bundle_id = args
        .app_bundle_id
        .as_deref()
        .ok_or_else(|| anyhow!("--app-bundle-id is required for watchos-widget target"))?;

    let mut widgets: Vec<&perry_hir::ir::WidgetDecl> = Vec::new();
    for hir_module in ctx.native_modules.values() {
        for widget in &hir_module.widgets {
            widgets.push(widget);
        }
    }

    if widgets.is_empty() {
        return Err(anyhow!("No Widget() declarations found. Import {{ Widget }} from 'perry/widget' and call Widget({{...}})."));
    }

    match format {
        OutputFormat::Text => println!(
            "Generating watchOS WidgetKit extension ({} complication{})...",
            widgets.len(),
            if widgets.len() == 1 { "" } else { "s" }
        ),
        OutputFormat::Json => {}
    }

    let output_dir = if let Some(ref out) = args.output {
        out.clone()
    } else {
        let stem = args
            .input
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("widget");
        PathBuf::from(format!("{}_watchos_widget", stem))
    };

    fs::create_dir_all(&output_dir)?;

    let mut all_swift_files: Vec<(String, String)> = Vec::new();
    let mut bundle_info_plist: Option<String> = None;
    let mut uses_app_intents = false;

    for widget in &widgets {
        let bundle = perry_codegen_swiftui::compile_widget(widget, app_bundle_id)?;

        if !widget.config_params.is_empty() {
            uses_app_intents = true;
        }

        for (filename, source) in &bundle.swift_files {
            let swift_path = output_dir.join(filename);
            fs::write(&swift_path, source)?;
            all_swift_files.push((filename.clone(), source.clone()));
        }

        let plist_path = output_dir.join("Info.plist");
        fs::write(&plist_path, &bundle.info_plist)?;
        bundle_info_plist = Some(bundle.info_plist.clone());
    }

    let total_size: usize = all_swift_files.iter().map(|(_, s)| s.len()).sum();
    let is_simulator = args.target.as_deref() == Some("watchos-widget-simulator");
    let sdk = if is_simulator {
        "watchsimulator"
    } else {
        "watchos"
    };
    let target_triple = if is_simulator {
        "arm64-apple-watchos10.0-simulator"
    } else {
        "arm64_32-apple-watchos10.0"
    };
    let mut frameworks = vec!["WidgetKit", "SwiftUI"];
    if uses_app_intents {
        frameworks.push("AppIntents");
    }

    let mut built_binary: Option<PathBuf> = None;
    if args.skip_swift_build {
        match format {
            OutputFormat::Text => {
                println!("watchOS complication generated: {}/", output_dir.display());
                for (name, source) in &all_swift_files {
                    println!("  {} ({:.1} KB)", name, source.len() as f64 / 1024.0);
                }
                println!("  Info.plist");
                println!("Total: {:.1} KB SwiftUI source", total_size as f64 / 1024.0);
                println!();
                println!("To build the watchOS widget extension:");
                println!("  xcrun --sdk {} swiftc -target {} \\", sdk, target_triple);
                for (name, _) in &all_swift_files {
                    println!("    {}/{} \\", output_dir.display(), name);
                }
                let frameworks_str = frameworks
                    .iter()
                    .map(|f| format!("-framework {}", f))
                    .collect::<Vec<_>>()
                    .join(" ");
                println!("    {} \\", frameworks_str);
                println!("    -o {}/WidgetExtension", output_dir.display());
            }
            OutputFormat::Json => {
                println!("{{\"output\": \"{}\", \"widgets\": {}, \"size\": {}, \"target\": \"watchos-widget\", \"built\": false}}",
                    output_dir.display(), widgets.len(), total_size);
            }
        }
    } else {
        let info_plist =
            bundle_info_plist.ok_or_else(|| anyhow!("internal: no Info.plist generated"))?;
        let appex_path = build_widget_appex(
            &output_dir,
            &all_swift_files,
            &info_plist,
            sdk,
            target_triple,
            &frameworks,
            "WidgetExtension",
            format,
        )?;
        built_binary = Some(appex_path.clone());
        match format {
            OutputFormat::Text => {
                println!("watchOS complication built: {}", appex_path.display());
                for (name, source) in &all_swift_files {
                    println!("  {} ({:.1} KB)", name, source.len() as f64 / 1024.0);
                }
                println!("Total: {:.1} KB SwiftUI source", total_size as f64 / 1024.0);
            }
            OutputFormat::Json => {
                println!(
                    "{{\"output\": \"{}\", \"widgets\": {}, \"size\": {}, \"target\": \"watchos-widget\", \"built\": true, \"appex\": \"{}\"}}",
                    output_dir.display(),
                    widgets.len(),
                    total_size,
                    appex_path.display()
                );
            }
        }
    }

    let target_str = args
        .target
        .as_deref()
        .unwrap_or("watchos-widget")
        .to_string();
    Ok(CompileResult {
        output_path: built_binary.unwrap_or(output_dir),
        target: target_str,
        bundle_id: Some(app_bundle_id.to_string()),
        is_dylib: false,
        codegen_cache_stats: None,
    })
}

/// Find the PerryWatchApp.swift runtime file.
pub(super) fn find_watchos_swift_runtime() -> Option<PathBuf> {
    // 1. Check next to the perry binary
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let candidate = dir.join("swift").join("PerryWatchApp.swift");
            if candidate.exists() {
                return Some(candidate);
            }
            // Also check ../lib/perry/swift/
            if let Some(prefix) = dir.parent() {
                let candidate = prefix
                    .join("lib")
                    .join("perry")
                    .join("swift")
                    .join("PerryWatchApp.swift");
                if candidate.exists() {
                    return Some(candidate);
                }
            }
        }
    }

    // 2. Check in the source tree (development builds)
    let source_candidate = PathBuf::from("crates/perry-ui-watchos/swift/PerryWatchApp.swift");
    if source_candidate.exists() {
        return Some(source_candidate);
    }

    None
}

pub(super) fn find_visionos_swift_runtime() -> Option<PathBuf> {
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let candidate = dir.join("swift").join("PerryVisionApp.swift");
            if candidate.exists() {
                return Some(candidate);
            }
            if let Some(prefix) = dir.parent() {
                let candidate = prefix
                    .join("lib")
                    .join("perry")
                    .join("swift")
                    .join("PerryVisionApp.swift");
                if candidate.exists() {
                    return Some(candidate);
                }
            }
        }
    }

    let source_candidate = PathBuf::from("crates/perry-ui-visionos/swift/PerryVisionApp.swift");
    if source_candidate.exists() {
        return Some(source_candidate);
    }

    None
}

pub(super) fn apple_sdk_version(sdk: &str) -> Option<String> {
    let output = Command::new("xcrun")
        .args(["--sdk", sdk, "--show-sdk-version"])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let version = String::from_utf8(output.stdout).ok()?;
    let version = version.trim();
    if version.is_empty() {
        None
    } else {
        Some(version.to_string())
    }
}

/// Look up bundle_id from perry.toml for a specific section (e.g., "watchos", "ios", "app")
pub(super) fn lookup_bundle_id_from_toml(input: &std::path::Path, section: &str) -> Option<String> {
    let mut dir = input.canonicalize().ok()?;
    for _ in 0..5 {
        dir = dir.parent()?.to_path_buf();
        let toml_path = dir.join("perry.toml");
        if toml_path.exists() {
            let data = fs::read_to_string(&toml_path).ok()?;
            let doc: toml::Table = data.parse().ok()?;
            let bid = doc
                .get(section)
                .and_then(|s| s.get("bundle_id"))
                .or_else(|| doc.get("bundle_id"))
                .and_then(|v| v.as_str())
                .map(|s| s.to_string());
            if bid.is_some() {
                return bid;
            }
        }
    }
    None
}

/// Compile all `metal_sources` declared across `ctx.native_libraries` into a
/// single `<app_dir>/default.metallib`. Each `.metal` file is compiled to an
/// intermediate `.air` via `xcrun -sdk <sdk> metal -c`, then all `.air` files
/// are linked into `default.metallib` via `xcrun -sdk <sdk> metallib`. That's
/// the path SwiftUI's `ShaderLibrary.default` (and `MTLDevice.makeDefaultLibrary()`)
/// loads at runtime.
///
/// Deduplicates by canonical source path — shared manifests (e.g., the same
/// package.json seen by multiple imported modules) only compile each shader
/// once. No-op if no native lib declares `metal_sources`.
pub(super) fn compile_metallib_for_bundle(
    ctx: &CompilationContext,
    target: Option<&str>,
    app_dir: &Path,
    format: OutputFormat,
) -> Result<()> {
    let mut seen: std::collections::HashSet<PathBuf> = std::collections::HashSet::new();
    let mut sources: Vec<(PathBuf, String)> = Vec::new();
    for native_lib in &ctx.native_libraries {
        if let Some(ref tc) = native_lib.target_config {
            for src in &tc.metal_sources {
                let canonical = src.canonicalize().unwrap_or_else(|_| src.clone());
                if seen.insert(canonical) {
                    sources.push((src.clone(), native_lib.module.clone()));
                }
            }
        }
    }
    if sources.is_empty() {
        return Ok(());
    }

    let metal_sdk = match target {
        Some("watchos-simulator") => "watchsimulator",
        Some("watchos") => "watchos",
        Some("ios-simulator") => "iphonesimulator",
        Some("ios") => "iphoneos",
        Some("tvos-simulator") => "appletvsimulator",
        Some("tvos") => "appletvos",
        other => {
            return Err(anyhow!(
                "metal_sources is only supported on ios/tvos/watchos (got {:?})",
                other
            ))
        }
    };

    let air_dir = std::env::temp_dir().join(format!("perry_metal_{}", std::process::id()));
    std::fs::create_dir_all(&air_dir).ok();

    let mut air_files: Vec<PathBuf> = Vec::new();
    for (src, module) in &sources {
        if !src.exists() {
            return Err(anyhow!(
                "Metal source not found: {} (declared in {}'s nativeLibrary.metal_sources)",
                src.display(),
                module
            ));
        }
        let stem = src.file_stem().and_then(|s| s.to_str()).unwrap_or("shader");
        let air_out = air_dir.join(format!("{}.air", stem));
        let status = Command::new("xcrun")
            .args(["-sdk", metal_sdk, "metal", "-c"])
            .arg(src)
            .arg("-o")
            .arg(&air_out)
            .status()?;
        if !status.success() {
            return Err(anyhow!("Failed to compile Metal shader: {}", src.display()));
        }
        match format {
            OutputFormat::Text => println!("Compiled Metal shader: {}", src.display()),
            OutputFormat::Json => {}
        }
        air_files.push(air_out);
    }

    let metallib_out = app_dir.join("default.metallib");
    let mut link_cmd = Command::new("xcrun");
    link_cmd
        .args(["-sdk", metal_sdk, "metallib", "-o"])
        .arg(&metallib_out);
    for air in &air_files {
        link_cmd.arg(air);
    }
    let status = link_cmd.status()?;
    if !status.success() {
        return Err(anyhow!(
            "Failed to link Metal library into {}",
            metallib_out.display()
        ));
    }

    match format {
        OutputFormat::Text => println!("Wrote Metal library: {}", metallib_out.display()),
        OutputFormat::Json => {}
    }

    Ok(())
}

/// Compile for Android widget target: emit Kotlin/Glance source + JNI bridge
pub(super) fn compile_for_android_widget(
    ctx: &CompilationContext,
    args: &CompileArgs,
    format: OutputFormat,
) -> Result<CompileResult> {
    let mut widgets: Vec<&perry_hir::ir::WidgetDecl> = Vec::new();
    for hir_module in ctx.native_modules.values() {
        for widget in &hir_module.widgets {
            widgets.push(widget);
        }
    }

    if widgets.is_empty() {
        return Err(anyhow!("No Widget() declarations found. Import {{ Widget }} from 'perry/widget' and call Widget({{...}})."));
    }

    let app_package = args.app_bundle_id.as_deref().unwrap_or("com.perry.widget");

    match format {
        OutputFormat::Text => println!(
            "Generating Android Glance widget ({} widget{})...",
            widgets.len(),
            if widgets.len() == 1 { "" } else { "s" }
        ),
        OutputFormat::Json => {}
    }

    let output_dir = if let Some(ref out) = args.output {
        out.clone()
    } else {
        let stem = args
            .input
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("widget");
        PathBuf::from(format!("{}_android_widget", stem))
    };

    fs::create_dir_all(&output_dir)?;
    fs::create_dir_all(output_dir.join("xml"))?;

    let mut all_kotlin_files: Vec<(String, String)> = Vec::new();

    for widget in &widgets {
        let bundle = perry_codegen_glance::compile_widget_glance(widget, app_package)?;

        for (filename, source) in &bundle.kotlin_files {
            let kt_path = output_dir.join(filename);
            fs::write(&kt_path, source)?;
            all_kotlin_files.push((filename.clone(), source.clone()));
        }

        // Write widget_info XML
        let safe_name = widget
            .kind
            .rsplit('.')
            .next()
            .unwrap_or("widget")
            .to_lowercase();
        let xml_path = output_dir
            .join("xml")
            .join(format!("widget_info_{}.xml", safe_name));
        fs::write(&xml_path, &bundle.widget_info_xml)?;

        // Write manifest snippet
        let manifest_path = output_dir.join("AndroidManifest_snippet.xml");
        fs::write(&manifest_path, &bundle.manifest_snippet)?;
    }

    let total_size: usize = all_kotlin_files.iter().map(|(_, s)| s.len()).sum();

    match format {
        OutputFormat::Text => {
            println!("Android Glance widget generated: {}/", output_dir.display());
            for (name, source) in &all_kotlin_files {
                println!("  {} ({:.1} KB)", name, source.len() as f64 / 1024.0);
            }
            println!("  xml/widget_info_*.xml");
            println!("  AndroidManifest_snippet.xml");
            println!("Total: {:.1} KB Kotlin source", total_size as f64 / 1024.0);
            println!();
            println!("Add the generated files to your Android/Gradle project:");
            println!(
                "  1. Copy *.kt files to app/src/main/java/{}/",
                app_package.replace('.', "/")
            );
            println!("  2. Copy xml/ to app/src/main/res/xml/");
            println!("  3. Merge AndroidManifest_snippet.xml into your AndroidManifest.xml");
            println!("  4. Add Glance dependency: implementation \"androidx.glance:glance-appwidget:1.1.0\"");
        }
        OutputFormat::Json => {
            println!("{{\"output\": \"{}\", \"widgets\": {}, \"size\": {}, \"target\": \"android-widget\"}}",
                output_dir.display(), widgets.len(), total_size);
        }
    }

    Ok(CompileResult {
        output_path: output_dir,
        target: "android-widget".to_string(),
        bundle_id: Some(app_package.to_string()),
        is_dylib: false,
        codegen_cache_stats: None,
    })
}

/// Compile for Wear OS tile target: emit Kotlin Tiles source + JNI bridge
pub(super) fn compile_for_wearos_tile(
    ctx: &CompilationContext,
    args: &CompileArgs,
    format: OutputFormat,
) -> Result<CompileResult> {
    let mut widgets: Vec<&perry_hir::ir::WidgetDecl> = Vec::new();
    for hir_module in ctx.native_modules.values() {
        for widget in &hir_module.widgets {
            widgets.push(widget);
        }
    }

    if widgets.is_empty() {
        return Err(anyhow!("No Widget() declarations found. Import {{ Widget }} from 'perry/widget' and call Widget({{...}})."));
    }

    let app_package = args.app_bundle_id.as_deref().unwrap_or("com.perry.tile");

    match format {
        OutputFormat::Text => println!(
            "Generating Wear OS tile ({} tile{})...",
            widgets.len(),
            if widgets.len() == 1 { "" } else { "s" }
        ),
        OutputFormat::Json => {}
    }

    let output_dir = if let Some(ref out) = args.output {
        out.clone()
    } else {
        let stem = args
            .input
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("tile");
        PathBuf::from(format!("{}_wearos_tile", stem))
    };

    fs::create_dir_all(&output_dir)?;

    let mut all_kotlin_files: Vec<(String, String)> = Vec::new();

    for widget in &widgets {
        let bundle = perry_codegen_wear_tiles::compile_widget_wear_tile(widget, app_package)?;

        for (filename, source) in &bundle.kotlin_files {
            let kt_path = output_dir.join(filename);
            fs::write(&kt_path, source)?;
            all_kotlin_files.push((filename.clone(), source.clone()));
        }

        let manifest_path = output_dir.join("AndroidManifest_snippet.xml");
        fs::write(&manifest_path, &bundle.manifest_snippet)?;
    }

    let total_size: usize = all_kotlin_files.iter().map(|(_, s)| s.len()).sum();

    match format {
        OutputFormat::Text => {
            println!("Wear OS tile generated: {}/", output_dir.display());
            for (name, source) in &all_kotlin_files {
                println!("  {} ({:.1} KB)", name, source.len() as f64 / 1024.0);
            }
            println!("  AndroidManifest_snippet.xml");
            println!("Total: {:.1} KB Kotlin source", total_size as f64 / 1024.0);
            println!();
            println!("Add the generated files to your Wear OS/Gradle project:");
            println!(
                "  1. Copy *.kt files to app/src/main/java/{}/",
                app_package.replace('.', "/")
            );
            println!("  2. Merge AndroidManifest_snippet.xml into your AndroidManifest.xml");
            println!("  3. Add dependencies:");
            println!(
                "     implementation \"com.google.android.horologist:horologist-tiles:0.6.5\""
            );
            println!("     implementation \"androidx.wear.tiles:tiles-material:1.4.0\"");
        }
        OutputFormat::Json => {
            println!("{{\"output\": \"{}\", \"widgets\": {}, \"size\": {}, \"target\": \"wearos-tile\"}}",
                output_dir.display(), widgets.len(), total_size);
        }
    }

    Ok(CompileResult {
        output_path: output_dir,
        target: "wearos-tile".to_string(),
        bundle_id: Some(app_package.to_string()),
        is_dylib: false,
        codegen_cache_stats: None,
    })
}

/// Compile for web target: emit JavaScript + HTML instead of native code
pub(super) fn compile_for_web(
    ctx: &CompilationContext,
    args: &CompileArgs,
    format: OutputFormat,
) -> Result<CompileResult> {
    match format {
        OutputFormat::Text => println!("Generating JavaScript for web target..."),
        OutputFormat::Json => {}
    }

    let entry_path = args
        .input
        .canonicalize()
        .unwrap_or_else(|_| args.input.clone());

    // Build topologically sorted module list (dependencies before dependents)
    let mut sorted_paths: Vec<PathBuf> = Vec::new();
    {
        let mut path_to_deps: HashMap<PathBuf, Vec<PathBuf>> = HashMap::new();
        for (path, hir_module) in &ctx.native_modules {
            let mut deps = Vec::new();
            for import in &hir_module.imports {
                if let Some(ref resolved) = import.resolved_path {
                    let resolved_path = PathBuf::from(resolved);
                    if ctx.native_modules.contains_key(&resolved_path) {
                        deps.push(resolved_path);
                    }
                }
            }
            path_to_deps.insert(path.clone(), deps);
        }

        let mut visited_set: HashSet<PathBuf> = HashSet::new();
        let mut visiting_set: HashSet<PathBuf> = HashSet::new();

        fn topo_visit(
            path: &PathBuf,
            deps: &HashMap<PathBuf, Vec<PathBuf>>,
            visited: &mut HashSet<PathBuf>,
            visiting: &mut HashSet<PathBuf>,
            sorted: &mut Vec<PathBuf>,
        ) {
            if visited.contains(path) || visiting.contains(path) {
                return;
            }
            visiting.insert(path.clone());
            if let Some(module_deps) = deps.get(path) {
                for dep in module_deps {
                    topo_visit(dep, deps, visited, visiting, sorted);
                }
            }
            visiting.remove(path);
            visited.insert(path.clone());
            sorted.push(path.clone());
        }

        let mut all: Vec<PathBuf> = ctx.native_modules.keys().cloned().collect();
        all.sort();
        for path in &all {
            topo_visit(
                path,
                &path_to_deps,
                &mut visited_set,
                &mut visiting_set,
                &mut sorted_paths,
            );
        }
    }

    // Ensure entry module is last
    if let Some(pos) = sorted_paths.iter().position(|p| *p == entry_path) {
        sorted_paths.remove(pos);
    }
    sorted_paths.push(entry_path.clone());

    // Build module list for JS codegen
    let modules: Vec<(String, perry_hir::Module)> = sorted_paths
        .iter()
        .filter_map(|path| {
            ctx.native_modules
                .get(path)
                .map(|m| (m.name.clone(), m.clone()))
        })
        .collect();

    // Determine output title from entry filename
    let title = args
        .input
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("Perry App");

    // Minify by default for web target (--minify flag is auto-enabled)
    let minify = true;
    // Bake `perry/system` app-metadata getters into the emitted JS so web
    // builds resolve the same values as native — without this the JS emit
    // path falls through to a `console.warn` for the new APIs.
    let js_app_metadata = perry_codegen_js::AppMetadata {
        version: ctx.app_metadata.version.clone(),
        build_number: ctx.app_metadata.build_number,
        bundle_id: ctx.app_metadata.bundle_id.clone(),
    };
    let html = perry_codegen_js::compile_modules_to_html_with_metadata(
        &modules,
        title,
        minify,
        js_app_metadata,
    )?;

    // Determine output path
    let output_path = if let Some(ref out) = args.output {
        if out.extension().is_none() {
            out.with_extension("html")
        } else {
            out.clone()
        }
    } else {
        let stem = args
            .input
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("output");
        PathBuf::from(format!("{}.html", stem))
    };

    fs::write(&output_path, &html)?;

    let file_size = fs::metadata(&output_path).map(|m| m.len()).unwrap_or(0);
    match format {
        OutputFormat::Text => {
            println!(
                "Web output: {} ({:.1} KB)",
                output_path.display(),
                file_size as f64 / 1024.0
            );
        }
        OutputFormat::Json => {
            println!(
                "{{\"output\": \"{}\", \"size\": {}, \"target\": \"web\"}}",
                output_path.display(),
                file_size
            );
        }
    }

    Ok(CompileResult {
        output_path,
        target: "web".to_string(),
        bundle_id: None,
        is_dylib: false,
        codegen_cache_stats: None,
    })
}

/// Compile for WebAssembly target: emit WASM binary + JS runtime bridge
pub(super) fn compile_for_wasm(
    ctx: &CompilationContext,
    args: &CompileArgs,
    format: OutputFormat,
) -> Result<CompileResult> {
    match format {
        OutputFormat::Text => println!("Generating WebAssembly..."),
        OutputFormat::Json => {}
    }

    let entry_path = args
        .input
        .canonicalize()
        .unwrap_or_else(|_| args.input.clone());

    // Build topologically sorted module list (same as web target)
    let mut sorted_paths: Vec<PathBuf> = Vec::new();
    {
        let mut path_to_deps: HashMap<PathBuf, Vec<PathBuf>> = HashMap::new();
        for (path, hir_module) in &ctx.native_modules {
            let mut deps = Vec::new();
            for import in &hir_module.imports {
                if let Some(ref resolved) = import.resolved_path {
                    let resolved_path = PathBuf::from(resolved);
                    if ctx.native_modules.contains_key(&resolved_path) {
                        deps.push(resolved_path);
                    }
                }
            }
            path_to_deps.insert(path.clone(), deps);
        }

        let mut visited_set: HashSet<PathBuf> = HashSet::new();
        let mut visiting_set: HashSet<PathBuf> = HashSet::new();

        fn topo_visit_wasm(
            path: &PathBuf,
            deps: &HashMap<PathBuf, Vec<PathBuf>>,
            visited: &mut HashSet<PathBuf>,
            visiting: &mut HashSet<PathBuf>,
            sorted: &mut Vec<PathBuf>,
        ) {
            if visited.contains(path) || visiting.contains(path) {
                return;
            }
            visiting.insert(path.clone());
            if let Some(module_deps) = deps.get(path) {
                for dep in module_deps {
                    topo_visit_wasm(dep, deps, visited, visiting, sorted);
                }
            }
            visiting.remove(path);
            visited.insert(path.clone());
            sorted.push(path.clone());
        }

        let mut all: Vec<PathBuf> = ctx.native_modules.keys().cloned().collect();
        all.sort();
        for path in &all {
            topo_visit_wasm(
                path,
                &path_to_deps,
                &mut visited_set,
                &mut visiting_set,
                &mut sorted_paths,
            );
        }
    }

    // Ensure entry module is last
    if let Some(pos) = sorted_paths.iter().position(|p| *p == entry_path) {
        sorted_paths.remove(pos);
    }
    sorted_paths.push(entry_path.clone());

    let modules: Vec<(String, perry_hir::Module)> = sorted_paths
        .iter()
        .filter_map(|path| {
            ctx.native_modules
                .get(path)
                .map(|m| (m.name.clone(), m.clone()))
        })
        .collect();

    let title = args
        .input
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("Perry App");

    let minify = args.minify;

    // Determine output format: .html (default) or .wasm (raw binary)
    let output_path = if let Some(ref out) = args.output {
        if out.extension().is_some_and(|e| e == "wasm") {
            out.clone()
        } else if out.extension().is_none() {
            out.with_extension("html")
        } else {
            out.clone()
        }
    } else {
        let stem = args
            .input
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("output");
        PathBuf::from(format!("{}.html", stem))
    };

    if output_path.extension().is_some_and(|e| e == "wasm") {
        // Raw WASM binary output
        let wasm = perry_codegen_wasm::compile_modules_to_wasm(&modules)?;
        fs::write(&output_path, &wasm)?;
    } else {
        // HTML with embedded WASM
        let html = perry_codegen_wasm::compile_modules_to_wasm_html(&modules, title, minify)?;
        fs::write(&output_path, &html)?;
    }

    let file_size = fs::metadata(&output_path).map(|m| m.len()).unwrap_or(0);
    match format {
        OutputFormat::Text => {
            println!(
                "WASM output: {} ({:.1} KB)",
                output_path.display(),
                file_size as f64 / 1024.0
            );
        }
        OutputFormat::Json => {
            println!(
                "{{\"output\": \"{}\", \"size\": {}, \"target\": \"wasm\"}}",
                output_path.display(),
                file_size
            );
        }
    }

    Ok(CompileResult {
        output_path,
        target: "wasm".to_string(),
        bundle_id: None,
        is_dylib: false,
        codegen_cache_stats: None,
    })
}
