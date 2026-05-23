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

    let origin = match output_path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .as_deref()
    {
        Some("bin") => 0x1000,
        _ => 0x0100,
    };
    let mut backend = X86Raw16Backend::new();
    for func in &module.functions {
        backend.register_function(func);
    }
    backend.emit_init(&module.init)?;
    backend.emit_init_terminator();
    for func in &module.functions {
        backend.emit_function(func)?;
    }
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
        .args([
            "-m",
            "elf_i386",
            "-Ttext",
            &format!("0x{origin:x}"),
            "--oformat",
            "binary",
        ])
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
    trampolines: Vec<String>,
    locals: HashMap<perry_types::LocalId, String>,
    func_id_to_name: HashMap<perry_types::FuncId, String>,
    current_function: Option<String>,
    next_label: usize,
    next_string: usize,
    break_labels: Vec<String>,
    continue_labels: Vec<String>,
    /// Lazily-allocated 43-byte Disk Transfer Area used by ts-os.findFirst /
    /// findNext. Allocated on first use so programs that never search the
    /// directory don't pay the bytes. The layout follows real MS-DOS:
    ///   0x00-0x14: kernel-private search state (unused — kernel keeps the
    ///              cursor in its own scratch).
    ///   0x15:     file attribute byte.
    ///   0x16-0x17:file time.
    ///   0x18-0x19:file date.
    ///   0x1A-0x1D:32-bit file size.
    ///   0x1E-0x2A:ASCIIZ filename in 8.3 form (trailing NUL).
    dta_label: Option<String>,
    /// Lazily-allocated 65-byte buffer for ts-os.cwd (AH=47h writes up
    /// to 64 chars plus the NUL terminator).
    cwd_buf_label: Option<String>,
    /// Lazily-allocated 512-byte buffer shared by ts-os.readToBuf /
    /// writeFromBuf. Both methods point INT 21h AH=3Fh/40h at this
    /// address, so the caller never has to allocate buffer space in
    /// user TypeScript.
    io_buf_label: Option<String>,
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
            trampolines: Vec::new(),
            locals: HashMap::new(),
            func_id_to_name: HashMap::new(),
            current_function: None,
            next_label: 0,
            next_string: 0,
            break_labels: Vec::new(),
            continue_labels: Vec::new(),
            dta_label: None,
            cwd_buf_label: None,
            io_buf_label: None,
        }
    }

    fn get_or_allocate_dta(&mut self) -> String {
        if let Some(label) = &self.dta_label {
            return label.clone();
        }
        let bytes: Vec<u8> = vec![0; 43];
        let label = self.add_raw_bytes(&bytes);
        self.dta_label = Some(label.clone());
        label
    }

    fn get_or_allocate_cwd_buf(&mut self) -> String {
        if let Some(label) = &self.cwd_buf_label {
            return label.clone();
        }
        let bytes: Vec<u8> = vec![0; 65];
        let label = self.add_raw_bytes(&bytes);
        self.cwd_buf_label = Some(label.clone());
        label
    }

    fn get_or_allocate_io_buf(&mut self) -> String {
        if let Some(label) = &self.io_buf_label {
            return label.clone();
        }
        let bytes: Vec<u8> = vec![0; 512];
        let label = self.add_raw_bytes(&bytes);
        self.io_buf_label = Some(label.clone());
        label
    }

    fn finish(mut self) -> String {
        for tramp in self.trampolines {
            self.asm.push_str(&tramp);
        }
        if !self.data.is_empty() {
            self.asm.push_str(".align 2\n");
            for line in self.data {
                self.asm.push_str(&line);
            }
        }
        self.asm
    }

    fn emit_init_terminator(&mut self) {
        self.asm.push_str("__perry_init_end:\n");
        self.asm.push_str("  cli\n");
        self.asm.push_str("  hlt\n");
        self.asm.push_str("  jmp __perry_init_end\n");
    }

    fn register_function(&mut self, func: &perry_hir::Function) {
        self.func_id_to_name.insert(func.id, func.name.clone());
    }

    fn emit_init(&mut self, stmts: &[perry_hir::Stmt]) -> Result<()> {
        self.current_function = None;
        self.emit_stmts(stmts)
    }

    fn emit_function(&mut self, func: &perry_hir::Function) -> Result<()> {
        if func.is_async || func.is_generator {
            return Err(anyhow!(
                "x86 raw 16-bit backend does not support async or generator functions: {}",
                func.name
            ));
        }
        self.current_function = Some(func.name.clone());
        let label = format!("__perry_fn_{}", func.name);
        let exit_label = format!("__perry_fn_{}_exit", func.name);
        self.asm.push_str(&format!("{label}:\n"));
        self.asm.push_str("  push bp\n");
        self.asm.push_str("  mov bp, sp\n");
        for (i, param) in func.params.iter().enumerate() {
            let slot = self.local_label(param.id);
            let off = 4 + (i as i32) * 2;
            self.asm.push_str(&format!("  mov ax, WORD PTR [bp+{off}]\n"));
            self.asm
                .push_str(&format!("  mov WORD PTR [{slot}], ax\n"));
        }
        self.emit_stmts(&func.body)?;
        self.asm.push_str(&format!("{exit_label}:\n"));
        self.asm.push_str("  mov sp, bp\n");
        self.asm.push_str("  pop bp\n");
        self.asm.push_str("  ret\n");
        self.current_function = None;
        Ok(())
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
        let scope = self
            .current_function
            .as_deref()
            .map(|n| format!("fn_{n}"))
            .unwrap_or_else(|| "init".to_string());
        let label = format!("__perry_{scope}_local_{id}");
        self.locals.insert(id, label.clone());
        self.data.push(format!("{label}: .word 0\n"));
        label
    }

    fn add_string_data(&mut self, bytes: &[u8]) -> String {
        let label = format!("__perry_str_{}", self.next_string);
        self.next_string += 1;
        let mut line = format!("{label}:");
        for b in bytes {
            line.push_str(&format!(" .byte 0x{:02x},", b));
        }
        line.push_str(" 0x00\n");
        self.data.push(line);
        label
    }

    fn add_raw_bytes(&mut self, bytes: &[u8]) -> String {
        let label = format!("__perry_bytes_{}", self.next_string);
        self.next_string += 1;
        let mut line = format!("{label}:");
        if bytes.is_empty() {
            line.push_str(" .byte 0\n");
        } else {
            let pairs: Vec<String> =
                bytes.iter().map(|b| format!("0x{:02x}", b)).collect();
            line.push_str(" .byte ");
            line.push_str(&pairs.join(", "));
            line.push('\n');
        }
        self.data.push(line);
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
            perry_hir::Stmt::Return(value) => {
                if let Some(expr) = value {
                    if !matches!(expr, perry_hir::Expr::Undefined) {
                        self.emit_expr_to_reg(expr, "ax")?;
                    }
                }
                if let Some(fn_name) = self.current_function.clone() {
                    self.asm
                        .push_str(&format!("  jmp __perry_fn_{fn_name}_exit\n"));
                } else {
                    self.asm.push_str("  ret\n");
                }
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
                let cont = self.label("for_cont");
                let done = self.label("for_done");
                self.asm.push_str(&format!("{head}:\n"));
                if let Some(condition) = condition {
                    self.emit_condition_jump_false(condition, &done)?;
                }
                self.break_labels.push(done.clone());
                self.continue_labels.push(cont.clone());
                self.emit_stmts(body)?;
                self.continue_labels.pop();
                self.break_labels.pop();
                self.asm.push_str(&format!("{cont}:\n"));
                if let Some(update) = update {
                    self.emit_expr(update)?;
                }
                self.asm.push_str(&format!("  jmp {head}\n"));
                self.asm.push_str(&format!("{done}:\n"));
                Ok(())
            }
            perry_hir::Stmt::While { condition, body } => {
                let head = self.label("while_head");
                let done = self.label("while_done");
                self.asm.push_str(&format!("{head}:\n"));
                self.emit_condition_jump_false(condition, &done)?;
                self.break_labels.push(done.clone());
                self.continue_labels.push(head.clone());
                self.emit_stmts(body)?;
                self.continue_labels.pop();
                self.break_labels.pop();
                self.asm.push_str(&format!("  jmp {head}\n"));
                self.asm.push_str(&format!("{done}:\n"));
                Ok(())
            }
            perry_hir::Stmt::DoWhile { body, condition } => {
                let head = self.label("do_head");
                let cont = self.label("do_cont");
                let done = self.label("do_done");
                self.asm.push_str(&format!("{head}:\n"));
                self.break_labels.push(done.clone());
                self.continue_labels.push(cont.clone());
                self.emit_stmts(body)?;
                self.continue_labels.pop();
                self.break_labels.pop();
                self.asm.push_str(&format!("{cont}:\n"));
                self.emit_condition_jump_false(condition, &done)?;
                self.asm.push_str(&format!("  jmp {head}\n"));
                self.asm.push_str(&format!("{done}:\n"));
                Ok(())
            }
            perry_hir::Stmt::If {
                condition,
                then_branch,
                else_branch,
            } => {
                let else_label = self.label("if_else");
                let done = self.label("if_done");
                self.emit_condition_jump_false(condition, &else_label)?;
                self.emit_stmts(then_branch)?;
                self.asm.push_str(&format!("  jmp {done}\n"));
                self.asm.push_str(&format!("{else_label}:\n"));
                if let Some(else_branch) = else_branch {
                    self.emit_stmts(else_branch)?;
                }
                self.asm.push_str(&format!("{done}:\n"));
                Ok(())
            }
            perry_hir::Stmt::Break => {
                let target = self
                    .break_labels
                    .last()
                    .ok_or_else(|| anyhow!("x86 raw 16-bit backend saw break outside a loop"))?;
                self.asm.push_str(&format!("  jmp {target}\n"));
                Ok(())
            }
            perry_hir::Stmt::Continue => {
                let target = self
                    .continue_labels
                    .last()
                    .ok_or_else(|| anyhow!("x86 raw 16-bit backend saw continue outside a loop"))?;
                self.asm.push_str(&format!("  jmp {target}\n"));
                Ok(())
            }
            perry_hir::Stmt::PreallocateBoxes(_) => Ok(()),
            other => Err(anyhow!(
                "x86 raw 16-bit backend does not support statement yet: {:?}",
                other
            )),
        }
    }

    fn emit_expr(&mut self, expr: &perry_hir::Expr) -> Result<()> {
        match expr {
            perry_hir::Expr::Void(inner) => self.emit_expr(inner),
            perry_hir::Expr::X86Interrupt { .. } => self.emit_x86_interrupt(expr),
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
            perry_hir::Expr::NativeMethodCall {
                module,
                method,
                args,
                ..
            } if module == "x86bin" => self.emit_x86bin_call(method, args),
            perry_hir::Expr::NativeMethodCall {
                module,
                method,
                args,
                ..
            } if module == "ts-os" => self.emit_ts_os_call(method, args),
            perry_hir::Expr::Call { callee, args, .. } => {
                self.emit_call(callee, args)?;
                Ok(())
            }
            other => Err(anyhow!(
                "x86 raw 16-bit backend does not support expression yet: {:?}",
                other
            )),
        }
    }

    /// Save the listed scratch registers (excluding `dest`, which the caller
    /// has already accepted as overwritten) onto the stack, returning the
    /// list actually pushed in push-order. The companion `restore_scratch`
    /// pops them in reverse.
    ///
    /// This is the foundation of the side-effect-free contract of
    /// `emit_expr_to_reg`: every branch that uses scratch registers wraps
    /// its body in `save_scratch` / `restore_scratch` so that, on return,
    /// no general-purpose register other than `reg` has been modified.
    fn save_scratch(&mut self, regs: &[&'static str], dest: &str) -> Vec<&'static str> {
        let saved: Vec<&'static str> =
            regs.iter().filter(|r| **r != dest).copied().collect();
        for r in &saved {
            self.asm.push_str(&format!("  push {r}\n"));
        }
        saved
    }

    fn restore_scratch(&mut self, saved: &[&'static str]) {
        for r in saved.iter().rev() {
            self.asm.push_str(&format!("  pop {r}\n"));
        }
    }

    /// Evaluate `expr` and leave the result in `reg`. Guarantees that **no
    /// other general-purpose register** is modified: every non-leaf branch
    /// wraps its body in `save_scratch` / `restore_scratch` for the
    /// registers it actually uses as scratch. Callers can therefore freely
    /// chain `emit_expr_to_reg(a, "bx"); emit_expr_to_reg(b, "ax")` without
    /// worrying that the second call's scratch usage will clobber the
    /// first call's result.
    ///
    /// (Leaf branches — `Integer`, `Number`, `Bool`, `LocalGet` — emit a
    /// single `mov` and need no save/restore.)
    fn emit_expr_to_reg(&mut self, expr: &perry_hir::Expr, reg: &str) -> Result<()> {
        match expr {
            perry_hir::Expr::Undefined => {
                self.asm.push_str(&format!("  xor {reg}, {reg}\n"));
                Ok(())
            }
            perry_hir::Expr::String(s) => {
                let mut bytes = s.as_bytes().to_vec();
                bytes.push(0);
                let label = self.add_raw_bytes(&bytes);
                self.asm.push_str(&format!("  mov {reg}, offset {label}\n"));
                Ok(())
            }
            perry_hir::Expr::Integer(n) if (0..=u16::MAX as i64).contains(n) => {
                self.asm
                    .push_str(&format!("  mov {reg}, 0x{:04x}\n", *n as u16));
                Ok(())
            }
            perry_hir::Expr::Integer(n) if (i16::MIN as i64..0).contains(n) => {
                self.asm
                    .push_str(&format!("  mov {reg}, 0x{:04x}\n", *n as i16 as u16));
                Ok(())
            }
            perry_hir::Expr::Number(n)
                if n.fract() == 0.0 && (0.0..=u16::MAX as f64).contains(n) =>
            {
                self.asm
                    .push_str(&format!("  mov {reg}, 0x{:04x}\n", *n as u16));
                Ok(())
            }
            perry_hir::Expr::Bool(b) => {
                self.asm
                    .push_str(&format!("  mov {reg}, {}\n", if *b { 1 } else { 0 }));
                Ok(())
            }
            perry_hir::Expr::LocalGet(id) => {
                let label = self.local_label(*id);
                self.asm
                    .push_str(&format!("  mov {reg}, WORD PTR [{label}]\n"));
                Ok(())
            }
            perry_hir::Expr::Binary { op, left, right } => {
                let mut clobbers: Vec<&'static str> = vec!["ax", "bx"];
                match op {
                    perry_hir::BinaryOp::Shl
                    | perry_hir::BinaryOp::Shr
                    | perry_hir::BinaryOp::UShr => clobbers.push("cx"),
                    perry_hir::BinaryOp::Mul
                    | perry_hir::BinaryOp::Div
                    | perry_hir::BinaryOp::Mod => clobbers.push("dx"),
                    _ => {}
                }
                let saved = self.save_scratch(&clobbers, reg);
                self.emit_expr_to_reg(left, "ax")?;
                self.emit_expr_to_reg(right, "bx")?;
                let instr = match op {
                    perry_hir::BinaryOp::Add => "add",
                    perry_hir::BinaryOp::Sub => "sub",
                    perry_hir::BinaryOp::BitAnd => "and",
                    perry_hir::BinaryOp::BitOr => "or",
                    perry_hir::BinaryOp::BitXor => "xor",
                    perry_hir::BinaryOp::Shl => {
                        self.asm.push_str("  mov cx, bx\n");
                        self.asm.push_str("  shl ax, cl\n");
                        if reg != "ax" {
                            self.asm.push_str(&format!("  mov {reg}, ax\n"));
                        }
                        self.restore_scratch(&saved);
                        return Ok(());
                    }
                    perry_hir::BinaryOp::Shr => {
                        self.asm.push_str("  mov cx, bx\n");
                        self.asm.push_str("  sar ax, cl\n");
                        if reg != "ax" {
                            self.asm.push_str(&format!("  mov {reg}, ax\n"));
                        }
                        self.restore_scratch(&saved);
                        return Ok(());
                    }
                    perry_hir::BinaryOp::UShr => {
                        self.asm.push_str("  mov cx, bx\n");
                        self.asm.push_str("  shr ax, cl\n");
                        if reg != "ax" {
                            self.asm.push_str(&format!("  mov {reg}, ax\n"));
                        }
                        self.restore_scratch(&saved);
                        return Ok(());
                    }
                    perry_hir::BinaryOp::Mul => {
                        self.asm.push_str("  imul bx\n");
                        if reg != "ax" {
                            self.asm.push_str(&format!("  mov {reg}, ax\n"));
                        }
                        self.restore_scratch(&saved);
                        return Ok(());
                    }
                    perry_hir::BinaryOp::Div => {
                        self.asm.push_str("  cwd\n");
                        self.asm.push_str("  idiv bx\n");
                        if reg != "ax" {
                            self.asm.push_str(&format!("  mov {reg}, ax\n"));
                        }
                        self.restore_scratch(&saved);
                        return Ok(());
                    }
                    perry_hir::BinaryOp::Mod => {
                        self.asm.push_str("  cwd\n");
                        self.asm.push_str("  idiv bx\n");
                        self.asm.push_str("  mov ax, dx\n");
                        if reg != "ax" {
                            self.asm.push_str(&format!("  mov {reg}, ax\n"));
                        }
                        self.restore_scratch(&saved);
                        return Ok(());
                    }
                    other => {
                        return Err(anyhow!(
                            "x86 raw 16-bit backend does not support binary op yet: {:?}",
                            other
                        ))
                    }
                };
                self.asm.push_str(&format!("  {instr} ax, bx\n"));
                if reg != "ax" {
                    self.asm.push_str(&format!("  mov {reg}, ax\n"));
                }
                self.restore_scratch(&saved);
                Ok(())
            }
            perry_hir::Expr::Unary { op, operand } => {
                let saved = self.save_scratch(&["ax"], reg);
                self.emit_expr_to_reg(operand, "ax")?;
                match op {
                    perry_hir::UnaryOp::Neg => self.asm.push_str("  neg ax\n"),
                    perry_hir::UnaryOp::BitNot => self.asm.push_str("  not ax\n"),
                    perry_hir::UnaryOp::Not => {
                        self.asm.push_str("  cmp ax, 0\n");
                        self.asm.push_str("  mov ax, 0\n");
                        self.asm.push_str("  sete al\n");
                    }
                    perry_hir::UnaryOp::Pos => {}
                }
                if reg != "ax" {
                    self.asm.push_str(&format!("  mov {reg}, ax\n"));
                }
                self.restore_scratch(&saved);
                Ok(())
            }
            perry_hir::Expr::X86Interrupt { .. } => {
                let saved =
                    self.save_scratch(&["ax", "bx", "cx", "dx", "si", "di"], reg);
                self.emit_x86_interrupt(expr)?;
                if reg != "ax" {
                    self.asm.push_str(&format!("  mov {reg}, ax\n"));
                }
                self.restore_scratch(&saved);
                Ok(())
            }
            perry_hir::Expr::NativeMethodCall {
                module,
                method,
                args,
                ..
            } if module == "x86bin" => {
                let saved =
                    self.save_scratch(&["ax", "bx", "cx", "dx", "si", "di"], reg);
                self.emit_x86bin_call(method, args)?;
                if reg != "ax" {
                    self.asm.push_str(&format!("  mov {reg}, ax\n"));
                }
                self.restore_scratch(&saved);
                Ok(())
            }
            perry_hir::Expr::NativeMethodCall {
                module,
                method,
                args,
                ..
            } if module == "ts-os" => {
                let saved =
                    self.save_scratch(&["ax", "bx", "cx", "dx", "si", "di"], reg);
                self.emit_ts_os_call(method, args)?;
                if reg != "ax" {
                    self.asm.push_str(&format!("  mov {reg}, ax\n"));
                }
                self.restore_scratch(&saved);
                Ok(())
            }
            perry_hir::Expr::Call { callee, args, .. } => {
                let saved =
                    self.save_scratch(&["ax", "bx", "cx", "dx", "si", "di"], reg);
                self.emit_call(callee, args)?;
                if reg != "ax" {
                    self.asm.push_str(&format!("  mov {reg}, ax\n"));
                }
                self.restore_scratch(&saved);
                Ok(())
            }
            other => Err(anyhow!(
                "x86 raw 16-bit backend requires a 16-bit value expression in {:?}, got: {:?}",
                self.current_function,
                other
            )),
        }
    }

    fn emit_condition_jump_false(&mut self, expr: &perry_hir::Expr, target: &str) -> Result<()> {
        match expr {
            perry_hir::Expr::Compare { op, left, right } => {
                if matches!(left.as_ref(), perry_hir::Expr::String(_))
                    || matches!(right.as_ref(), perry_hir::Expr::String(_))
                {
                    return self.emit_string_compare_jump_false(op, left, right, target);
                }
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
            other => {
                self.emit_expr_to_reg(other, "ax")?;
                self.asm.push_str("  cmp ax, 0\n");
                self.asm.push_str(&format!("  je {target}\n"));
                Ok(())
            }
        }
    }

    fn emit_string_compare_jump_false(
        &mut self,
        op: &perry_hir::CompareOp,
        left: &perry_hir::Expr,
        right: &perry_hir::Expr,
        target: &str,
    ) -> Result<()> {
        match op {
            perry_hir::CompareOp::Eq
            | perry_hir::CompareOp::LooseEq
            | perry_hir::CompareOp::Ne
            | perry_hir::CompareOp::LooseNe => {}
            other => {
                return Err(anyhow!(
                    "x86 raw 16-bit backend only supports ==/!= string comparisons, got {:?}",
                    other
                ))
            }
        }

        let not_equal = self.label("strcmp_ne");
        let equal = self.label("strcmp_eq");
        let after = self.label("strcmp_after");
        let loop_label = self.label("strcmp_loop");
        self.emit_expr_to_reg(left, "si")?;
        self.emit_expr_to_reg(right, "di")?;
        self.asm.push_str(&format!("{loop_label}:\n"));
        self.asm.push_str("  mov al, BYTE PTR [si]\n");
        self.asm.push_str("  mov ah, BYTE PTR [di]\n");
        self.asm.push_str("  cmp al, ah\n");
        self.asm.push_str(&format!("  jne {not_equal}\n"));
        self.asm.push_str("  cmp al, 0\n");
        self.asm.push_str(&format!("  je {equal}\n"));
        self.asm.push_str("  inc si\n");
        self.asm.push_str("  inc di\n");
        self.asm.push_str(&format!("  jmp {loop_label}\n"));
        self.asm.push_str(&format!("{not_equal}:\n"));
        match op {
            perry_hir::CompareOp::Eq | perry_hir::CompareOp::LooseEq => {
                self.asm.push_str(&format!("  jmp {target}\n"));
                self.asm.push_str(&format!("{equal}:\n"));
            }
            perry_hir::CompareOp::Ne | perry_hir::CompareOp::LooseNe => {
                self.asm.push_str(&format!("  jmp {after}\n"));
                self.asm.push_str(&format!("{equal}:\n"));
                self.asm.push_str(&format!("  jmp {target}\n"));
                self.asm.push_str(&format!("{after}:\n"));
            }
            _ => unreachable!(),
        }
        Ok(())
    }

    fn emit_call(&mut self, callee: &perry_hir::Expr, args: &[perry_hir::Expr]) -> Result<()> {
        for arg in args.iter().rev() {
            self.emit_expr_to_reg(arg, "ax")?;
            self.asm.push_str("  push ax\n");
        }
        let fn_label = match callee {
            perry_hir::Expr::FuncRef(id) => {
                let name = self
                    .func_id_to_name
                    .get(id)
                    .cloned()
                    .ok_or_else(|| anyhow!("call to unknown function id {id}"))?;
                format!("__perry_fn_{name}")
            }
            other => {
                return Err(anyhow!(
                    "x86 raw 16-bit backend only supports direct function calls, got: {:?}",
                    other
                ))
            }
        };
        self.asm.push_str(&format!("  call {fn_label}\n"));
        if !args.is_empty() {
            self.asm
                .push_str(&format!("  add sp, {}\n", args.len() * 2));
        }
        Ok(())
    }

    fn emit_x86_interrupt(&mut self, expr: &perry_hir::Expr) -> Result<()> {
        let perry_hir::Expr::X86Interrupt {
            int_no,
            ax,
            bx,
            cx,
            dx,
            si,
            di,
            es,
        } = expr
        else {
            return Err(anyhow!("emit_x86_interrupt called on non-interrupt expr"));
        };
        // `emit_expr_to_reg` is contractually side-effect-free on every
        // register other than its destination, so we can evaluate each arg
        // straight into its final register without the AX-and-push juggling
        // the old implementation used. AX comes last because we have no
        // separate scratch for the optional ES segment value and want to
        // avoid carrying the ES temporary across the AX evaluation.
        if let Some(es_expr) = es {
            self.emit_expr_to_reg(es_expr, "ax")?;
            self.asm.push_str("  push es\n");
            self.asm.push_str("  mov es, ax\n");
        }
        self.emit_expr_to_reg(di, "di")?;
        self.emit_expr_to_reg(si, "si")?;
        self.emit_expr_to_reg(dx, "dx")?;
        self.emit_expr_to_reg(cx, "cx")?;
        self.emit_expr_to_reg(bx, "bx")?;
        self.emit_expr_to_reg(ax, "ax")?;
        self.asm.push_str(&format!("  int 0x{int_no:02x}\n"));
        if es.is_some() {
            self.asm.push_str("  pop es\n");
        }
        Ok(())
    }

    fn emit_x86bin_call(&mut self, method: &str, args: &[perry_hir::Expr]) -> Result<()> {
        match method {
            "interrupt" => {
                // Synthesize an Expr::X86Interrupt and reuse the existing
                // emitter. The HIR lowering already validated arg count
                // and turned the int_no literal into a u8, so reaching
                // this case via x86bin.<other>() would be a backend bug.
                if args.len() != 7 && args.len() != 8 {
                    return Err(anyhow!(
                        "x86bin.interrupt expects 7 arguments (intNo, ax, bx, cx, dx, si, di) or 8 (… plus es)"
                    ));
                }
                let int_no = match &args[0] {
                    perry_hir::Expr::Integer(n) if (0..=255).contains(n) => *n as u8,
                    perry_hir::Expr::Number(n)
                        if n.fract() == 0.0 && (0.0..=255.0).contains(n) =>
                    {
                        *n as u8
                    }
                    _ => {
                        return Err(anyhow!(
                            "x86bin.interrupt's interrupt number must be a 0..255 integer literal"
                        ))
                    }
                };
                let es = if args.len() == 8 {
                    Some(Box::new(args[7].clone()))
                } else {
                    None
                };
                let synth = perry_hir::Expr::X86Interrupt {
                    int_no,
                    ax: Box::new(args[1].clone()),
                    bx: Box::new(args[2].clone()),
                    cx: Box::new(args[3].clone()),
                    dx: Box::new(args[4].clone()),
                    si: Box::new(args[5].clone()),
                    di: Box::new(args[6].clone()),
                    es,
                };
                self.emit_x86_interrupt(&synth)
            }
            "asm" => {
                let Some(perry_hir::Expr::String(asm)) = args.first() else {
                    return Err(anyhow!("x86bin.asm expects one string literal argument"));
                };
                for line in asm.lines() {
                    self.asm.push_str("  ");
                    self.asm.push_str(line);
                    self.asm.push('\n');
                }
                Ok(())
            }
            "label" => {
                let Some(perry_hir::Expr::String(label)) = args.first() else {
                    return Err(anyhow!("x86bin.label expects one string literal argument"));
                };
                validate_x86_label(label)?;
                self.asm.push_str(label);
                self.asm.push_str(":\n");
                Ok(())
            }
            "jump" => {
                let Some(perry_hir::Expr::String(label)) = args.first() else {
                    return Err(anyhow!("x86bin.jump expects one string literal argument"));
                };
                validate_x86_label(label)?;
                self.asm.push_str(&format!("  jmp {label}\n"));
                Ok(())
            }
            "peekByte" => {
                if args.len() != 1 {
                    return Err(anyhow!("x86bin.peekByte expects 1 argument"));
                }
                self.emit_expr_to_reg(&args[0], "bx")?;
                self.asm.push_str("  mov al, [bx]\n");
                self.asm.push_str("  xor ah, ah\n");
                Ok(())
            }
            "pokeByte" => {
                if args.len() != 2 {
                    return Err(anyhow!("x86bin.pokeByte expects 2 arguments"));
                }
                self.emit_expr_to_reg(&args[0], "bx")?;
                self.emit_expr_to_reg(&args[1], "ax")?;
                self.asm.push_str("  mov BYTE PTR [bx], al\n");
                Ok(())
            }
            "peekWord" => {
                if args.len() != 1 {
                    return Err(anyhow!("x86bin.peekWord expects 1 argument"));
                }
                self.emit_expr_to_reg(&args[0], "bx")?;
                self.asm.push_str("  mov ax, WORD PTR [bx]\n");
                Ok(())
            }
            "pokeWord" => {
                if args.len() != 2 {
                    return Err(anyhow!("x86bin.pokeWord expects 2 arguments"));
                }
                self.emit_expr_to_reg(&args[0], "bx")?;
                self.emit_expr_to_reg(&args[1], "ax")?;
                self.asm.push_str("  mov WORD PTR [bx], ax\n");
                Ok(())
            }
            "peekFar" => {
                if args.len() != 2 {
                    return Err(anyhow!("x86bin.peekFar expects 2 arguments"));
                }
                self.emit_expr_to_reg(&args[0], "ax")?;
                self.emit_expr_to_reg(&args[1], "bx")?;
                self.asm.push_str("  push es\n");
                self.asm.push_str("  mov es, ax\n");
                self.asm.push_str("  mov al, BYTE PTR es:[bx]\n");
                self.asm.push_str("  pop es\n");
                self.asm.push_str("  xor ah, ah\n");
                Ok(())
            }
            "pokeFar" => {
                if args.len() != 3 {
                    return Err(anyhow!("x86bin.pokeFar expects 3 arguments"));
                }
                self.emit_expr_to_reg(&args[0], "cx")?;
                self.emit_expr_to_reg(&args[1], "bx")?;
                self.emit_expr_to_reg(&args[2], "ax")?;
                self.asm.push_str("  push es\n");
                self.asm.push_str("  mov es, cx\n");
                self.asm.push_str("  mov BYTE PTR es:[bx], al\n");
                self.asm.push_str("  pop es\n");
                Ok(())
            }
            "farJump" => {
                if args.len() != 2 {
                    return Err(anyhow!("x86bin.farJump expects (seg, off)"));
                }
                let seg = literal_u16(&args[0]);
                let off = literal_u16(&args[1]);
                if let (Some(seg), Some(off)) = (seg, off) {
                    self.asm
                        .push_str(&format!("  ljmp 0x{seg:x}, 0x{off:x}\n"));
                } else {
                    // Push seg then off (so retf pops IP=off, CS=seg).
                    self.emit_expr_to_reg(&args[0], "bx")?;
                    self.emit_expr_to_reg(&args[1], "ax")?;
                    self.asm.push_str("  push bx\n");
                    self.asm.push_str("  push ax\n");
                    self.asm.push_str("  retf\n");
                }
                Ok(())
            }
            "setSegments" => {
                // Single-instruction pair that loads DS and ES from one value.
                // Note: changing DS invalidates subsequent access to TS local
                // variables (which are DS-relative). Only safe at boundaries
                // where the caller is done with kernel data (e.g. as part of a
                // context switch, or right after entering from boot when DS may
                // be undefined and you want to reset it to the kernel segment).
                if args.len() != 1 {
                    return Err(anyhow!("x86bin.setSegments expects (seg)"));
                }
                self.emit_expr_to_reg(&args[0], "ax")?;
                self.asm.push_str("  mov ds, ax\n");
                self.asm.push_str("  mov es, ax\n");
                Ok(())
            }
            "hlt" => {
                if !args.is_empty() {
                    return Err(anyhow!("x86bin.hlt expects no arguments"));
                }
                self.asm.push_str("  hlt\n");
                Ok(())
            }
            "labelOffset" => {
                let Some(perry_hir::Expr::String(label)) = args.first() else {
                    return Err(anyhow!(
                        "x86bin.labelOffset expects one string literal argument"
                    ));
                };
                validate_x86_label(label)?;
                self.asm
                    .push_str(&format!("  mov ax, offset {label}\n"));
                Ok(())
            }
            "trampoline" => {
                let Some(perry_hir::Expr::String(label)) = args.first() else {
                    return Err(anyhow!(
                        "x86bin.trampoline expects (labelName: string, body: string)"
                    ));
                };
                validate_x86_label(label)?;
                let Some(perry_hir::Expr::String(body)) = args.get(1) else {
                    return Err(anyhow!(
                        "x86bin.trampoline expects (labelName: string, body: string)"
                    ));
                };
                let mut block = format!("{label}:\n");
                for line in body.lines() {
                    block.push_str("  ");
                    block.push_str(line);
                    block.push('\n');
                }
                self.trampolines.push(block);
                Ok(())
            }
            "cli" => {
                self.asm.push_str("  cli\n");
                Ok(())
            }
            "sti" => {
                self.asm.push_str("  sti\n");
                Ok(())
            }
            "bytes" => {
                let mut bytes = Vec::with_capacity(args.len());
                for arg in args {
                    bytes.push(literal_u8(arg).ok_or_else(|| {
                        anyhow!("x86bin.bytes expects 0..255 integer literal arguments")
                    })?);
                }
                let label = self.add_raw_bytes(&bytes);
                self.asm
                    .push_str(&format!("  mov ax, offset {label}\n"));
                Ok(())
            }
            "cstr" => {
                let Some(perry_hir::Expr::String(s)) = args.first() else {
                    return Err(anyhow!("x86bin.cstr expects one string literal argument"));
                };
                let mut bytes = s.as_bytes().to_vec();
                bytes.push(0);
                let label = self.add_raw_bytes(&bytes);
                self.asm
                    .push_str(&format!("  mov ax, offset {label}\n"));
                Ok(())
            }
            "dstr" => {
                let Some(perry_hir::Expr::String(s)) = args.first() else {
                    return Err(anyhow!("x86bin.dstr expects one string literal argument"));
                };
                let mut bytes = s.as_bytes().to_vec();
                bytes.push(0x24);
                let label = self.add_raw_bytes(&bytes);
                self.asm
                    .push_str(&format!("  mov ax, offset {label}\n"));
                Ok(())
            }
            "inB" => {
                if args.len() != 1 {
                    return Err(anyhow!("x86bin.inB expects (port)"));
                }
                self.emit_expr_to_reg(&args[0], "dx")?;
                self.asm.push_str("  in al, dx\n");
                self.asm.push_str("  xor ah, ah\n");
                Ok(())
            }
            "outB" => {
                if args.len() != 2 {
                    return Err(anyhow!("x86bin.outB expects (port, value)"));
                }
                self.emit_expr_to_reg(&args[0], "dx")?;
                self.emit_expr_to_reg(&args[1], "ax")?;
                self.asm.push_str("  out dx, al\n");
                Ok(())
            }
            _ => Err(anyhow!("unknown x86bin method: {method}")),
        }
    }

    fn emit_ts_os_call(&mut self, method: &str, args: &[perry_hir::Expr]) -> Result<()> {
        match method {
            "print" => {
                // Standard DOS write-to-handle (INT 21h AH=40h) on stdout
                // (BX=1). The length is computed at runtime by walking the
                // NUL-terminated string buffer that string literals and
                // `readLine` produce, so callers pass plain TypeScript
                // strings.
                if args.len() != 1 {
                    return Err(anyhow!("ts-os.print expects one string argument"));
                }
                self.emit_expr_to_reg(&args[0], "dx")?;
                let loop_lbl = self.label("print_strlen");
                let done_lbl = self.label("print_strlen_done");
                self.asm.push_str("  mov si, dx\n");
                self.asm.push_str("  xor cx, cx\n");
                self.asm.push_str(&format!("{loop_lbl}:\n"));
                self.asm.push_str("  mov al, BYTE PTR [si]\n");
                self.asm.push_str("  cmp al, 0\n");
                self.asm.push_str(&format!("  je {done_lbl}\n"));
                self.asm.push_str("  inc si\n");
                self.asm.push_str("  inc cx\n");
                self.asm.push_str(&format!("  jmp {loop_lbl}\n"));
                self.asm.push_str(&format!("{done_lbl}:\n"));
                self.asm.push_str("  mov bx, 1\n");
                self.asm.push_str("  mov ah, 0x40\n");
                self.asm.push_str("  int 0x21\n");
                Ok(())
            }
            "printChar" => {
                // INT 21h AH=02h, DL=character. Convenient for building
                // output a glyph at a time (e.g. user-mode decimal printing
                // in COMMAND.COM).
                if args.len() != 1 {
                    return Err(anyhow!("ts-os.printChar expects one character"));
                }
                self.emit_expr_to_reg(&args[0], "dx")?;
                self.asm.push_str("  and dx, 0x00ff\n");
                self.asm.push_str("  mov ah, 0x02\n");
                self.asm.push_str("  int 0x21\n");
                Ok(())
            }
            "readLine" => {
                // INT 21h AH=0Ah buffered input. Allocates a 130-byte
                // buffer (max=126 + count + 126 chars + final NUL slot),
                // calls the service, then NUL-terminates the data so the
                // caller can treat it as a regular TypeScript string.
                if !args.is_empty() {
                    return Err(anyhow!("ts-os.readLine expects no arguments"));
                }
                let mut bytes = Vec::with_capacity(130);
                bytes.push(126);
                bytes.resize(130, 0);
                let label = self.add_raw_bytes(&bytes);
                self.asm.push_str(&format!("  mov dx, offset {label}\n"));
                self.asm.push_str(&format!("  mov BYTE PTR [{label}], 126\n"));
                self.asm.push_str(&format!("  mov BYTE PTR [{label}+1], 0\n"));
                self.asm.push_str("  mov ax, 0x0a00\n");
                self.asm.push_str("  int 0x21\n");
                self.asm.push_str("  xor bx, bx\n");
                self.asm.push_str(&format!("  mov bl, BYTE PTR [{label}+1]\n"));
                self.asm.push_str(&format!("  mov BYTE PTR [bx+{label}+2], 0\n"));
                self.asm.push_str(&format!("  mov ax, offset {label}+2\n"));
                Ok(())
            }
            "findFirst" => {
                // Standard MS-DOS directory enumeration. Allocate the
                // program-wide DTA on first use, point INT 21h AH=1Ah at
                // it, then INT 21h AH=4Eh with the user's pattern. The
                // kernel fills DTA+0x1A (size) and DTA+0x1E (ASCIIZ name)
                // and writes a single NUL at DTA+0x1E when no entries
                // match — both of which the caller observes by looking at
                // the returned name pointer.
                if args.len() != 1 {
                    return Err(anyhow!("ts-os.findFirst expects (pattern)"));
                }
                let dta = self.get_or_allocate_dta();
                self.asm.push_str(&format!("  mov dx, offset {dta}\n"));
                self.asm.push_str("  mov ah, 0x1a\n");
                self.asm.push_str("  int 0x21\n");
                self.emit_expr_to_reg(&args[0], "dx")?;
                self.asm.push_str("  xor cx, cx\n");
                self.asm.push_str("  mov ah, 0x4e\n");
                self.asm.push_str("  int 0x21\n");
                self.asm.push_str(&format!("  mov ax, offset {dta}\n"));
                self.asm.push_str("  add ax, 0x1e\n");
                Ok(())
            }
            "findNext" => {
                // INT 21h AH=4Fh. The kernel keeps its own per-program
                // cursor, so we just call the service and return the same
                // DTA filename pointer.
                if !args.is_empty() {
                    return Err(anyhow!("ts-os.findNext expects no arguments"));
                }
                let dta = self.get_or_allocate_dta();
                self.asm.push_str("  mov ah, 0x4f\n");
                self.asm.push_str("  int 0x21\n");
                self.asm.push_str(&format!("  mov ax, offset {dta}\n"));
                self.asm.push_str("  add ax, 0x1e\n");
                Ok(())
            }
            "findSize" => {
                // Read the low word of the size that the kernel wrote at
                // DTA+0x1A in the most recent findFirst/findNext call. The
                // DTA stores a 32-bit size; we only return the low 16 bits
                // (good for any file that fits on a single floppy).
                if !args.is_empty() {
                    return Err(anyhow!("ts-os.findSize expects no arguments"));
                }
                let dta = self.get_or_allocate_dta();
                self.asm.push_str(&format!("  mov ax, WORD PTR [{dta}+0x1a]\n"));
                Ok(())
            }
            "exec" => {
                if args.len() != 1 {
                    return Err(anyhow!("ts-os.exec expects (programName)"));
                }
                self.emit_expr_to_reg(&args[0], "dx")?;
                self.asm.push_str("  mov ax, 0x4b00\n");
                self.asm.push_str("  int 0x21\n");
                Ok(())
            }
            "exit" => {
                if args.len() > 1 {
                    return Err(anyhow!("ts-os.exit expects zero or one argument"));
                }
                if let Some(code) = args.first() {
                    self.emit_expr_to_reg(code, "ax")?;
                    self.asm.push_str("  and ax, 0x00ff\n");
                    self.asm.push_str("  or ax, 0x4c00\n");
                } else {
                    self.asm.push_str("  mov ax, 0x4c00\n");
                }
                self.asm.push_str("  int 0x21\n");
                Ok(())
            }
            "mkdir" => {
                if args.len() != 1 {
                    return Err(anyhow!("ts-os.mkdir expects (path)"));
                }
                self.emit_expr_to_reg(&args[0], "dx")?;
                self.asm.push_str("  mov ah, 0x39\n");
                self.asm.push_str("  int 0x21\n");
                Ok(())
            }
            "chdir" => {
                if args.len() != 1 {
                    return Err(anyhow!("ts-os.chdir expects (path)"));
                }
                self.emit_expr_to_reg(&args[0], "dx")?;
                self.asm.push_str("  mov ah, 0x3b\n");
                self.asm.push_str("  int 0x21\n");
                Ok(())
            }
            "cwd" => {
                // INT 21h AH=47h: DL=drive (0=default), DS:SI = 64-byte
                // destination buffer. Returns ASCIIZ path without drive
                // letter and without leading backslash, matching real
                // MS-DOS. We hand out a per-program 65-byte buffer the
                // backend allocates lazily and return its address so the
                // caller can pass it to tsos.print.
                if !args.is_empty() {
                    return Err(anyhow!("ts-os.cwd expects no arguments"));
                }
                let label = self.get_or_allocate_cwd_buf();
                self.asm.push_str(&format!("  mov si, offset {label}\n"));
                self.asm.push_str("  xor dl, dl\n");
                self.asm.push_str("  mov ah, 0x47\n");
                self.asm.push_str("  int 0x21\n");
                self.asm.push_str(&format!("  mov ax, offset {label}\n"));
                Ok(())
            }
            "openRead" => {
                if args.len() != 1 {
                    return Err(anyhow!("ts-os.openRead expects (path)"));
                }
                self.emit_expr_to_reg(&args[0], "dx")?;
                self.asm.push_str("  mov ax, 0x3d00\n");
                self.asm.push_str("  int 0x21\n");
                Ok(())
            }
            "openWrite" => {
                if args.len() != 1 {
                    return Err(anyhow!("ts-os.openWrite expects (path)"));
                }
                self.emit_expr_to_reg(&args[0], "dx")?;
                // AH=3Ch with CX=0x20 (archive attribute).
                self.asm.push_str("  mov cx, 0x0020\n");
                self.asm.push_str("  mov ah, 0x3c\n");
                self.asm.push_str("  int 0x21\n");
                Ok(())
            }
            "close" => {
                if args.len() != 1 {
                    return Err(anyhow!("ts-os.close expects (handle)"));
                }
                self.emit_expr_to_reg(&args[0], "bx")?;
                self.asm.push_str("  mov ah, 0x3e\n");
                self.asm.push_str("  int 0x21\n");
                Ok(())
            }
            "readToBuf" => {
                // Reads up to `max` bytes into the per-program I/O
                // buffer. Returns AX = bytes actually read (0 = EOF).
                // The caller can immediately call writeFromBuf to send
                // the same bytes elsewhere.
                if args.len() != 2 {
                    return Err(anyhow!("ts-os.readToBuf expects (handle, maxBytes)"));
                }
                let buf = self.get_or_allocate_io_buf();
                self.emit_expr_to_reg(&args[0], "bx")?;
                self.emit_expr_to_reg(&args[1], "cx")?;
                self.asm.push_str(&format!("  mov dx, offset {buf}\n"));
                self.asm.push_str("  mov ah, 0x3f\n");
                self.asm.push_str("  int 0x21\n");
                Ok(())
            }
            "writeFromBuf" => {
                if args.len() != 2 {
                    return Err(anyhow!("ts-os.writeFromBuf expects (handle, byteCount)"));
                }
                let buf = self.get_or_allocate_io_buf();
                self.emit_expr_to_reg(&args[0], "bx")?;
                self.emit_expr_to_reg(&args[1], "cx")?;
                self.asm.push_str(&format!("  mov dx, offset {buf}\n"));
                self.asm.push_str("  mov ah, 0x40\n");
                self.asm.push_str("  int 0x21\n");
                Ok(())
            }
            "bufByte" => {
                // Read the byte at `str + index`. Treats the string
                // pointer like a NUL-terminated character buffer; the
                // call site is morally `str.charCodeAt(index)`.
                if args.len() != 2 {
                    return Err(anyhow!("ts-os.bufByte expects (str, index)"));
                }
                self.emit_expr_to_reg(&args[0], "bx")?;
                self.emit_expr_to_reg(&args[1], "ax")?;
                self.asm.push_str("  add bx, ax\n");
                self.asm.push_str("  xor ax, ax\n");
                self.asm.push_str("  mov al, BYTE PTR [bx]\n");
                Ok(())
            }
            "bufSetByte" => {
                // Write `value` to `str + index`. Lets the shell
                // terminate readLine's buffer at a space to split
                // tokens without copying.
                if args.len() != 3 {
                    return Err(anyhow!("ts-os.bufSetByte expects (str, index, value)"));
                }
                self.emit_expr_to_reg(&args[0], "bx")?;
                self.emit_expr_to_reg(&args[1], "cx")?;
                self.emit_expr_to_reg(&args[2], "ax")?;
                self.asm.push_str("  add bx, cx\n");
                self.asm.push_str("  mov BYTE PTR [bx], al\n");
                Ok(())
            }
            "bufSlice" => {
                // Return a string pointing at `str + index`. Both
                // pointers walk the same underlying NUL-terminated
                // buffer, so callers can pass the slice to print,
                // openRead, etc.
                if args.len() != 2 {
                    return Err(anyhow!("ts-os.bufSlice expects (str, index)"));
                }
                self.emit_expr_to_reg(&args[0], "ax")?;
                self.emit_expr_to_reg(&args[1], "bx")?;
                self.asm.push_str("  add ax, bx\n");
                Ok(())
            }
            _ => Err(anyhow!("unknown ts-os native method: {method}")),
        }
    }
}

fn literal_u8(expr: &perry_hir::Expr) -> Option<u8> {
    match expr {
        perry_hir::Expr::Integer(n) if (0..=255).contains(n) => Some(*n as u8),
        perry_hir::Expr::Number(n) if n.fract() == 0.0 && (0.0..=255.0).contains(n) => {
            Some(*n as u8)
        }
        _ => None,
    }
}

fn literal_u16(expr: &perry_hir::Expr) -> Option<u16> {
    match expr {
        perry_hir::Expr::Integer(n) if (0..=u16::MAX as i64).contains(n) => Some(*n as u16),
        perry_hir::Expr::Number(n) if n.fract() == 0.0 && (0.0..=u16::MAX as f64).contains(n) => {
            Some(*n as u16)
        }
        _ => None,
    }
}

fn validate_x86_label(label: &str) -> Result<()> {
    let mut chars = label.chars();
    let Some(first) = chars.next() else {
        return Err(anyhow!("x86 label cannot be empty"));
    };
    if !(first == '_' || first == '.' || first.is_ascii_alphabetic()) {
        return Err(anyhow!("invalid x86 label: {label:?}"));
    }
    if !chars.all(|c| c == '_' || c == '.' || c.is_ascii_alphanumeric()) {
        return Err(anyhow!("invalid x86 label: {label:?}"));
    }
    Ok(())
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
