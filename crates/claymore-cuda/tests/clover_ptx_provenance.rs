//! Provenance and freeze guard for the shipped PTX modules.
//!
//! `kernels/clover.manifest.sha256` records the nvcc toolchain, the exact
//! compile command, and the SHA-256 of every kernel source and PTX module
//! under `crates/claymore-cuda/kernels` and `crates/claymore-cuda/src/kernels`.
//!
//! This test is the M10/M8 freeze guard: the hashes for `m10.ptx`,
//! `m8_f32.ptx` and `m8_bf16.ptx` must stay equal to the committed values
//! (equal to their git HEAD versions). NEVER regenerate those PTX files to
//! make this test pass — if a frozen module changed, the change is a
//! regression. When a Clover kernel source legitimately changes, regenerate
//! only `clover.ptx` with the manifest's `command:` line and refresh the
//! `clover.*` hashes in the manifest.
//!
//! Runs `sha256sum` from `PATH` (Linux CI hosts); requires no extra crates.

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

/// The complete `.visible .entry` surface of `clover.ptx` (M11.5 + M11.6).
const CLOVER_ENTRIES: [&str; 22] = [
    "claymore_gdn_gates_f32",
    "claymore_causal_conv_silu_f32",
    "claymore_block_conv_silu_f32",
    "claymore_recurrent_commit_f32",
    "claymore_block_preview_f32",
    "claymore_rms_norm_silu_gate_f32",
    "claymore_rms_norm_silu_gate_bf16",
    "claymore_silu_mul_up_f32",
    "claymore_silu_mul_up_bf16",
    "claymore_router_top_k_clover_f32",
    "claymore_rms_norm_zero_centered_f32",
    "claymore_rms_norm_zero_centered_bf16",
    "claymore_attention_output_gate_f32",
    "claymore_attention_output_gate_bf16",
    "claymore_sigmoid_f32",
    "claymore_sigmoid_bf16",
    "claymore_mul_f32",
    "claymore_mul_bf16",
    "claymore_rotary_embed_partial_f32",
    "claymore_rotary_embed_partial_bf16",
    "claymore_attention_fp32_scores_f32",
    "claymore_attention_fp32_scores_bf16",
];

const EXPECTED_NVCC_LINE: &str = "nvcc: Cuda compilation tools, release 13.0, V13.0.48";
const EXPECTED_COMMAND_LINE: &str = "command: nvcc -arch=compute_120 -code=compute_120 -O3 -ptx -fmad=false -o crates/claymore-cuda/src/kernels/clover.ptx crates/claymore-cuda/kernels/clover.cu";

fn repo_root() -> PathBuf {
    // crates/claymore-cuda -> repo root
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("crate lives two levels below the repo root")
        .to_path_buf()
}

fn manifest_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("kernels/clover.manifest.sha256")
}

struct Manifest {
    files: Vec<(String, String)>, // (repo-relative path, lowercase sha256)
}

fn parse_manifest() -> Manifest {
    let path = manifest_path();
    let text = fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("cannot read manifest {}: {e}", path.display()));
    let mut in_files = false;
    let mut seen_toolchain = false;
    let mut seen_nvcc = false;
    let mut seen_command = false;
    let mut files = Vec::new();
    for line in text.lines() {
        let line = line.trim_end();
        if line.is_empty() {
            continue;
        }
        if line == "# toolchain" {
            assert!(!seen_toolchain, "duplicate # toolchain section");
            seen_toolchain = true;
            in_files = false;
            continue;
        }
        if line == "# files" {
            assert!(seen_toolchain, "# files section must follow # toolchain");
            assert!(!in_files, "duplicate # files section");
            in_files = true;
            continue;
        }
        if !in_files {
            if line == EXPECTED_NVCC_LINE {
                seen_nvcc = true;
            } else if line == EXPECTED_COMMAND_LINE {
                seen_command = true;
            } else {
                panic!("unexpected toolchain line: {line:?}");
            }
            continue;
        }
        let mut fields = line.split("  ");
        let prefix = fields.next().expect("file line has a sha256 marker");
        assert_eq!(prefix, "sha256", "bad manifest file line: {line:?}");
        let rel = fields.next().expect("file line has a path");
        let hash = fields.next().expect("file line has a hash");
        assert!(fields.next().is_none(), "bad manifest file line: {line:?}");
        assert!(
            hash.len() == 64
                && hash
                    .bytes()
                    .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()),
            "bad hash field in manifest line: {line:?}"
        );
        files.push((rel.to_owned(), hash.to_owned()));
    }
    assert!(
        seen_toolchain && seen_nvcc && seen_command,
        "manifest is missing the toolchain header (nvcc line / command line)"
    );
    assert!(!files.is_empty(), "manifest has no file entries");
    Manifest { files }
}

fn sha256sum(path: &Path) -> String {
    let out = Command::new("sha256sum")
        .arg(path)
        .output()
        .expect("`sha256sum` must be on PATH (coreutils, Linux CI host)");
    assert!(
        out.status.success(),
        "sha256sum failed for {}: {}",
        path.display(),
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8(out.stdout).expect("sha256sum prints UTF-8");
    stdout
        .split_whitespace()
        .next()
        .expect("sha256sum prints the digest first")
        .to_owned()
}

fn read_ptx(name: &str) -> String {
    let path = repo_root().join(name);
    fs::read_to_string(&path).unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()))
}

/// Every manifest hash must match the bytes on disk, and every kernel file on
/// disk must be listed in the manifest (two-way set check, excluding the
/// manifest itself).
#[test]
fn manifest_hashes_match_disk_and_cover_kernel_tree() {
    let manifest = parse_manifest();
    let root = repo_root();

    let mut listed: BTreeSet<&str> = BTreeSet::new();
    for (rel, expected) in &manifest.files {
        assert!(
            rel.starts_with("crates/claymore-cuda/"),
            "manifest path escapes the crate: {rel}"
        );
        let dup = listed.insert(rel.as_str());
        assert!(dup, "duplicate manifest entry for {rel}");
        let actual = sha256sum(&root.join(rel));
        assert_eq!(
            &actual, expected,
            "hash drift for {rel}; frozen modules must never be regenerated"
        );
    }

    let mut on_disk: BTreeSet<String> = BTreeSet::new();
    for dir in [
        "crates/claymore-cuda/kernels",
        "crates/claymore-cuda/src/kernels",
    ] {
        let abs = root.join(dir);
        let entries =
            fs::read_dir(&abs).unwrap_or_else(|e| panic!("cannot read {}: {e}", abs.display()));
        for entry in entries {
            let entry = entry.expect("readable kernel directory entry");
            let file_name = entry.file_name();
            if file_name == "clover.manifest.sha256" || !entry.path().is_file() {
                continue;
            }
            on_disk.insert(format!("{dir}/{}", file_name.to_string_lossy()));
        }
    }

    let listed_set: BTreeSet<String> = manifest.files.iter().map(|(p, _)| p.clone()).collect();
    let missing_from_manifest: Vec<&String> = on_disk.difference(&listed_set).collect();
    let missing_on_disk: Vec<&String> = listed_set.difference(&on_disk).collect();
    assert!(
        missing_from_manifest.is_empty() && missing_on_disk.is_empty(),
        "manifest/kernel-tree drift; missing from manifest: {missing_from_manifest:?}, listed but absent: {missing_on_disk:?}"
    );
}

/// The frozen M10/M8 PTX modules must keep their committed hashes. This is
/// the freeze guard proper: these three files are pinned to their git HEAD
/// content and must never be recompiled.
#[test]
fn frozen_ptx_modules_match_manifest() {
    let manifest = parse_manifest();
    let root = repo_root();
    for frozen in [
        "crates/claymore-cuda/src/kernels/m10.ptx",
        "crates/claymore-cuda/src/kernels/m8_f32.ptx",
        "crates/claymore-cuda/src/kernels/m8_bf16.ptx",
    ] {
        let expected = manifest
            .files
            .iter()
            .find(|(p, _)| p == frozen)
            .unwrap_or_else(|| panic!("{frozen} missing from the manifest"))
            .1
            .clone();
        let actual = sha256sum(&root.join(frozen));
        assert_eq!(actual, expected, "{frozen} drifted from the committed PTX");
    }
}

/// `clover.ptx` must be an sm_120 / PTX ISA 9.0 module exposing exactly the
/// 22 Clover entries — no more, no fewer.
#[test]
fn clover_ptx_target_and_exact_entry_surface() {
    let ptx = read_ptx("crates/claymore-cuda/src/kernels/clover.ptx");

    assert!(
        ptx.lines()
            .any(|line| line.split_whitespace().collect::<Vec<_>>() == [".target", "sm_120"]),
        "clover.ptx must declare `.target sm_120`"
    );
    assert!(
        ptx.lines()
            .any(|line| line.split_whitespace().collect::<Vec<_>>() == [".version", "9.0"]),
        "clover.ptx must declare `.version 9.0`"
    );

    let mut found: Vec<&str> = Vec::new();
    let rest = ptx.as_str();
    let mut haystack = rest;
    while let Some(idx) = haystack.find(".visible .entry ") {
        let after = &haystack[idx + ".visible .entry ".len()..];
        let name = after
            .bytes()
            .take_while(|b| b.is_ascii_alphanumeric() || *b == b'_')
            .count();
        let name = &after[..name];
        assert!(
            after[name.len()..].starts_with('('),
            "entry declaration must be `.visible .entry NAME(`, got: {name}"
        );
        found.push(name);
        haystack = &after[name.len()..];
    }

    let found_set: BTreeSet<&str> = found.iter().copied().collect();
    assert_eq!(
        found.len(),
        found_set.len(),
        "duplicate entries in clover.ptx: {found:?}"
    );
    let expected_set: BTreeSet<&str> = CLOVER_ENTRIES.iter().copied().collect();
    assert_eq!(
        found_set,
        expected_set,
        "clover.ptx entry surface drift; found {} entries",
        found.len()
    );
    assert_eq!(found.len(), 22, "clover.ptx must expose exactly 22 entries");
}

/// The Clover module must be self-contained: no M10 linear/attention entries,
/// and the Clover attention is `claymore_attention_fp32_scores_*`, not the
/// M10 `claymore_attention_*` kernels.
#[test]
fn clover_ptx_excludes_m10_symbols() {
    let ptx = read_ptx("crates/claymore-cuda/src/kernels/clover.ptx");
    for forbidden in ["claymore_linear_f32", "claymore_attention_f32"] {
        assert!(
            !ptx.contains(forbidden),
            "clover.ptx must not contain the M10 symbol {forbidden}; separate modules"
        );
    }
}

/// The frozen M10 module must not have absorbed any Clover kernels: it keeps
/// its own attention/rotary entries and none of the new GDN / partial-RoPE
/// entries.
#[test]
fn m10_ptx_excludes_clover_symbols() {
    let ptx = read_ptx("crates/claymore-cuda/src/kernels/m10.ptx");
    // The committed m10.ptx rotary entry is `claymore_rotary_embed_f32`
    // (there is no `claymore_rotary_f32` in the module).
    for required in ["claymore_attention_bf16", "claymore_rotary_embed_f32"] {
        assert!(
            ptx.contains(required),
            "m10.ptx must still contain {required}"
        );
    }
    for forbidden in [
        "claymore_gdn_gates_f32",
        "claymore_rotary_embed_partial_f32",
    ] {
        assert!(
            !ptx.contains(forbidden),
            "m10.ptx must not contain the Clover symbol {forbidden}"
        );
    }
}
