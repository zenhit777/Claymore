#!/usr/bin/env bash
# Issue #76 — campagne de validation materielle CUDA sur RTX 5090 (sm_120).
#
# Ce script n'alloue aucune VRAM par lui-meme : il ne fait qu'enchainer les
# commandes de campagne et archiver leurs sorties brutes. Chaque etape qui
# touche le GPU exige une autorisation ecrite et explicite du proprietaire
# pour cette session materielle precise (AGENTS.md, issue #76 §B.5).
#
# Usage:
#   issue-76-cuda-campaign.sh <repertoire-checkpoint> <repertoire-dump-g8> <repertoire-sortie>
#
# Variables d'environnement reconnues :
#   CUDA_VISIBLE_DEVICES  selection du device (defaut : inchange)
#   ISSUE76_SKIP_CPU       mettre a 1 pour ne pas rejouer le bras CPU de
#                          comparaison (le bras CUDA reste obligatoire)
set -euo pipefail

CKPT=${1:?usage: issue-76-cuda-campaign.sh <checkpoint> <g8-dump> <out>}
G8DIR=${2:?usage: issue-76-cuda-campaign.sh <checkpoint> <g8-dump> <out>}
OUT=${3:?usage: issue-76-cuda-campaign.sh <checkpoint> <g8-dump> <out>}

REPO=${REPO:-$(git rev-parse --show-toplevel)}

# Fail closed: no GPU query, allocation or kernel launch is permitted until
# the owner has posted an explicit authorization for this exact code SHA.
CODE_SHA=$(git -C "$REPO" rev-parse HEAD)
AUTH_REF=${ISSUE76_AUTHORIZATION_REF:-}
AUTH_SHA=${ISSUE76_AUTHORIZED_CODE_SHA:-}
if [[ -z "$AUTH_REF" ]]; then
  echo "ERROR: explicit owner authorization comment is required before the hardware campaign" >&2
  exit 3
fi
if [[ ! "$AUTH_REF" =~ ^https://github\.com/zenhit777/Claymore/issues/76#issuecomment-[0-9]+$ ]]; then
  echo "ERROR: ISSUE76_AUTHORIZATION_REF must link to an owner comment on issue #76" >&2
  exit 3
fi
if [[ "$AUTH_SHA" != "$CODE_SHA" ]]; then
  echo "ERROR: ISSUE76_AUTHORIZED_CODE_SHA must equal the current campaign code SHA ($CODE_SHA)" >&2
  exit 3
fi

mkdir -p "$OUT"
STAMP=$(date -u +%Y-%m-%dT%H-%M-%SZ)
export CODE_SHA STAMP AUTH_REF AUTH_SHA

echo "=== Issue #76 — campagne CUDA RTX 5090 ==="
echo "code_sha=$CODE_SHA"
echo "checkpoint=$CKPT"
echo "g8_dump=$G8DIR"
echo "out=$OUT"
echo "stamp=$STAMP"

# ---------------------------------------------------------------- 0. etat GPU
# Lecture seule : aucune allocation VRAM.
echo "--- 0. etat GPU (lecture seule) ---"
nvidia-smi 2>&1 | tee "$OUT/issue-76-$STAMP-00-nvidia-smi.log"
nvidia-smi --query-gpu=index,name,compute_cap,memory.total,memory.used,memory.free,utilization.gpu,driver_version \
  --format=csv 2>&1 | tee "$OUT/issue-76-$STAMP-00-nvidia-smi-query.log"
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>&1 \
  | tee "$OUT/issue-76-$STAMP-00-nvidia-smi-compute-apps.log"

GPU_QUERY=$(nvidia-smi --query-gpu=name,compute_cap,memory.free --format=csv,noheader,nounits)
mapfile -t GPU_LINES <<< "$GPU_QUERY"
if (( ${#GPU_LINES[@]} != 1 )); then
  echo "ERROR: exactly one GPU is required for this campaign" >&2
  exit 4
fi
IFS=',' read -r GPU_NAME COMPUTE_CAP FREE_MIB <<< "${GPU_LINES[0]}"
GPU_NAME=$(printf '%s' "$GPU_NAME" | xargs)
COMPUTE_CAP=$(printf '%s' "$COMPUTE_CAP" | xargs)
FREE_MIB=$(printf '%s' "$FREE_MIB" | xargs)
if [[ "$GPU_NAME" != *"RTX 5090"* || "$COMPUTE_CAP" != "12.0" ]]; then
  echo "ERROR: expected NVIDIA RTX 5090 / sm_120, observed $GPU_NAME / $COMPUTE_CAP" >&2
  exit 4
fi
if [[ ! "$FREE_MIB" =~ ^[0-9]+$ ]] || (( FREE_MIB < 12288 )); then
  echo "ERROR: at least 12288 MiB free VRAM is required; observed $FREE_MIB MiB" >&2
  exit 4
fi
COMPUTE_APPS=$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader)
if [[ -n "$(printf '%s' "$COMPUTE_APPS" | tr -d '[:space:]')" ]]; then
  echo "ERROR: concurrent CUDA compute processes detected; refusing to start" >&2
  printf '%s\n' "$COMPUTE_APPS" >&2
  exit 4
fi
echo "preflight_gpu=$GPU_NAME compute_cap=$COMPUTE_CAP free_mib=$FREE_MIB compute_apps=none"
echo "owner_authorization_ref=$AUTH_REF"
echo "authorized_code_sha=$AUTH_SHA"

# The recorded campaign host is WSL2. Keep the driver library path explicit
# for both linking and runtime loading of the CUDA driver feature.
CUDA_DRIVER_LIB_DIR=${CUDA_DRIVER_LIB_DIR:-/usr/lib/wsl/lib}
if [[ ! -e "$CUDA_DRIVER_LIB_DIR/libcuda.so" && ! -e "$CUDA_DRIVER_LIB_DIR/libcuda.so.1" ]]; then
  echo "ERROR: CUDA driver library not found under $CUDA_DRIVER_LIB_DIR" >&2
  exit 4
fi
export RUSTFLAGS="${RUSTFLAGS:+$RUSTFLAGS }-L native=$CUDA_DRIVER_LIB_DIR"
export LD_LIBRARY_PATH="$CUDA_DRIVER_LIB_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# Always capture the post-run device state when a campaign command fails.
capture_failure_postflight() {
  local status=$?
  trap - EXIT
  if (( status != 0 )); then
    set +e
    nvidia-smi 2>&1 | tee "$OUT/issue-76-$STAMP-06-nvidia-smi-failure-post.log"
    nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv 2>&1 \
      | tee "$OUT/issue-76-$STAMP-06-compute-apps-failure-post.log"
  fi
  exit "$status"
}
trap capture_failure_postflight EXIT

# ------------------------------------------------------- 1. preparation (CPU)
# Aucune VRAM : compilation, provenance PTX,.ptx diplomes, journal de reference.
echo "--- 1. preparation CPU (aucune VRAM) ---"
{
  echo "code_sha=$CODE_SHA"
  echo "rustc=$(rustc --version)"
  echo "cargo=$(cargo --version)"
  echo "nvcc=$(/usr/local/cuda-13.0/bin/nvcc --version | tail -2 | head -1)"
  echo "glibc=$(ldd --version | head -1)"
  echo "--- sha256 du checkpoint authentique ---"
  (
    cd "$CKPT"
    printf '%s  config.json\n%s  model.safetensors.index.json\n' \
      "e07639edf658af63dbbb52b6eb488d72d1a2f194f15638539b02e3e94b76ecf5" \
      "6270f95c35739b2c40db0026e8683fb84544c258fa637cd88a3b4887a79fd063" \
      | sha256sum -c -
    sha256sum -c "$REPO/docs/audits/m11.1-final-2026-11-26-pinned-asset-sha256.txt"
  ) 2>&1 | tee "$OUT/issue-76-$STAMP-01-checkpoint-sha256.log"
  echo "--- sha256 des sources et PTX ---"
  (cd "$REPO" && sha256sum \
    crates/claymore-cuda/kernels/clover.cu \
    crates/claymore-cuda/kernels/clover_math.cuh \
    crates/claymore-cuda/kernels/clover.manifest.sha256 \
    crates/claymore-cuda/src/kernels/clover.ptx \
    crates/claymore-cuda/src/kernels/m8_f32.ptx \
    crates/claymore-cuda/src/kernels/m8_bf16.ptx \
    crates/claymore-cuda/src/kernels/m10.ptx)
} 2>&1 | tee "$OUT/issue-76-$STAMP-01-provenance.log"

# Le PTX livre doit etre reproductible par la commande figee dans le manifeste.
(cd "$REPO" && /usr/local/cuda-13.0/bin/nvcc -arch=compute_120 -code=compute_120 -O3 -ptx -fmad=false \
  -o "$OUT/clover-repro.ptx" crates/claymore-cuda/kernels/clover.cu) 2>&1 \
  | tee "$OUT/issue-76-$STAMP-01-ptx-regen.log"
sha256sum "$OUT/clover-repro.ptx" "$REPO/crates/claymore-cuda/src/kernels/clover.ptx" \
  | tee "$OUT/issue-76-$STAMP-01-ptx-regen-sha256.log"
cmp -s "$OUT/clover-repro.ptx" "$REPO/crates/claymore-cuda/src/kernels/clover.ptx" \
  && echo "ptx_reproduit=identique" | tee -a "$OUT/issue-76-$STAMP-01-ptx-regen-sha256.log" \
  || { echo "ptx_reproduit=DIVERGENT — campagne non admissible" | tee -a "$OUT/issue-76-$STAMP-01-ptx-regen-sha256.log"; exit 4; }

(cd "$REPO" && cargo build --release --locked -p claymore-model-clover --features cuda-driver --tests) 2>&1 \
  | tee "$OUT/issue-76-$STAMP-01-build.log"

# ------------------------------------------- 2. primitives Clover (matériel)
# Ordre sequential : du cas le plus petit au plus representatif.
echo "--- 2. primitives Clover (differentiels CPU/CUDA bit-exact) ---"
(cd "$REPO" && cargo test --release --locked -p claymore-memory --features cuda-driver \
  --test hardware_m11_5_clover_primitives -- --ignored --nocapture --test-threads 1) 2>&1 \
  | tee "$OUT/issue-76-$STAMP-02-clover-primitives.log"

# ------------------------------------------- 3. memoire / transferts (materiel)
echo "--- 3. memoire, transferts et gardes de duree de vie ---"
(cd "$REPO" && cargo test --release --locked -p claymore-memory --features cuda-driver \
  --test hardware_cuda_memory -- --ignored --nocapture --test-threads 1) 2>&1 \
  | tee "$OUT/issue-76-$STAMP-03-cuda-memory.log"
(cd "$REPO" && cargo test --release --locked -p claymore-memory --features cuda-driver \
  --test hardware_cuda_tensor -- --ignored --nocapture --test-threads 1) 2>&1 \
  | tee "$OUT/issue-76-$STAMP-03-cuda-tensor.log"

# --------------------------------------------- 4. rejeu G8.4 sur chemin CUDA
echo "--- 4. rejeu G8.4 checkpoint authentique sur le chemin CUDA integre ---"
export CLAYMORE_M11_CHECKPOINT="$CKPT"
export CLAYMORE_M11_G8_DIR="$G8DIR"
export CLAYMORE_M11_G8_PASS_IDS="${CLAYMORE_M11_G8_PASS_IDS:-run-a,run-b}"
export CLAYMORE_M11_G8_PROTOCOL_SHA="${CLAYMORE_M11_G8_PROTOCOL_SHA:-53e7c53aacebd7c9d8dbff6a9a0bfceb5e793c09}"
export CLAYMORE_M11_G8_BASE_SHA="${CLAYMORE_M11_G8_BASE_SHA:-d134681e37ab7246c051196580d87bd3e52fedfa}"
export CLAYMORE_M11_G8_OUT="$OUT/issue-76-$STAMP-04-g8-cuda-journal.json"
export CLAYMORE_M11_G8_CUDA_OUT="$OUT/issue-76-$STAMP-04-g8-cuda-vs-cpu-journal.json"
(cd "$REPO" && cargo test --release --locked -p claymore-model-clover --features cuda-driver \
  --test issue_76_g8_cuda_replay -- --ignored --nocapture --test-threads 1) 2>&1 \
  | tee "$OUT/issue-76-$STAMP-04-g8-cuda-replay.log"

# --------------------------------------------------- 5. bras CPU de comparaison
if [ "${ISSUE76_SKIP_CPU:-0}" != "1" ]; then
  echo "--- 5. bras CPU de comparaison (reference #57) ---"
  export CLAYMORE_M11_G8_OUT="$OUT/issue-76-$STAMP-05-g8-cpu-journal.json"
  (cd "$REPO" && cargo test --release --locked -p claymore-model-clover \
    --test issue_57_g8_forced_layer -- --ignored --nocapture --test-threads 1) 2>&1 \
    | tee "$OUT/issue-76-$STAMP-05-g8-cpu-replay.log"
fi

# ------------------------------------------------------- 6. etat GPU final
echo "--- 6. etat GPU final et processus residuels ---"
nvidia-smi 2>&1 | tee "$OUT/issue-76-$STAMP-06-nvidia-smi-post.log"
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv 2>&1 \
  | tee "$OUT/issue-76-$STAMP-06-nvidia-smi-compute-apps-post.log"

# ---------------------------------------- 7. erreurs Xid / NVRM / perte de ctx
echo "--- 7. erreurs Xid / NVRM ---"
(dmesg 2>/dev/null || echo "dmesg indisponible dans ce conteneur") \
  | grep -iE 'xid|nvrm|fallen off|GPU fault' | tail -100 \
  | tee "$OUT/issue-76-$STAMP-07-xid-nvrm.log" || true

# ------------------------------------------------------ 8. sommes des preuves
echo "--- 8. sommes des artefacts bruts ---"
(cd "$OUT" && sha256sum ./* > "issue-76-$STAMP-logs.sha256")
cat "$OUT/issue-76-$STAMP-logs.sha256"
echo "campagne terminee"
\n'* ]]; then
  echo "ERROR: exactly one GPU is required for this campaign" >&2
  exit 4
fi
IFS=',' read -r GPU_NAME COMPUTE_CAP FREE_MIB <<< "$GPU_QUERY"
GPU_NAME=$(printf '%s' "$GPU_NAME" | xargs)
COMPUTE_CAP=$(printf '%s' "$COMPUTE_CAP" | xargs)
FREE_MIB=$(printf '%s' "$FREE_MIB" | xargs)
if [[ "$GPU_NAME" != *"RTX 5090"* || "$COMPUTE_CAP" != "12.0" ]]; then
  echo "ERROR: expected NVIDIA RTX 5090 / sm_120, observed $GPU_NAME / $COMPUTE_CAP" >&2
  exit 4
fi
if [[ ! "$FREE_MIB" =~ ^[0-9]+$ ]] || (( FREE_MIB < 12288 )); then
  echo "ERROR: at least 12288 MiB free VRAM is required; observed $FREE_MIB MiB" >&2
  exit 4
fi
COMPUTE_APPS=$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader)
if [[ -n "$(printf '%s' "$COMPUTE_APPS" | tr -d '[:space:]')" ]]; then
  echo "ERROR: concurrent CUDA compute processes detected; refusing to start" >&2
  printf '%s\n' "$COMPUTE_APPS" >&2
  exit 4
fi
echo "preflight_gpu=$GPU_NAME sm_${COMPUTE_CAP/./} free_mib=$FREE_MIB compute_apps=none"
echo "owner_authorization_ref=$AUTH_REF"
echo "authorized_code_sha=$AUTH_SHA"

# The recorded campaign host is WSL2. Keep the driver library path explicit
# for both linking and runtime loading of the CUDA driver feature.
CUDA_DRIVER_LIB_DIR=${CUDA_DRIVER_LIB_DIR:-/usr/lib/wsl/lib}
if [[ ! -e "$CUDA_DRIVER_LIB_DIR/libcuda.so" && ! -e "$CUDA_DRIVER_LIB_DIR/libcuda.so.1" ]]; then
  echo "ERROR: CUDA driver library not found under $CUDA_DRIVER_LIB_DIR" >&2
  exit 4
fi
export RUSTFLAGS="${RUSTFLAGS:+$RUSTFLAGS }-L native=$CUDA_DRIVER_LIB_DIR"
export LD_LIBRARY_PATH="$CUDA_DRIVER_LIB_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# ------------------------------------------------------- 1. preparation (CPU)
# Aucune VRAM : compilation, provenance PTX,.ptx diplomes, journal de reference.
echo "--- 1. preparation CPU (aucune VRAM) ---"
{
  echo "code_sha=$CODE_SHA"
  echo "rustc=$(rustc --version)"
  echo "cargo=$(cargo --version)"
  echo "nvcc=$(/usr/local/cuda-13.0/bin/nvcc --version | tail -2 | head -1)"
  echo "glibc=$(ldd --version | head -1)"
  echo "--- sha256 des sources et PTX ---"
  (cd "$REPO" && sha256sum \
    crates/claymore-cuda/kernels/clover.cu \
    crates/claymore-cuda/kernels/clover_math.cuh \
    crates/claymore-cuda/kernels/clover.manifest.sha256 \
    crates/claymore-cuda/src/kernels/clover.ptx \
    crates/claymore-cuda/src/kernels/m8_f32.ptx \
    crates/claymore-cuda/src/kernels/m8_bf16.ptx \
    crates/claymore-cuda/src/kernels/m10.ptx)
} 2>&1 | tee "$OUT/issue-76-$STAMP-01-provenance.log"

# Le PTX livre doit etre reproductible par la commande figee dans le manifeste.
(cd "$REPO" && /usr/local/cuda-13.0/bin/nvcc -arch=compute_120 -code=compute_120 -O3 -ptx -fmad=false \
  -o "$OUT/clover-repro.ptx" crates/claymore-cuda/kernels/clover.cu) 2>&1 \
  | tee "$OUT/issue-76-$STAMP-01-ptx-regen.log"
sha256sum "$OUT/clover-repro.ptx" "$REPO/crates/claymore-cuda/src/kernels/clover.ptx" \
  | tee "$OUT/issue-76-$STAMP-01-ptx-regen-sha256.log"
cmp -s "$OUT/clover-repro.ptx" "$REPO/crates/claymore-cuda/src/kernels/clover.ptx" \
  && echo "ptx_reproduit=identique" | tee -a "$OUT/issue-76-$STAMP-01-ptx-regen-sha256.log" \
  || { echo "ptx_reproduit=DIVERGENT — campagne non admissible" | tee -a "$OUT/issue-76-$STAMP-01-ptx-regen-sha256.log"; exit 4; }

(cd "$REPO" && cargo build --release --locked -p claymore-model-clover --features cuda-driver --tests) 2>&1 \
  | tee "$OUT/issue-76-$STAMP-01-build.log"

# ------------------------------------------- 2. primitives Clover (matériel)
# Ordre sequential : du cas le plus petit au plus representatif.
echo "--- 2. primitives Clover (differentiels CPU/CUDA bit-exact) ---"
(cd "$REPO" && cargo test --release --locked -p claymore-memory --features cuda-driver \
  --test hardware_m11_5_clover_primitives -- --ignored --nocapture --test-threads 1) 2>&1 \
  | tee "$OUT/issue-76-$STAMP-02-clover-primitives.log"

# ------------------------------------------- 3. memoire / transferts (materiel)
echo "--- 3. memoire, transferts et gardes de duree de vie ---"
(cd "$REPO" && cargo test --release --locked -p claymore-memory --features cuda-driver \
  --test hardware_cuda_memory -- --ignored --nocapture --test-threads 1) 2>&1 \
  | tee "$OUT/issue-76-$STAMP-03-cuda-memory.log"
(cd "$REPO" && cargo test --release --locked -p claymore-memory --features cuda-driver \
  --test hardware_cuda_tensor -- --ignored --nocapture --test-threads 1) 2>&1 \
  | tee "$OUT/issue-76-$STAMP-03-cuda-tensor.log"

# --------------------------------------------- 4. rejeu G8.4 sur chemin CUDA
echo "--- 4. rejeu G8.4 checkpoint authentique sur le chemin CUDA integre ---"
export CLAYMORE_M11_CHECKPOINT="$CKPT"
export CLAYMORE_M11_G8_DIR="$G8DIR"
export CLAYMORE_M11_G8_PASS_IDS="${CLAYMORE_M11_G8_PASS_IDS:-run-a,run-b}"
export CLAYMORE_M11_G8_PROTOCOL_SHA="${CLAYMORE_M11_G8_PROTOCOL_SHA:-53e7c53aacebd7c9d8dbff6a9a0bfceb5e793c09}"
export CLAYMORE_M11_G8_BASE_SHA="${CLAYMORE_M11_G8_BASE_SHA:-d134681e37ab7246c051196580d87bd3e52fedfa}"
export CLAYMORE_M11_G8_OUT="$OUT/issue-76-$STAMP-04-g8-cuda-journal.json"
export CLAYMORE_M11_G8_CUDA_OUT="$OUT/issue-76-$STAMP-04-g8-cuda-vs-cpu-journal.json"
(cd "$REPO" && cargo test --release --locked -p claymore-model-clover --features cuda-driver \
  --test issue_76_g8_cuda_replay -- --ignored --nocapture --test-threads 1) 2>&1 \
  | tee "$OUT/issue-76-$STAMP-04-g8-cuda-replay.log"

# --------------------------------------------------- 5. bras CPU de comparaison
if [ "${ISSUE76_SKIP_CPU:-0}" != "1" ]; then
  echo "--- 5. bras CPU de comparaison (reference #57) ---"
  export CLAYMORE_M11_G8_OUT="$OUT/issue-76-$STAMP-05-g8-cpu-journal.json"
  (cd "$REPO" && cargo test --release --locked -p claymore-model-clover \
    --test issue_57_g8_forced_layer -- --ignored --nocapture --test-threads 1) 2>&1 \
    | tee "$OUT/issue-76-$STAMP-05-g8-cpu-replay.log"
fi

# ------------------------------------------------------- 6. etat GPU final
echo "--- 6. etat GPU final et processus residuels ---"
nvidia-smi 2>&1 | tee "$OUT/issue-76-$STAMP-06-nvidia-smi-post.log"
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv 2>&1 \
  | tee "$OUT/issue-76-$STAMP-06-nvidia-smi-compute-apps-post.log"

# ---------------------------------------- 7. erreurs Xid / NVRM / perte de ctx
echo "--- 7. erreurs Xid / NVRM ---"
(dmesg 2>/dev/null || echo "dmesg indisponible dans ce conteneur") \
  | grep -iE 'xid|nvrm|fallen off|GPU fault' | tail -100 \
  | tee "$OUT/issue-76-$STAMP-07-xid-nvrm.log" || true

# ------------------------------------------------------ 8. sommes des preuves
echo "--- 8. sommes des artefacts bruts ---"
(cd "$OUT" && sha256sum ./* > "issue-76-$STAMP-logs.sha256")
cat "$OUT/issue-76-$STAMP-logs.sha256"
echo "campagne terminee"
