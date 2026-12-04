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
mkdir -p "$OUT"

# Le SHA de code gele est une donnee de preuve : il entre dans le nom de
# chaque artefact brut pour qu'aucun log ne puisse etre attribue a un autre
# etat du depot.
CODE_SHA=$(git -C "$REPO" rev-parse HEAD)
STAMP=$(date -u +%Y-%m-%dT%H-%M-%SZ)
export CODE_SHA STAMP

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
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv 2>&1 \
  | tee "$OUT/issue-76-$STAMP-00-nvidia-smi-compute-apps.log"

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
    crates/claymore-cuda/kernels/claymore_math.cuh \
    crates/claymore-cuda/kernels/clover_manifest.sha256 \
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
