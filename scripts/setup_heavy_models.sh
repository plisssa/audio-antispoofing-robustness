#!/usr/bin/env bash
set -uo pipefail

cd "$HOME/adfd-robustness"
module purge
PYTORCH_ENV="${PYTORCH_ENV:-/opt/software/python/envs/pytorch2_4}"
[ -x "$PYTORCH_ENV/bin/python" ] || { echo "base python env missing: $PYTORCH_ENV" >&2; exit 1; }
export PATH="$PYTORCH_ENV/bin:$PATH"
source .venv/bin/activate
mkdir -p third_party

warn() { echo "WARN: $*"; }

echo "=== пакеты: transformers для XLS-R, gdown для загрузки с Google Drive ==="
pip install -q "transformers>=4.30,<5" safetensors huggingface_hub gdown || warn "pip deps failed"

echo "=== конфигурация XLS-R 300M: на вычислительных узлах нет интернета ==="
python - <<'PY' || warn "HF snapshot failed"
from huggingface_hub import snapshot_download
p = snapshot_download("facebook/wav2vec2-xls-r-300m", allow_patterns=["config.json", "preprocessor_config.json"])
print("cached:", p)
PY

echo "=== RawNet2 ==="
[ -f third_party/rawnet2/pre_trained_DF_RawNet2.pth ] && echo "  checkpoint present" || warn "rawnet2 checkpoint отсутствует"

echo "=== Nes2Net (WavLM, обучена на пении) ==="
[ -f third_party/Nes2Net/WavLM_Nes2Net_X.pth ] && echo "  checkpoint present" || warn "nes2net checkpoint отсутствует"

echo "=== SSL-AASIST ==="
[ -d third_party/SSL_Anti-spoofing ] || git clone --depth 1 https://github.com/TakHemlata/SSL_Anti-spoofing third_party/SSL_Anti-spoofing || warn "clone SSL_Anti-spoofing failed"
if [ ! -f third_party/SSL_Anti-spoofing/Best_SSL_model_LA.pth ]; then
    echo "  загрузка LA_model.pth с Google Drive"
    gdown --folder --remaining-ok -O third_party/SSL_Anti-spoofing/_gdl "${SSL_AASIST_GDRIVE_FOLDER:-https://drive.google.com/drive/folders/1c4ywztEVlYVijfwbGLl9OEa1SNtFKppB}" 2>/dev/null || warn "gdown folder failed"
    src=$(find third_party/SSL_Anti-spoofing/_gdl -name 'LA_model.pth' 2>/dev/null | head -1)
    if [ -n "${src:-}" ]; then cp "$src" third_party/SSL_Anti-spoofing/Best_SSL_model_LA.pth; echo "  ok"; else echo "  не загружено: сохраните LA_model.pth как third_party/SSL_Anti-spoofing/Best_SSL_model_LA.pth"; fi
fi

echo "=== XLSR-Mamba ==="
[ -d third_party/XLSR-Mamba ] || git clone --depth 1 https://github.com/swagshaw/XLSR-Mamba third_party/XLSR-Mamba || warn "clone XLSR-Mamba failed"
[ -f third_party/XLSR-Mamba/xlsr_mamba_LA.pth ] && echo "  checkpoint present" || warn "xlsr_mamba checkpoint отсутствует"
if python -c "import mamba_ssm" 2>/dev/null; then
    echo "  mamba-ssm установлен"
else
    echo "  mamba-ssm не установлен: клонируйте state-spaces/mamba и Dao-AILab/causal-conv1d в third_party, затем sbatch scripts/build_mamba.sh"
fi

echo "проверка модели: sbatch scripts/slurm_gpu.sh verify-model --detector rawnet2 --manifest data/reference/native.csv"
