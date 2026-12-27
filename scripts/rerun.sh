#!/usr/bin/env bash
set -euo pipefail

cd "${ADFD_ROOT:-$HOME/adfd-robustness}"

FIX=configs/pipeline_aasist3_fix.yaml
G711=configs/pipeline_g711.yaml
OUT=results_rerun
AFTER_GATE="victims_a victims_b fine sweep_b defence clean matrix sweep_a"

config_of() {
    if [ "$1" = g711 ]; then echo "$G711"; else echo "$FIX"; fi
}

hours_of() {
    case "$1" in
        gate) echo 2 ;;
        g711|sweep_a) echo 12 ;;
        clean|matrix) echo 18 ;;
        fine|defence|sweep_b) echo 20 ;;
        *) echo 24 ;;
    esac
}

stages_of() {
    case "$1" in
        gate) echo gate_asv19 ;;
        clean) echo clean_asv19 clean_itw clean_asv21 clean_asv5 align_asv19 align_itw align_asv21 attack_strength_asv19 ;;
        sweep_a) echo sweep_asv19 sweep_codec_asv19 sweep_laundering_asv19 sweep_shortcut_asv19 sweep_noise_fine_asv19 ;;
        sweep_b) echo sweep_itw sweep_asv21 sweep_codec_itw sweep_codec_asv21 sweep_laundering_itw sweep_shortcut_itw sweep_real_itw ;;
        matrix) echo attack_matrix_asv19 ;;
        fine) echo attack_fine_asv19 ;;
        defence) echo attack_defence_asv19 ;;
        victims_a) echo victim_xlsr_mamba_asv19 victim_nes2net_v2_asv19 victim_nes2net_asv19 victim_xlsr_linear_asv19 victim_wavlm_linear_asv19 ;;
        victims_b)
            echo victim_ssl_aasist_asv19 victim_spectra_asv19 victim_aasist_asv19 victim_rawnet2_asv19 \
                seed_xlsr_linear seed_xlsr_linear_s2 seed_xlsr_linear_s3 seed_xlsr_linear_s4 \
                seed_wavlm_linear seed_wavlm_linear_s2 seed_wavlm_linear_s3 seed_wavlm_linear_s4
            ;;
        g711) echo g711_asv19 g711_itw g711_asv21 ;;
        *) echo "unknown job: $1" >&2; return 1 ;;
    esac
}

base_of() {
    awk '$1 == "runs:" {print $2}' "$(config_of "$1")"
}

unfinished() {
    local base stage
    base=$(base_of "$1")
    for stage in $(stages_of "$1"); do
        [ -e "$base/pipeline/$stage.done" ] || echo "$stage"
    done
}

plan() {
    local job
    for job in g711 gate $AFTER_GATE; do
        echo "$job $(hours_of "$job") $(config_of "$job") $(stages_of "$job")"
    done
}

check() {
    local path missing=0 hub="${HF_HOME:-$HOME/.cache/huggingface}/hub"
    for path in $(grep -oh 'manifest: [^,}]*' "$FIX" "$G711" | awk '{print $2}' | sort -u) \
                $(awk '$1 == "checkpoint:" || $1 == "repo_path:" {print $2}' configs/models.yaml | grep -v asvspoof5 | sort -u) \
                $(awk '$1 == "corpus:" || $1 == "rir_dir:" {print $2}' configs/distortions_full.yaml | sort -u) \
                "$hub"/models--MTUCI--AASIST3/snapshots/*/*model* \
                "$hub"/models--facebook--wav2vec2-xls-r-300m/snapshots/*/*model* \
                "$hub"/models--microsoft--wavlm-large/snapshots/*/*model* \
                "$HOME"/.cache/torch/hub/checkpoints/encodec_24khz-*.th; do
        [ -e "$path" ] || { echo "missing: $path"; missing=1; }
    done
    return "$missing"
}

queued() {
    squeue -h -u "$USER" -n "rr-$1" -o %i | head -1
}

send() {
    local job="$1"
    shift
    sbatch --parsable --job-name="rr-$job" --time="$(hours_of "$job"):00:00" "$@" \
        scripts/slurm_pipeline.sh "$(config_of "$job")" --only $(stages_of "$job")
}

submit() {
    local job id after=""
    check || { echo "nothing submitted"; return 1; }
    mkdir -p runs "$OUT"
    if [ ! -e "$OUT/encoders.csv" ] && [ -z "$(queued encoders)" ]; then
        id=$(sbatch --parsable --job-name=rr-encoders scripts/slurm_cpu.sh analysis/compare_encoders.py --out "$OUT/encoders.csv")
        echo "encoders $id"
    fi
    for job in g711 gate $AFTER_GATE; do
        if [ -z "$(unfinished "$job")" ]; then
            echo "$job: finished"
            continue
        fi
        id=$(queued "$job")
        if [ -n "$id" ]; then
            echo "$job $id: already in the queue"
        else
            id=$(send "$job" $after)
            echo "$job $id"
        fi
        [ "$job" != gate ] || after="--dependency=afterok:${id%%;*} --kill-on-invalid-dep=yes"
    done
}

status() {
    local job total left
    date '+%d.%m %H:%M'
    squeue -u "$USER" -o "%.10i %.12j %.10T %.11M %.11l %R"
    for job in g711 gate $AFTER_GATE; do
        total=$(stages_of "$job" | wc -w)
        left=$(unfinished "$job" | wc -w)
        printf '%-10s %d/%d\n' "$job" "$((total - left))" "$total"
    done
    grep -h 'sanity expected_eer\|^  eer:' runs/slurm-rr-gate-*.log 2>/dev/null | tail -2 || true
    grep -h '\[pipeline\] skipped\|\[pipeline\] failed' runs/slurm-rr-*.log 2>/dev/null | sort -u || true
}

collect() {
    mkdir -p "$OUT"
    .venv/bin/python analysis/collect_wave2.py --root . --out "$OUT"
    tar czf "$OUT/logs.tgz" $(find runs_aasist3fix runs_g711 -name meta.json -o -name '*.done') runs/slurm-rr-*
    ls -l "$OUT"
}

case "${1:-}" in
    plan|check|submit|status|collect) "$1" ;;
    *) echo "usage: rerun.sh plan|check|submit|status|collect" >&2; exit 2 ;;
esac
