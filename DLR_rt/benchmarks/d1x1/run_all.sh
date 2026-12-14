#!/usr/bin/env bash
# Rerun all 1x1d benchmarks of the thesis, one after the other.
#
#   DLR_rt/benchmarks/d1x1/run_all.sh                    everything (several hours)
#   DLR_rt/benchmarks/d1x1/run_all.sh scaling balancing  only these groups
#   DLR_rt/benchmarks/d1x1/run_all.sh -n                 only print the commands
#   nohup DLR_rt/benchmarks/d1x1/run_all.sh > run_all.out 2>&1 &   (survives logout)
#
# Groups: serial correctness scaling balancing presentation
#
# Before the first run, the old results are moved (not deleted, plots/ and data/ are
# not in git) to plots/archive/<date>/ and data/benchmarks/archive/<date>/.
# The .npy/.pkl files for replot_presentation stay in data/benchmarks/.
# Every benchmark writes its output to data/benchmarks/logs/<name>.log. A failing
# benchmark does not stop the others, the summary at the end lists it.
#
# Clean timings: nothing else running on the machine, the MPI ranks are bound to
# cores 0..15, the serial runs are pinned to core $SERIAL_CORE.

set -u

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
ENV_BIN="${ENV_BIN:-$HOME/.conda/envs/domain/bin}"
PY="$ENV_BIN/python"
MPIRUN="$ENV_BIN/mpirun --bind-to core --map-by core"
NP="${NP:-16}"                  # max MPI processes
SERIAL_CORE="${SERIAL_CORE:-20}"
STAMP="$(date +%Y-%m-%d_%H%M)"
LOGS="$ROOT/data/benchmarks/logs"
B="DLR_rt.benchmarks.d1x1"
STD="--Nx 2048 --Nmu 128 --tol 1e-7 --repeat 3"   # the standard setup of the thesis

DRY=0
SELECTED=()
for arg in "$@"; do
    case "$arg" in
        -n|--dry-run) DRY=1 ;;
        serial|correctness|scaling|balancing|presentation) SELECTED+=("$arg") ;;
        *) echo "Unknown argument: $arg"; exit 1 ;;
    esac
done
[ ${#SELECTED[@]} -eq 0 ] && SELECTED=(serial correctness scaling balancing presentation)

FAILED=()
T_START=$(date +%s)

HPC="$PY -m $B.hpc"
P_LIST="1 2 4 8 16"             # p of the strong / weak series, <= NP

# series <name> <experiment> "<p list>" <args...>: one launch per p, then merge
series() {
    local name="$1" experiment="$2" procs="$3"; shift 3
    for p in $procs; do
        run "${name}_p$p" $MPIRUN -n "$p" $HPC "$experiment" "$@"
    done
    run "${name}_merge" $HPC merge "$experiment" "$@"
}

# balance <name> "<p list>" "<strategies>" <args...>: one launch per strategy and
# p, then merge
balance() {
    local name="$1" procs="$2" strategies="$3"; shift 3
    for strategy in $strategies; do
        for p in $procs; do
            run "balance_${name}_${strategy}_p$p" $MPIRUN -n "$p" $HPC balance \
                --strategy "$strategy" "$@"
        done
    done
    run "balance_${name}_merge" $HPC merge balance "$@"
}

# run <name> <command...>: log to $LOGS/<name>.log, continue on failure
run() {
    local name="$1"; shift
    echo "[$(date +%H:%M:%S)] $name: $*"
    [ "$DRY" -eq 1 ] && return
    local t0=$(date +%s)
    if (cd "$ROOT" && "$@") > "$LOGS/$name.log" 2>&1; then
        echo "           done in $(( ($(date +%s) - t0) / 60 )) min"
    else
        echo "           FAILED after $(( ($(date +%s) - t0) / 60 )) min, see $LOGS/$name.log"
        FAILED+=("$name")
    fi
}

### Checks before anything is changed
if [ "$DRY" -eq 0 ]; then
    # python -m DLR_rt.benchmarks..., the old benchmark scripts or a running mpirun
    BUSY='-m DLR_rt\.benchmarks|benchmark_mpi_scaling|prterun|mpirun'
    if pgrep -f -- "$BUSY" | grep -vx "$$" > /dev/null; then
        echo "Another benchmark is running, stop it first:"
        pgrep -af -- "$BUSY" | grep -v "^$$ "
        exit 1
    fi
    load=$(cut -d' ' -f1 /proc/loadavg)
    echo "Load average: $load (should be well below 1 for clean timings)"
    if [ -n "$(cd "$ROOT" && git status --porcelain --untracked-files=no)" ]; then
        echo "WARNING: uncommitted changes, the records will show git_dirty = true"
    fi

    ### Archive the old results
    mkdir -p "$ROOT/plots/archive/$STAMP" "$ROOT/data/benchmarks/archive/$STAMP" "$LOGS"
    find "$ROOT/plots" -mindepth 1 -maxdepth 1 ! -name archive ! -name .gitkeep \
        -exec mv -t "$ROOT/plots/archive/$STAMP" {} +
    find "$ROOT/data/benchmarks" -maxdepth 1 -name "*.json" \
        -exec mv -t "$ROOT/data/benchmarks/archive/$STAMP" {} +
    find "$LOGS" -maxdepth 1 -name "*.log" \
        -exec mv -t "$ROOT/data/benchmarks/archive/$STAMP" {} +
    echo "Old plots    -> plots/archive/$STAMP"
    echo "Old results  -> data/benchmarks/archive/$STAMP"
fi
echo "Groups: ${SELECTED[*]}"
echo

for group in "${SELECTED[@]}"; do
    case "$group" in

    serial)
        for e in nx nmu tol domains memory; do
            run "serial_$e" taskset -c "$SERIAL_CORE" $PY -m $B.serial $e
        done
        run serial_combined $PY -m $B.serial plot combined
        ;;

    correctness)
        run correctness $MPIRUN -n 8 $PY -m $B.correctness
        run correctness_compare $MPIRUN -n 4 $PY -m $B.correctness compare 8
        ;;

    scaling)
        # Strong scaling, 16 subdomains, every inflow, plus 1 domain on 1 process
        for inflow in tanh beam pulse two_beam sharp_beam; do
            K="$STD --t_f 1.0 --inflow $inflow --n_domains 16"
            run "single_${inflow}_Nx2048" $MPIRUN -n 1 $HPC single $K
            series "strong_${inflow}_Nx2048" strong "$P_LIST" $K
        done
        run inflows_Nx2048 $HPC merge inflows $STD --t_f 1.0 --n_domains 16
        # Larger and smaller problem, fewer subdomains
        series strong_tanh_Nx4096 strong "$P_LIST" \
            --Nx 4096 --Nmu 128 --tol 1e-7 --repeat 3 --t_f 0.5 --inflow tanh --n_domains 16
        series strong_tanh_Nx128 strong "$P_LIST" \
            --Nx 128 --Nmu 128 --tol 1e-7 --repeat 3 --t_f 1.0 --inflow tanh --n_domains 16
        series strong_tanh_Nx2048_n8 strong "1 2 4 8" $STD --t_f 0.5 --inflow tanh --n_domains 8
        # Weak scaling, 512 grid points and 1 subdomain per process
        series weak_tanh_Nx512 weak "$P_LIST" \
            --Nx 512 --Nmu 128 --tol 1e-7 --repeat 3 --t_f 0.5 --inflow tanh --n_domains 1
        # More subdomains per process, 8 processes
        for n in 8 16 32 64; do
            run "domains_tanh_Nx2048_n$n" $MPIRUN -n 8 $HPC domains $STD --t_f 0.5 \
                --inflow tanh --n_domains $n
        done
        run domains_tanh_Nx2048_merge $HPC merge domains $STD --t_f 0.5 --inflow tanh \
            --n_domains 8
        # Smaller subdomains at the boundaries or in the middle, 1 per process
        for inflow in tanh beam; do
            t_f=$([ $inflow = tanh ] && echo 0.5 || echo 1.0)
            for layout in even boundary middle; do
                run "asymmetric_${inflow}_$layout" $MPIRUN -n 8 $HPC asymmetric $STD \
                    --t_f $t_f --inflow $inflow --n_domains 8 --layout $layout
            done
            run "asymmetric_${inflow}_merge" $HPC merge asymmetric $STD --t_f $t_f \
                --inflow $inflow --n_domains 8
        done
        ;;

    balancing)
        # Dynamic reassignment vs. static: tol 1e-8 for higher ranks, t_f 1.5 while
        # the structure moves, 2 resp. 4 subdomains per process at p = 16
        R="--Nx 2048 --Nmu 64 --tol 1e-8 --repeat 3 --t_f 1.5"
        for e in 25 100; do
            balance "reassign_tanh_Nx2048_n32_e$e" "8 16" "static reassign" $R \
                --inflow tanh --n_domains 32 --every $e --suffix "_tf15_tol8_e$e"
            balance "reassign_beam_Nx2048_n64_e$e" "8 16" "static reassign" $R \
                --inflow beam --n_domains 64 --every $e --eps 0.10 \
                --suffix "_tf15_tol8_e$e"
        done
        # All strategies: few large subdomains with high ranks (mfp 5)
        balance all_tanh_Nx2048_n8_mfp5 "2 4 8" "static reassign split shift" \
            --Nx 2048 --Nmu 128 --tol 1e-7 --t_f 5 --inflow tanh --n_domains 8 \
            --mfp 5 --every 50
        ;;

    presentation)
        run replot_presentation $PY -m DLR_rt.examples.d1x1.replot_presentation
        ;;
    esac
done

echo
echo "Total: $(( ($(date +%s) - T_START) / 60 )) min"
if [ ${#FAILED[@]} -gt 0 ]; then
    echo "FAILED: ${FAILED[*]}"
    exit 1
fi
if [ "$DRY" -eq 0 ]; then
    echo "All benchmarks finished, results in data/benchmarks/, plots in plots/"
fi
