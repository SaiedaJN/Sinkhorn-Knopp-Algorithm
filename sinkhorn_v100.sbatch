#!/bin/bash -l 
#SBATCH --job-name=sinkhorn
#SBATCH --partition=gpu-v100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --gpus=1
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=sinkhorn-%j.out
#SBATCH --error=sinkhorn-%j.out
#SBATCH --chdir=/home/3686/cpeg667


SIZES="512 1024 2048 4096"
REPEATS=3
PROFILE_SIZE=2048
DO_PROFILE=1
THREAD_SWEEP="1 2 4 8 12 16 24"

NTHREADS=${SLURM_CPUS_PER_TASK:-24}
JOB=${SLURM_JOB_ID:-local}
WORKDIR=/home/3686/cpeg667
cd "$WORKDIR" || { echo "Cannot cd to $WORKDIR"; exit 1; }

mkdir -p bin matrices results/raw_${JOB} profiles/${JOB}
CSV=results/results_${JOB}.csv


vpkg_require nvidia-hpc-sdk/2023.237:nompi
vpkg_require gcc 2>/dev/null || true

# OpenMP CPU settings: one thread per core, keep threads close together
export OMP_NUM_THREADS=${NTHREADS}
export OMP_PROC_BIND=close
export OMP_PLACES=cores
 
# OpenACC multicore: number of CPU cores to use
export ACC_NUM_CORES=${NTHREADS}



# ==========================================================================
# PART 0 - print the hardware we got
# ==========================================================================
echo "=================================================================="
echo " Job ${JOB} on $(hostname)   $(date)"
echo "=================================================================="
echo "--- CPU ---"
lscpu | grep -E "Model name|^Socket|Core\(s\) per socket|Thread\(s\) per core|^CPU\(s\)|NUMA node\(s\)|L3 cache"
echo "Cores given to this job: ${NTHREADS}"
echo
echo "--- GPU ---"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv
nvidia-smi --query-gpu=compute_cap --format=csv 2>/dev/null || true
echo
echo "--- nvaccelinfo (short) ---"
nvaccelinfo 2>/dev/null | grep -E "Device Name|Device Revision|Global Memory Size|Number of Multiprocessors|Clock Rate|Default Target" | head -8
echo
echo "--- Compiler ---"
nvc --version | head -2
echo



# ==========================================================================
# PART 1 - build everything
#   -Minfo=... prints the compiler's parallelization report into the
#   build_*.log files (nice to show in the presentation).
#   -gpu=cc70 builds GPU code for the V100 (compute capability 7.0).
# ==========================================================================
echo "=================== PART 1: build ==================="
set -e
gcc -O2 -o bin/make_matrix make_matrix.c

nvc -O3 -o bin/serial  sin_knopp.c -lm
nvc -O3 -mp -Minfo=mp -o bin/omp_cpu omp_sin_knoop.c -lm         2> results/build_omp_cpu.log
nvc -O3 -mp=gpu -gpu=cc70 -Minfo=mp,accel -o bin/omp_gpu gpu_omp_sin_knoop.c -lm 2> results/build_omp_gpu.log
nvc -O3 -acc=multicore -Minfo=accel -o bin/acc_cpu acc_sin_knoop.c -lm  2> results/build_acc_cpu.log
nvc -O3 -acc=gpu -gpu=cc70 -Minfo=accel -o bin/acc_gpu acc_sin_knoop.c -lm 2> results/build_acc_gpu.log
set +e
ls -l bin
echo

# make the test matrices (only if they are not there yet)
for N in ${SIZES}; do
    F=matrices/matrix_${N}.txt
    [ -s "$F" ] || ./bin/make_matrix "$N" "$N" > "$F"
done
ls -lh matrices
echo



# ==========================================================================
# PART 2 - timing runs
# ==========================================================================
echo "=================== PART 2: timing runs ==================="
echo "version,size,threads,run,iterations,algo_time_s,ms_per_iter,copy_in_s,copy_out_s,row_err,col_err" > "$CSV"

run_one () {   # $1 = version name, $2 = size, $3 = run number
    local V=$1 N=$2 R=$3
    local OUT=results/raw_${JOB}/${V}_${N}_run${R}.txt
    local TH=${NTHREADS}
    [ "$V" = "serial" ] && TH=1

    ./bin/${V} < matrices/matrix_${N}.txt > "$OUT" 2>&1

    # pull the numbers out of the program output
    local IT=$(grep -m1 "Result after" "$OUT" | awk '{print $3}')
    local T=$(grep -m1 "^Time" "$OUT" | awk '{print $2}')
    local MS=$(grep -m1 "^Time" "$OUT" | sed 's/.*(\([0-9.]*\) ms.*/\1/')
    local CI=$(grep -m1 "Copy to GPU" "$OUT" | awk '{print $4}')
    local CO=$(grep -m1 "Copy back"   "$OUT" | awk '{print $5}')
    local RE=$(grep -m1 "Largest row"    "$OUT" | awk '{print $NF}')
    local CE=$(grep -m1 "Largest column" "$OUT" | awk '{print $NF}')
    echo "${V},${N},${TH},${R},${IT},${T},${MS},${CI:-0},${CO:-0},${RE},${CE}" >> "$CSV"
    printf "%-8s %5d  run %d  iters=%-4s time=%-8s s  (%s ms/iter)  %s\n" \
           "$V" "$N" "$R" "$IT" "$T" "$MS" "$(grep -m1 'running on' "$OUT" | sed 's/.*running on //')"
}

for N in ${SIZES}; do
    for V in serial omp_cpu acc_cpu omp_gpu acc_gpu; do
        for R in $(seq 1 ${REPEATS}); do
            run_one "$V" "$N" "$R"
        done
    done
    echo
done

echo "--- results table: ${CSV} ---"
column -s, -t "$CSV" 2>/dev/null || cat "$CSV"
echo

[ "${DO_PROFILE}" = "1" ] || { echo "Profiling skipped."; exit 0; }




# ==========================================================================
# PART 3 - profiling samples for the presentation
# ==========================================================================
echo "=================== PART 3: profiling ==================="
P=profiles/${JOB}
M=matrices/matrix_${PROFILE_SIZE}.txt

# find the Nsight tools that ship with the NVIDIA HPC SDK
NVC_DIR=$(dirname "$(readlink -f "$(command -v nvc)")")
NSYS=$(command -v nsys || ls "${NVC_DIR}"/../../profilers/Nsight_Systems/bin/nsys 2>/dev/null | head -1)
NCU=$(command -v ncu   || ls "${NVC_DIR}"/../../profilers/Nsight_Compute/ncu     2>/dev/null | head -1)
echo "nsys: ${NSYS:-not found}"
echo "ncu : ${NCU:-not found}"
echo

# ---- 3a. OpenACC built-in profiler (simplest; per-kernel times) ----------
# NVCOMPILER_ACC_TIME=1 prints a table of time spent in each OpenACC
# region and each data transfer when the program ends.
echo "--- 3a. OpenACC runtime profile (NVCOMPILER_ACC_TIME=1), ${PROFILE_SIZE}x${PROFILE_SIZE} ---"
NVCOMPILER_ACC_TIME=1 ./bin/acc_gpu < "$M" > ${P}/acc_gpu_acc_time.txt 2>&1
cat ${P}/acc_gpu_acc_time.txt | grep -v "^Enter"
echo

# ---- 3b. Nsight Systems: timeline + kernel / memcpy summary --------------
# Produces .nsys-rep files: copy them to your laptop and open with the
# free Nsight Systems GUI to get a timeline screenshot for the slides.
if [ -n "$NSYS" ]; then
    for V in acc_gpu omp_gpu; do
        echo "--- 3b. Nsight Systems: ${V}, ${PROFILE_SIZE}x${PROFILE_SIZE} ---"
        "$NSYS" profile --force-overwrite=true --trace=cuda,openacc,openmp,osrt \
                --stats=true -o ${P}/nsys_${V}_${PROFILE_SIZE} \
                ./bin/${V} < "$M" > ${P}/nsys_${V}_${PROFILE_SIZE}.txt 2>&1
        # show only the GPU kernel and memory-copy summaries in the log
        sed -n '/cuda_gpu_kern_sum/,/cuda_gpu_mem_size_sum/p' ${P}/nsys_${V}_${PROFILE_SIZE}.txt | head -40
        echo
    done
    # same tool on the OpenMP CPU version: shows OpenMP regions on a timeline
    echo "--- 3b. Nsight Systems: omp_cpu, ${PROFILE_SIZE}x${PROFILE_SIZE} ---"
    "$NSYS" profile --force-overwrite=true --trace=openmp,osrt --sample=cpu \
            --stats=true -o ${P}/nsys_omp_cpu_${PROFILE_SIZE} \
            ./bin/omp_cpu < "$M" > ${P}/nsys_omp_cpu_${PROFILE_SIZE}.txt 2>&1 \
        || echo "(CPU sampling not allowed on this node - see ${P}/nsys_omp_cpu_${PROFILE_SIZE}.txt)"
    echo
fi

# ---- 3c. Nsight Compute: detailed metrics for a few GPU kernels ----------
# Shows achieved memory bandwidth, occupancy, % of peak ("Speed of Light").
# Only the first 6 kernel launches are profiled (ncu is slow).
# If you see ERR_NVGPUCTRPERM, the admins have blocked GPU counters for
# normal users - ask UD IT (hpc-ask@udel.edu) or skip this part.
if [ -n "$NCU" ]; then
    for V in acc_gpu omp_gpu; do
        echo "--- 3c. Nsight Compute: ${V}, ${PROFILE_SIZE}x${PROFILE_SIZE} (first 6 kernels) ---"
        "$NCU" --set basic --launch-count 6 -f -o ${P}/ncu_${V}_${PROFILE_SIZE} \
               ./bin/${V} < "$M" > ${P}/ncu_${V}_${PROFILE_SIZE}.txt 2>&1
        "$NCU" --import ${P}/ncu_${V}_${PROFILE_SIZE}.ncu-rep --page details \
               --section SpeedOfLight 2>/dev/null \
            | grep -E "^  [a-z_A-Z].*\(|Memory Throughput|DRAM Throughput|Duration|Compute \(SM\)" | head -40
        echo
    done
fi

# ---- 3d. gprof on the serial code: where does the time go? ----------------
echo "--- 3d. gprof flat profile: serial, 4096x4096 ---"
gcc -O2 -pg -fno-inline -o bin/serial_pg sin_knopp.c -lm
( cd ${P} && ../../bin/serial_pg < ../../matrices/matrix_4096.txt > serial_pg_run.txt 2>&1 )
gprof -b -p bin/serial_pg ${P}/gmon.out > ${P}/gprof_serial_4096.txt 2>&1
head -15 ${P}/gprof_serial_4096.txt
echo

# ---- 3e. OpenMP CPU thread scaling (speedup curve) ------------------------
echo "--- 3e. OpenMP CPU thread scaling, 4096x4096 ---"
SCALE=results/omp_thread_scaling_${JOB}.csv
echo "threads,algo_time_s,ms_per_iter" > "$SCALE"
for T in ${THREAD_SWEEP}; do
    OUT=$(OMP_NUM_THREADS=$T ./bin/omp_cpu < matrices/matrix_4096.txt)
    TT=$(echo "$OUT" | grep -m1 "^Time" | awk '{print $2}')
    MS=$(echo "$OUT" | grep -m1 "^Time" | sed 's/.*(\([0-9.]*\) ms.*/\1/')
    echo "${T},${TT},${MS}" >> "$SCALE"
done
column -s, -t "$SCALE" 2>/dev/null || cat "$SCALE"
echo

echo "=================================================================="
echo " Done: $(date)"
echo " Results : ${CSV}"
echo " Profiles: ${P}/   (*.nsys-rep -> Nsight Systems GUI,"
echo "                   *.ncu-rep  -> Nsight Compute GUI)"
echo "=================================================================="

