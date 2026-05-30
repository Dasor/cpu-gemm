#!/bin/bash
# Benchmark script for GEMM implementations
# Usage: ./benchmark_all.sh [output_csv_file]

set -e

# Configuration
OUTPUT_CSV="${1:-gemm_benchmark_results.csv}"
ITERATIONS=30
WARMUP=5
NUM_THREADS_HIGH_LATENCY=20
NUM_THREADS_LOW_LATENCY=10

# Matrix sizes to test (M x N with K)
# These are square matrices of various sizes
MATRIX_SIZES=(4096)

# Tile sizes for implementations that support them (for 2000x2000 matrices)
# Using optimized values from the code
TILE_M=32 ## Small to fit a part of A in L1 cache
TILE_N=1024 ## Big to fit B into L2/L3 cache
TILE_K=256 ## Medium to balance between A and B in cache

# Default alpha and beta
ALPHA=1.0
BETA=0.0

# Create CSV header
echo "Implementation,M,N,K,alpha,beta,tile_M,tile_N,tile_K,iters,warmup,threads,Time_seconds,Gflops" > "$OUTPUT_CSV"

# Function to build flag-based arguments
build_args() {
    local impl_name="$1"
    local M="$2"
    local N="$3"
    local K="$4"
    local alpha="$5"
    local beta="$6"
    local tile_M="$7"
    local tile_N="$8"
    local tile_K="$9"
    local iters="${10}"
    local warmup="${11}"
    local threads="${12}"

    local args=""

    case "$impl_name" in
        Basico|OpenBLAS)
            # Basico and OpenBLAS: -M -N -K -a -b -i -w -t
            args="-M $M -N $N -K $K -a $alpha -b $beta -i $iters -w $warmup -t $threads"
            ;;
        *)
            # Others (Tilling, TransB, Instrinsics, Unrolling, Unrollingv2) need tiling
            args="-M $M -N $N -K $K -a $alpha -b $beta -m $tile_M -n $tile_N -k $tile_K -i $iters -w $warmup -t $threads"
            ;;
    esac

    echo "$args"
}

# Function to run a benchmark and parse output
run_benchmark() {
    local executable="$1"
    local impl_name="$2"
    local M="$3"
    local N="$4"
    local K="$5"
    local tile_M="$6"
    local tile_N="$7"
    local tile_K="$8"
    local threads="$9"

    # Build command line arguments using flags
    local args=$(build_args "$impl_name" "$M" "$N" "$K" "$ALPHA" "$BETA" "$tile_M" "$tile_N" "$tile_K" "$ITERATIONS" "$WARMUP" "$threads")

    # Run the benchmark
    local output
    output=$("$executable" $args 2>&1)

    # Parse time and Gflops from output
    # Expected format: "Tiempo: X segundos, Gflops: Y"
    local time_val=$(echo "$output" | grep "Tiempo:" | head -1 | sed -n 's/.*Tiempo: \([0-9.]*\).*/\1/p')
    local gflops_val=$(echo "$output" | grep "Gflops:" | head -1 | sed -n 's/.*Gflops: \([0-9.]*\).*/\1/p')

    # If we got values, write to CSV
    if [[ -n "$time_val" && -n "$gflops_val" ]]; then
        case "$impl_name" in
            Basico|OpenBLAS)
                # No tile sizes for these implementations
                echo "$impl_name,$M,$N,$K,$ALPHA,$BETA,,,$ITERATIONS,$WARMUP,$threads,$time_val,$gflops_val" >> "$OUTPUT_CSV"
                ;;
            *)
                echo "$impl_name,$M,$N,$K,$ALPHA,$BETA,$tile_M,$tile_N,$tile_K,$ITERATIONS,$WARMUP,$threads,$time_val,$gflops_val" >> "$OUTPUT_CSV"
                ;;
        esac
        echo "  ✓ $impl_name ($M x $N x $K): ${time_val}s, ${gflops_val} Gflops"
    else
        echo "  ✗ $impl_name ($M x $N x $K): Failed to parse output" >&2
        echo "    Output: $output" >&2
    fi
}

echo "Starting GEMM benchmark..."
echo "Output will be saved to: $OUTPUT_CSV"
echo ""

# Check if all executables exist, build if needed
if [[ ! -f "Basico" || ! -f "Instrinsics" || ! -f "Tilling" || ! -f "TransB" || ! -f "Unrolling" || ! -f "Unrollingv2" || ! -f "blas_bench" ]]; then
    echo "Building executables..."
    make -j$(nproc)
    echo ""
fi

# Test all implementations with different matrix sizes
for SIZE in "${MATRIX_SIZES[@]}"; do
    echo "Testing matrix size: ${SIZE} x ${SIZE} x ${SIZE}"

    # Basico (simple OpenMP)
    run_benchmark "./Basico" "Basico" "$SIZE" "$SIZE" "$SIZE" "" "" "" "$NUM_THREADS_HIGH_LATENCY"
    sleep 10

    # Tilling
    run_benchmark "./Tilling" "Tilling" "$SIZE" "$SIZE" "$SIZE" "$TILE_M" "$TILE_N" "$TILE_K" "$NUM_THREADS_HIGH_LATENCY"

    sleep 10
    # Instrinsics
    run_benchmark "./Instrinsics" "Instrinsics" "$SIZE" "$SIZE" "$SIZE" "$TILE_M" "$TILE_N" "$TILE_K" "$NUM_THREADS_HIGH_LATENCY"
    sleep 10

    # Unrolling
    run_benchmark "./Unrolling" "Unrolling" "$SIZE" "$SIZE" "$SIZE" "$TILE_M" "$TILE_N" "$TILE_K" "$NUM_THREADS_LOW_LATENCY"
    sleep 10

    # Unrollingv2
    run_benchmark "./Unrollingv2" "Unrollingv2" "$SIZE" "$SIZE" "$SIZE" "$TILE_M" "$TILE_N" "$TILE_K" "$NUM_THREADS_LOW_LATENCY"
    sleep 10

    # Packed
    run_benchmark "./Packing" "Packing" "$SIZE" "$SIZE" "$SIZE" "$TILE_M" "$TILE_N" "$TILE_K" "$NUM_THREADS_LOW_LATENCY"
    sleep 10

    run_benchmark "./Packingv2" "Packingv2" "$SIZE" "$SIZE" "$SIZE" "$TILE_M" "$TILE_N" "$TILE_K" "$NUM_THREADS_LOW_LATENCY"
    sleep 10

    run_benchmark "./Aligment" "Aligment" "$SIZE" "$SIZE" "$SIZE" "$TILE_M" "$TILE_N" "$TILE_K" "$NUM_THREADS_LOW_LATENCY"
    sleep 10

    # OpenBLAS (reference)
    run_benchmark "./blas_bench" "OpenBLAS" "$SIZE" "$SIZE" "$SIZE" "" "" "" "$NUM_THREADS_LOW_LATENCY"
    sleep 10

    echo ""
done

echo "Benchmark complete!"
echo "Results saved to: $OUTPUT_CSV"
echo ""
echo "To analyze the results, you can use:"
echo "  cat $OUTPUT_CSV | column -t -s,"
echo "  Or import into Excel/LibreOffice/Python pandas"
