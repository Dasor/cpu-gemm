// Simple benchmark for OpenBLAS cblas_sgemm

#include <stdio.h>
#include <stdlib.h>
#include <omp.h>
#include <cblas.h>
#include <unistd.h>  // for getopt

void initializealea(float *m, int t) {
    for (int i = 0; i < t; i++) m[i] = (float)rand() / RAND_MAX;
}

int main(int argc, char *argv[]) {
    // Default parameters
    int M = 2000, N = 2000, K = 2000;
    int iters = 10, warmup = 2;
    float alpha = 1.0f, beta = 0.0f;
    int num_threads = omp_get_max_threads();
    
    // Parse command line arguments using getopt
    int opt;
    while ((opt = getopt(argc, argv, "M:N:K:a:b:i:w:t:")) != -1)
    {
        switch (opt)
        {
        case 'M':
            M = atoi(optarg);
            break;
        case 'N':
            N = atoi(optarg);
            break;
        case 'K':
            K = atoi(optarg);
            break;
        case 'a':
            alpha = atof(optarg);
            break;
        case 'b':
            beta = atof(optarg);
            break;
        case 'i':
            iters = atoi(optarg);
            break;
        case 'w':
            warmup = atoi(optarg);
            break;
        case 't':
            num_threads = atoi(optarg);
            break;
        default:
            fprintf(stderr, "Usage: %s [-M size] [-N size] [-K size] [-a alpha] [-b beta] [-i iters] [-w warmup] [-t threads]\n", argv[0]);
            exit(EXIT_FAILURE);
        }
    }
    
    // Set number of threads
    omp_set_num_threads(num_threads);
    
    int lda = K, ldb = N, ldc = N;
    float *a = malloc(sizeof(float) * M * lda);
    float *b = malloc(sizeof(float) * K * ldb);
    float *c = malloc(sizeof(float) * M * ldc);
    
    if (!a || !b || !c) {
        fprintf(stderr, "Memory allocation failed\n");
        return 1;
    }
    
    initializealea(a, M * lda);
    initializealea(b, K * ldb);
    
    // Warmup
    for (int i = 0; i < warmup; i++) {
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, 
                    M, N, K, alpha, a, lda, b, ldb, beta, c, ldc);
    }
    
    // Timed iterations
    double *tiempos = malloc(sizeof(double) * iters);
    double start, fin;
    
    for (int i = 0; i < iters; i++) {
        start = omp_get_wtime();
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, 
                    M, N, K, alpha, a, lda, b, ldb, beta, c, ldc);
        fin = omp_get_wtime();
        tiempos[i] = fin - start;
    }
    
    double total = 0.0;
    for (int i = 0; i < iters; i++) total += tiempos[i];
    double tiempo_medio = total / iters;
    
    double Gflops = ((2.0 * M * N * K) / tiempo_medio) / 1e9;
    printf("Tiempo: %lf segundos, Gflops: %lf\n", tiempo_medio, Gflops);
    
    free(a); free(b); free(c); free(tiempos);
    return 0;
}