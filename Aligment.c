// Introducción a la Programación Paralela
// capítulo 4: códigos 4.6 y 4.7
// multiplicación matriz-vector en OpenMP

#include <stdio.h>
#include <stdlib.h>
#include <omp.h>
#include <cblas.h>
#include <math.h>
#include <stdbool.h>
#include <immintrin.h>
#include <unistd.h> // for getopt

// gcc -o Tilling Tilling.c -O3 -lm -fopenmp -lopenblas -mavx2 -march=native
///////////////////////////////////////////////////////////////
__attribute__((always_inline)) inline void ukernel(int lda, int ldb, int ldc, int i_end, int j_end, int k_end, float alpha, float *restrict A, float *restrict B, float *restrict C)
{
  A = (float *)__builtin_assume_aligned(A, 32);
  B = (float *)__builtin_assume_aligned(B, 32);
  int i = 0;
  for (; i <= i_end - 8; i += 8)
  {
    int j = 0;
    for (; j <= j_end - 8; j += 8)
    {
      // Cargamos 8 elementos contiguos de C para 8 filas
      __m256 c0 = _mm256_setzero_ps();
      __m256 c1 = _mm256_setzero_ps();
      __m256 c2 = _mm256_setzero_ps();
      __m256 c3 = _mm256_setzero_ps();
      __m256 c4 = _mm256_setzero_ps();
      __m256 c5 = _mm256_setzero_ps();
      __m256 c6 = _mm256_setzero_ps();
      __m256 c7 = _mm256_setzero_ps();

      int k = 0;
      for (; k <= k_end - 4; k += 4)
      {

        float *a_ptr_0 = &A[i * lda + k * 8];
        float *b_ptr_0 = &B[j * lda + k * 8];

        // Cargamos 8 elementos de B
        __m256 b_vec_0 = _mm256_load_ps(b_ptr_0);

        // FMA (acumulativo)
        c0 = _mm256_fmadd_ps(_mm256_set1_ps(a_ptr_0[0]), b_vec_0, c0);
        c1 = _mm256_fmadd_ps(_mm256_set1_ps(a_ptr_0[1]), b_vec_0, c1);
        c2 = _mm256_fmadd_ps(_mm256_set1_ps(a_ptr_0[2]), b_vec_0, c2);
        c3 = _mm256_fmadd_ps(_mm256_set1_ps(a_ptr_0[3]), b_vec_0, c3);
        c4 = _mm256_fmadd_ps(_mm256_set1_ps(a_ptr_0[4]), b_vec_0, c4);
        c5 = _mm256_fmadd_ps(_mm256_set1_ps(a_ptr_0[5]), b_vec_0, c5);
        c6 = _mm256_fmadd_ps(_mm256_set1_ps(a_ptr_0[6]), b_vec_0, c6);
        c7 = _mm256_fmadd_ps(_mm256_set1_ps(a_ptr_0[7]), b_vec_0, c7);

        // --------------- k+1 ----------------

        float *a_ptr_1 = &A[i * lda + (k + 1) * 8];
        float *b_ptr_1 = &B[j * lda + (k + 1) * 8];

        // Cargamos 8 elementos de B
        __m256 b_vec_1 = _mm256_load_ps(b_ptr_1);

        // FMA (acumulativo)
        c0 = _mm256_fmadd_ps(_mm256_set1_ps(a_ptr_1[0]), b_vec_1, c0);
        c1 = _mm256_fmadd_ps(_mm256_set1_ps(a_ptr_1[1]), b_vec_1, c1);
        c2 = _mm256_fmadd_ps(_mm256_set1_ps(a_ptr_1[2]), b_vec_1, c2);
        c3 = _mm256_fmadd_ps(_mm256_set1_ps(a_ptr_1[3]), b_vec_1, c3);
        c4 = _mm256_fmadd_ps(_mm256_set1_ps(a_ptr_1[4]), b_vec_1, c4);
        c5 = _mm256_fmadd_ps(_mm256_set1_ps(a_ptr_1[5]), b_vec_1, c5);
        c6 = _mm256_fmadd_ps(_mm256_set1_ps(a_ptr_1[6]), b_vec_1, c6);
        c7 = _mm256_fmadd_ps(_mm256_set1_ps(a_ptr_1[7]), b_vec_1, c7);

        // --------------- k+2 ----------------

        float *a_ptr_2 = &A[i * lda + (k + 2) * 8];
        float *b_ptr_2 = &B[j * lda + (k + 2) * 8];

        // Cargamos 8 elementos de B
        __m256 b_vec_2 = _mm256_load_ps(b_ptr_2);

        // FMA (acumulativo)
        c0 = _mm256_fmadd_ps(_mm256_set1_ps(a_ptr_2[0]), b_vec_2, c0);
        c1 = _mm256_fmadd_ps(_mm256_set1_ps(a_ptr_2[1]), b_vec_2, c1);
        c2 = _mm256_fmadd_ps(_mm256_set1_ps(a_ptr_2[2]), b_vec_2, c2);
        c3 = _mm256_fmadd_ps(_mm256_set1_ps(a_ptr_2[3]), b_vec_2, c3);
        c4 = _mm256_fmadd_ps(_mm256_set1_ps(a_ptr_2[4]), b_vec_2, c4);
        c5 = _mm256_fmadd_ps(_mm256_set1_ps(a_ptr_2[5]), b_vec_2, c5);
        c6 = _mm256_fmadd_ps(_mm256_set1_ps(a_ptr_2[6]), b_vec_2, c6);
        c7 = _mm256_fmadd_ps(_mm256_set1_ps(a_ptr_2[7]), b_vec_2, c7);

        // --------------- k+3 ----------------

        float *a_ptr_3 = &A[i * lda + (k + 3) * 8];
        float *b_ptr_3 = &B[j * lda + (k + 3) * 8];

        // Cargamos 8 elementos de B
        __m256 b_vec_3 = _mm256_load_ps(b_ptr_3);

        // FMA (acumulativo)
        c0 = _mm256_fmadd_ps(_mm256_set1_ps(a_ptr_3[0]), b_vec_3, c0);
        c1 = _mm256_fmadd_ps(_mm256_set1_ps(a_ptr_3[1]), b_vec_3, c1);
        c2 = _mm256_fmadd_ps(_mm256_set1_ps(a_ptr_3[2]), b_vec_3, c2);
        c3 = _mm256_fmadd_ps(_mm256_set1_ps(a_ptr_3[3]), b_vec_3, c3);
        c4 = _mm256_fmadd_ps(_mm256_set1_ps(a_ptr_3[4]), b_vec_3, c4);
        c5 = _mm256_fmadd_ps(_mm256_set1_ps(a_ptr_3[5]), b_vec_3, c5);
        c6 = _mm256_fmadd_ps(_mm256_set1_ps(a_ptr_3[6]), b_vec_3, c6);
        c7 = _mm256_fmadd_ps(_mm256_set1_ps(a_ptr_3[7]), b_vec_3, c7);
      }

      __m256 alpha_vec = _mm256_set1_ps(alpha);

      __m256 C0 = _mm256_loadu_ps(&C[(i + 0) * ldc + j]);
      __m256 C1 = _mm256_loadu_ps(&C[(i + 1) * ldc + j]);
      __m256 C2 = _mm256_loadu_ps(&C[(i + 2) * ldc + j]);
      __m256 C3 = _mm256_loadu_ps(&C[(i + 3) * ldc + j]);
      __m256 C4 = _mm256_loadu_ps(&C[(i + 4) * ldc + j]);
      __m256 C5 = _mm256_loadu_ps(&C[(i + 5) * ldc + j]);
      __m256 C6 = _mm256_loadu_ps(&C[(i + 6) * ldc + j]);
      __m256 C7 = _mm256_loadu_ps(&C[(i + 7) * ldc + j]);

      C0 = _mm256_fmadd_ps(c0, alpha_vec, C0);
      C1 = _mm256_fmadd_ps(c1, alpha_vec, C1);
      C2 = _mm256_fmadd_ps(c2, alpha_vec, C2);
      C3 = _mm256_fmadd_ps(c3, alpha_vec, C3);
      C4 = _mm256_fmadd_ps(c4, alpha_vec, C4);
      C5 = _mm256_fmadd_ps(c5, alpha_vec, C5);
      C6 = _mm256_fmadd_ps(c6, alpha_vec, C6);
      C7 = _mm256_fmadd_ps(c7, alpha_vec, C7);

      // Escribimos
      _mm256_storeu_ps(&C[(i + 0) * ldc + j], C0);
      _mm256_storeu_ps(&C[(i + 1) * ldc + j], C1);
      _mm256_storeu_ps(&C[(i + 2) * ldc + j], C2);
      _mm256_storeu_ps(&C[(i + 3) * ldc + j], C3);
      _mm256_storeu_ps(&C[(i + 4) * ldc + j], C4);
      _mm256_storeu_ps(&C[(i + 5) * ldc + j], C5);
      _mm256_storeu_ps(&C[(i + 6) * ldc + j], C6);
      _mm256_storeu_ps(&C[(i + 7) * ldc + j], C7);
    }
  }
}

#define min(a, b) (((a) < (b)) ? (a) : (b))

void packA(float *A, int tile_size_M, int tile_size_K, int i_begin, int k_begin, int i_end, int k_end, int M, int K, float *packed_A)
{
  int idx = 0;
  for (int i = 0; i < tile_size_M; i += 8)
  {
    for (int k = 0; k < tile_size_K; k++)
    {
#pragma omp simd
      for (int ii = 0; ii < 8; ii++)
      {

        int global_i = i_begin + i + ii;
        int global_k = k_begin + k;

        if (global_i < M && global_k < K)
        {
          packed_A[idx++] = A[(global_i * K) + global_k];
        }
        else
        {
          packed_A[idx++] = 0.0f;
        }
      }
    }
  }
}

void packB(float *B, int tile_size_N, int tile_size_K, int j_begin, int k_begin, int j_end, int k_end, int K, int N, float *packed_B)
{
  int idx = 0;
  for (int j = 0; j < tile_size_N; j += 8)
  {
    for (int k = 0; k < tile_size_K; k++)
    {
#pragma omp simd
      for (int jj = 0; jj < 8; jj++)
      {
        int global_k = k_begin + k;
        int global_j = j_begin + j + jj;

        if (global_k < K && global_j < N)
        {
          packed_B[idx++] = B[(global_k * N) + global_j];
        }
        else
        {
          packed_B[idx++] = 0.0f;
        }
      }
    }
  }
}

void gemm(int M, int N, int K, float alpha, float *A, float *B, float beta, float *C,
          int tile_size_M, int tile_size_N, int tile_size_K, int padded_N)
{

  if (beta != 1.0f)
  {
    for (int i = 0; i < M * padded_N; i++)
      C[i] *= beta;
  }

  float *packed_B = (float *)_mm_malloc(sizeof(float) * tile_size_N * tile_size_K, 32);
#pragma omp parallel
  {
    float *packed_A = (float *)_mm_malloc(sizeof(float) * tile_size_M * tile_size_K, 32);
    for (int j = 0; j < N; j += tile_size_N)
    {
      for (int k = 0; k < K; k += tile_size_K)
      {
#pragma omp single
        {
          int j_end = min(j + tile_size_N, N);
          int k_end = min(k + tile_size_K, K);
          packB(B, tile_size_N, tile_size_K, j, k, j_end, k_end, K, N, packed_B);
        }
#pragma omp for
        for (int i = 0; i < M; i += tile_size_M)
        {
          int i_end = min(i + tile_size_M, M);
          int k_end = min(k + tile_size_K, K);
          packA(A, tile_size_M, tile_size_K, i, k, i_end, k_end, M, K, packed_A);
          ukernel(tile_size_K, tile_size_N, padded_N, tile_size_M, tile_size_N, tile_size_K, alpha, packed_A, packed_B, &C[i * padded_N + j]);
        }
      }
    }
    _mm_free(packed_A);
  }
  _mm_free(packed_B);
}

///
bool check_results(float *A, int fa, int ca, int lda, float *B, int fb, int cb, int ldb, float *C, int fc, int cc, int ldc, float alpha, float beta)
{

  // Call blas library and compare

  int M = fa;
  int N = cb;
  int K = ca;

  float *C2 = (float *)malloc(sizeof(float) * M * ldc);
  cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, M, N, K, alpha, A, lda, B, ldb, beta, C2, ldc);

  for (int i = 0; i < M; i++)
  {
    for (int j = 0; j < N; j++)
    {
      // Calculo del error relativo
      double error = fabs(C[i * ldc + j] - C2[i * ldc + j]);
      float max_val = fmax(fabs(C[i * ldc + j]), fabs(C2[i * ldc + j]));
      double relative_error = (error / max_val);
      if (relative_error > 1e-3)
      {
        printf("Error en la posicion %d, %d: %lf != %lf\n", i, j, C[i * ldc + j], C2[i * ldc + j]);
        free(C2);
        return false;
      }
    }
  }

  free(C2);
  return true;
}

///////////////////////////////////////////////////////////////

void initialize(float *m, int t)
{
  int i;
  for (i = 0; i < t; i++)
    m[i] = (float)(i);
}

///////////////////////////////////////////////////////////////
void initializealea(float *m, int t)
{
  int i;
  for (i = 0; i < t; i++)
    m[i] = (float)rand() / RAND_MAX;
}
///////////////////////////////////////////////////////////////
void escribir(float *m, int fm, int cm, int ldm)
{
  int i, j;
  for (i = 0; i < fm; i++)
  {
    for (j = 0; j < cm; j++)
      printf("%.4lf ", m[i * ldm + j]);
    printf("\n");
  }
}

///////////////////////////////////////////////////////////////
int main(int argc, char *argv[])
{
  // Default values
  int M = 2000;
  int N = 2000;
  int K = 2000;
  float alpha = 1.0f;
  float beta = 0.0f;
  int tile_size_M = 64;
  int tile_size_N = 64;
  int tile_size_K = 256;
  int iters = 10;
  int warmup = 2;
  int num_threads = omp_get_max_threads();

  // Parse command line arguments using getopt
  int opt;
  while ((opt = getopt(argc, argv, "M:N:K:a:b:m:n:k:i:w:t:")) != -1)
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
    case 'm':
      tile_size_M = atoi(optarg);
      break;
    case 'n':
      tile_size_N = atoi(optarg);
      break;
    case 'k':
      tile_size_K = atoi(optarg);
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
      fprintf(stderr, "Usage: %s [-M size] [-N size] [-K size] [-a alpha] [-b beta] [-m tile_M] [-n tile_N] [-k tile_K] [-i iters] [-w warmup] [-t threads]\n", argv[0]);
      exit(EXIT_FAILURE);
    }
  }

  // Set number of threads
  omp_set_num_threads(num_threads);

  int lda, ldb, ldc;
  lda = K;
  ldb = N;
  ldc = N;
  float *a, *b, *c;
  double start, fin, Gflops;

  a = (float *)malloc(sizeof(float) * M * lda);
  b = (float *)malloc(sizeof(float) * K * ldb);

  // Para evitar escribir fuera de la memoria.
  int padded_M = ((M + tile_size_M - 1) / tile_size_M) * tile_size_M;
  int padded_N = ((N + tile_size_N - 1) / tile_size_N) * tile_size_N;

  ldc = padded_N; // Para que el acceso a C esté alineado a 32 bytes (8 floats)

  c = (float *)malloc(sizeof(float) * padded_M * padded_N);

  initializealea(a, M * lda);
  initializealea(b, K * ldb);

  // ---------------------------------------------------------------
  // BENCHMARK DE LA FUNCIÓN GEMM
  // ---------------------------------------------------------------

  double tiempos[iters];

  for (int i = 0; i < warmup; i++)
  {
#ifdef DEBUG
    printf("Warmup %d\n", i);
#endif
    gemm(M, N, K, alpha, a, b, beta, c, tile_size_M, tile_size_N, tile_size_K, padded_N);
  }

  for (int i = 0; i < iters; i++)
  {
#ifdef DEBUG
    printf("Iteracion %d\n", i);
#endif
    start = omp_get_wtime();
    gemm(M, N, K, alpha, a, b, beta, c, tile_size_M, tile_size_N, tile_size_K, padded_N);
    fin = omp_get_wtime();
    tiempos[i] = fin - start;
  }

  double tiempo = 0.0;
  for (int i = 0; i < iters; i++)
    tiempo += tiempos[i];

  double tiempo_medio = tiempo / iters;

  Gflops = ((2. * M * N * K) / tiempo_medio) / 1e9;
  printf("Tiempo: %lf segundos, Gflops: %lf\n", tiempo_medio, Gflops);

  if (!check_results(a, M, K, lda, b, K, N, ldb, c, M, N, ldc, alpha, beta))
  {
    printf("Error en los resultados\n");
  }
  else
  {
    printf("Resultados correctos\n");
  }

  //---------------------------------------------------------------
  // BENCHAMRK DE LA LIBRERIA BLAS
  //---------------------------------------------------------------

  for (int i = 0; i < warmup; i++)
  {
#ifdef DEBUG
    printf("Warmup BLAS %d\n", i);
#endif
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, M, N, K, alpha, a, lda, b, ldb, beta, c, ldc);
  }

  for (int i = 0; i < iters; i++)
  {
#ifdef DEBUG
    printf("Iteracion BLAS %d\n", i);
#endif
    start = omp_get_wtime();
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, M, N, K, alpha, a, lda, b, ldb, beta, c, ldc);
    fin = omp_get_wtime();
    tiempos[i] = fin - start;
  }

  tiempo = 0.0;
  for (int i = 0; i < iters; i++)
    tiempo += tiempos[i];

  tiempo_medio = tiempo / iters;

  Gflops = ((2. * M * N * K) / tiempo_medio) / 1e9;
  printf("Tiempo: %lf segundos, Gflops: %lf\n", tiempo, Gflops);

  free(a);
  free(b);
  free(c);
}