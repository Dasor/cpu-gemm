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
#include <unistd.h>  // for getopt


// gcc -o Tilling Tilling.c -O3 -lm -fopenmp -lopenblas -mavx2 -march=native
///////////////////////////////////////////////////////////////
inline void ukernel(int M, int N, int K, int i_begin, int j_begin, int k_begin, int i_end, int j_end, int k_end, float alpha, float *A, float *B, float *C)
{
  int i = i_begin;
  for (; i <= i_end - 8; i += 8)
  {
    int j = j_begin;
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

      for (int k = k_begin; k < k_end; k++)
      {
        // Cargamos un elemento de A con broadcast (y le ponemos el alpha)
        __m256 a0 = _mm256_set1_ps(A[(i + 0) * K + k]);
        __m256 a1 = _mm256_set1_ps(A[(i + 1) * K + k]);
        __m256 a2 = _mm256_set1_ps(A[(i + 2) * K + k]);
        __m256 a3 = _mm256_set1_ps(A[(i + 3) * K + k]);
        __m256 a4 = _mm256_set1_ps(A[(i + 4) * K + k]);
        __m256 a5 = _mm256_set1_ps(A[(i + 5) * K + k]);
        __m256 a6 = _mm256_set1_ps(A[(i + 6) * K + k]);
        __m256 a7 = _mm256_set1_ps(A[(i + 7) * K + k]);

        // Cargamos 8 elementos de B
        __m256 b_vec = _mm256_loadu_ps(&B[k * N + j]);

        // FMA (acumulativo)
        c0 = _mm256_fmadd_ps(a0, b_vec, c0);
        c1 = _mm256_fmadd_ps(a1, b_vec, c1);
        c2 = _mm256_fmadd_ps(a2, b_vec, c2);
        c3 = _mm256_fmadd_ps(a3, b_vec, c3);
        c4 = _mm256_fmadd_ps(a4, b_vec, c4);
        c5 = _mm256_fmadd_ps(a5, b_vec, c5);
        c6 = _mm256_fmadd_ps(a6, b_vec, c6);
        c7 = _mm256_fmadd_ps(a7, b_vec, c7);
      }

      __m256 alpha_vec = _mm256_set1_ps(alpha);

      __m256 C0 = _mm256_loadu_ps(&C[(i + 0) * N + j]);
      __m256 C1 = _mm256_loadu_ps(&C[(i + 1) * N + j]);
      __m256 C2 = _mm256_loadu_ps(&C[(i + 2) * N + j]);
      __m256 C3 = _mm256_loadu_ps(&C[(i + 3) * N + j]);
      __m256 C4 = _mm256_loadu_ps(&C[(i + 4) * N + j]);
      __m256 C5 = _mm256_loadu_ps(&C[(i + 5) * N + j]);
      __m256 C6 = _mm256_loadu_ps(&C[(i + 6) * N + j]);
      __m256 C7 = _mm256_loadu_ps(&C[(i + 7) * N + j]);

      C0 = _mm256_fmadd_ps(c0, alpha_vec, C0);
      C1 = _mm256_fmadd_ps(c1, alpha_vec, C1);
      C2 = _mm256_fmadd_ps(c2, alpha_vec, C2);
      C3 = _mm256_fmadd_ps(c3, alpha_vec, C3);
      C4 = _mm256_fmadd_ps(c4, alpha_vec, C4);
      C5 = _mm256_fmadd_ps(c5, alpha_vec, C5);
      C6 = _mm256_fmadd_ps(c6, alpha_vec, C6);
      C7 = _mm256_fmadd_ps(c7, alpha_vec, C7);

      // Escribimos
      _mm256_storeu_ps(&C[(i + 0) * N + j], C0);
      _mm256_storeu_ps(&C[(i + 1) * N + j], C1);
      _mm256_storeu_ps(&C[(i + 2) * N + j], C2);
      _mm256_storeu_ps(&C[(i + 3) * N + j], C3);
      _mm256_storeu_ps(&C[(i + 4) * N + j], C4);
      _mm256_storeu_ps(&C[(i + 5) * N + j], C5);
      _mm256_storeu_ps(&C[(i + 6) * N + j], C6);
      _mm256_storeu_ps(&C[(i + 7) * N + j], C7);
    }

    // Por si el tamaño no divisible entre 8
    for (; j < j_end; j++)
    {
      for (int k = k_begin; k < k_end; k++)
      {
        C[(i+0) * N + j] += alpha * A[(i+0) * K + k] * B[k * N + j];
        C[(i+1) * N + j] += alpha * A[(i+1) * K + k] * B[k * N + j];
        C[(i+2) * N + j] += alpha * A[(i+2) * K + k] * B[k * N + j];
        C[(i+3) * N + j] += alpha * A[(i+3) * K + k] * B[k * N + j];
        C[(i+4) * N + j] += alpha * A[(i+4) * K + k] * B[k * N + j];
        C[(i+5) * N + j] += alpha * A[(i+5) * K + k] * B[k * N + j];
        C[(i+6) * N + j] += alpha * A[(i+6) * K + k] * B[k * N + j];
        C[(i+7) * N + j] += alpha * A[(i+7) * K + k] * B[k * N + j];
      }
    }
  }

  // Resto de filas (menos de 8)
  for (; i < i_end; i++)
  {
    int j = j_begin;
    for (; j <= j_end - 8; j += 8)
    {
      // Cargamos 8 elementos contiguos de C
      __m256 c_vec = _mm256_loadu_ps(&C[i * N + j]);

      for (int k = k_begin; k < k_end; k++)
      {
        // Cargamos un elemento de A con broadcast (y le ponemos el alpha)
        __m256 a_broadcast = _mm256_set1_ps(A[i * K + k] * alpha);

        // Cargamos 8 elementos de B
        __m256 b_vec = _mm256_loadu_ps(&B[k * N + j]);

        // FMA (acumulativo)
        c_vec = _mm256_fmadd_ps(a_broadcast, b_vec, c_vec);
      }
      // Escribimos
      _mm256_storeu_ps(&C[i * N + j], c_vec);
    }

    // Por si el tamaño no divisible entre 8
    for (; j < j_end; j++)
    {
      for (int k = k_begin; k < k_end; k++)
      {
        C[i * N + j] += alpha * A[i * K + k] * B[k * N + j];
      }
    }
  }
}

#define min(a, b) (((a) < (b)) ? (a) : (b))

void gemm(int M, int N, int K, float alpha, float *A, float *B, float beta, float *C,
          int tile_size_M, int tile_size_N, int tile_size_K)
{

  if (beta != 1.0f)
  {
    for (int i = 0; i < M * N; i++)
      C[i] *= beta;
  }

#pragma omp parallel for collapse(2)
  for (int i = 0; i < M; i += tile_size_M)
  {
    for (int j = 0; j < N; j += tile_size_N)
    {
      for (int k = 0; k < K; k += tile_size_K)
      {
        int i_end = min(i + tile_size_M, M);
        int j_end = min(j + tile_size_N, N);
        int k_end = min(k + tile_size_K, K);

        ukernel(M, N, K, i, j, k, i_end, j_end, k_end, alpha, A, B, C);
      }
    }
  }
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
  c = (float *)malloc(sizeof(float) * M * ldc);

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
    gemm(M, N, K, alpha, a, b, beta, c, tile_size_M, tile_size_N, tile_size_K);
  }

  for (int i = 0; i < iters; i++)
  {
#ifdef DEBUG
    printf("Iteracion %d\n", i);
#endif
    start = omp_get_wtime();
    gemm(M, N, K, alpha, a, b, beta, c, tile_size_M, tile_size_N, tile_size_K);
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