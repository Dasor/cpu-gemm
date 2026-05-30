// Introducción a la Programación Paralela
// capítulo 4: códigos 4.6 y 4.7
// multiplicación matriz-vector en OpenMP

#include <stdio.h>
#include <stdlib.h>
#include <omp.h>
#include <cblas.h>
#include <math.h>
#include <stdbool.h>
#include <unistd.h>  // for getopt
///////////////////////////////////////////////////////////////

void gemm(int M, int N, int K, float alpha, float *A, float *B, float beta, float *C)
{

  if (beta != 1.0f)
  {
    for(int i = 0; i < M*N; i++)
      C[i] *= beta;
  }

  #pragma omp parallel for
  for (int i = 0; i < M; i++) // Filas de A y C
  {
    for (int k = 0; k < K; k++) // Columnas de A y filas de B
    {
      for (int j = 0; j < N; j++)
      {
        C[i * N + j] += alpha * A[i * K + k] * B[k * N + j];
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
      if (fabs(C[i * ldc + j] - C2[i * ldc + j]) > 1e-2)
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
  int iters = 10;
  int warmup = 2;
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
    gemm(M, N, K, alpha, a, b, beta, c);
  }

  for (int i = 0; i < iters; i++)
  {
#ifdef DEBUG
    printf("Iteracion %d\n", i);
#endif
    start = omp_get_wtime();
    gemm(M, N, K, alpha, a, b, beta, c);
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

  free(a);
  free(b);
  free(c);
}