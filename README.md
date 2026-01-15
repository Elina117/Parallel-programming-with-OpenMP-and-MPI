# Parallel Jacobi and Seidel Methods (OpenMP & MPI)

This repository contains parallel implementations of iterative methods
for solving systems of linear algebraic equations (SLAE):\
**Jacobi method** and **Gauss--Seidel method**, using both **OpenMP
(shared memory)** and **MPI (distributed memory)**.

The project includes performance experiments, accuracy analysis, and
speedup measurements for different problem sizes and numbers of
threads/processes.

------------------------------------------------------------------------

## 📌 Project Goals

-   Implement Jacobi and Seidel methods for solving SLAE\
-   Parallelize computations using:
    -   **OpenMP** (multithreading on shared memory systems)
    -   **MPI** (distributed memory parallelism)
-   Measure:
    -   Execution time\
    -   Number of iterations\
    -   Error norm\
    -   Speedup\
-   Compare scalability for different numbers of threads/processes

------------------------------------------------------------------------

## 📐 Mathematical Problem

We solve a linear system:

A x = f

Where: - `A` --- square matrix of size `N × N` - `x` --- solution
vector - `f` --- right-hand side vector

### Matrix generation

The matrix is **not random** --- it is generated deterministically:

-   Off-diagonal elements: A\[i\]\[j\] = 1 / (i + j + 2), for i ≠ j

-   Diagonal elements: A\[i\]\[i\] = 1.1 \* sum(\|A\[i\]\[j\]\|), j ≠ i

This guarantees **diagonal dominance**, which ensures convergence of
Jacobi and Seidel methods.

------------------------------------------------------------------------

## ✅ Exact solution

The exact solution is constructed artificially:

x_true\[i\] = sin(pi \* i / N)

Then the right-hand side is computed as: f = A \* x_true

This allows us to evaluate numerical error precisely.

------------------------------------------------------------------------

## 📊 Error Metric

The accuracy is evaluated using the **uniform norm (max norm)**:

\|\|x - x_true\|\| = max \|x\[i\] - x_true\[i\]\|

------------------------------------------------------------------------

## ⚙️ Implemented Methods

### Jacobi Method

Iterative formula:

x_i\^(k+1) = (f_i - sum(A_ij \* x_j\^(k))) / A_ii, j ≠ i

Features: - Fully parallelizable - Implemented with: - OpenMP
(`#pragma omp parallel for`) - MPI (`MPI_Allgatherv` synchronization
between processes)

------------------------------------------------------------------------

### Gauss--Seidel Method

Uses already updated values during iteration:

x_i\^(k+1) = (f_i - sum(A_ij \* x_j\^(k+1)) - sum(A_ij \* x_j\^(k))) /
A_ii

Implemented versions: - OpenMP parallel Seidel - MPI version uses
**Red--Black Gauss--Seidel**: - Even indices = RED step\
- Odd indices = BLACK step\
- Synchronization via `MPI_Allgatherv`

------------------------------------------------------------------------

## 🧪 Experiments

The program automatically runs benchmarks for:

-   Matrix sizes:
    -   `N = 500, 1000, 2000`
-   Threads / processes:
    -   `1, 2, 4, 6, 8`

Measured metrics: - Execution time\
- Number of iterations\
- Error norm\
- Speedup

Results are saved to:

    experiment_results.csv

------------------------------------------------------------------------

## 🚀 Compilation & Run

### OpenMP version

``` bash
make
./main
```

### MPI version

``` bash
mpicxx -std=c++17 mainMPI.cpp -o mainMPI
mpirun -np 4 ./mainMPI
```

Tested with:

    -np 1, 2, 4, 6, 8

------------------------------------------------------------------------

## 🧠 Technologies

-   C++17\
-   OpenMP\
-   MPI\
-   Numerical methods\
-   High-performance computing (HPC)\
-   Parallel algorithms

------------------------------------------------------------------------

## 📚 Educational Value

This project demonstrates:

-   Difference between shared-memory and distributed-memory parallelism\
-   Scalability of iterative methods\
-   Communication overhead in MPI\
-   Practical implementation of numerical algorithms\
-   Performance evaluation methodology
