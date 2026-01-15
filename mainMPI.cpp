#include <mpi.h>
#include <iostream>
#include <vector>
#include <cmath>
#include <iomanip>
#include <fstream>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif


class LinearSystemMPI {
private:
    int N;
    std::vector<std::vector<double>> A;
    std::vector<double> x_true;
    std::vector<double> f;

public:
    LinearSystemMPI(int n) : N(n) {
        A.assign(N, std::vector<double>(N, 0.0));
        x_true.assign(N, 0.0);
        f.assign(N, 0.0);
        generate();
    }

    void generate() {
        for (int i = 0; i < N; i++) {
            x_true[i] = sin(M_PI * i / N);
            for (int j = 0; j < N; j++)
                if (i != j)
                    A[i][j] = 1.0 / (i + j + 2);
        }

        for (int i = 0; i < N; i++) {
            double sum = 0.0;
            for (int j = 0; j < N; j++)
                if (i != j) sum += fabs(A[i][j]);
            A[i][i] = 1.1 * sum;
        }

        for (int i = 0; i < N; i++) {
            f[i] = 0.0;
            for (int j = 0; j < N; j++)
                f[i] += A[i][j] * x_true[j];
        }
    }

    std::vector<double> jacobiMPI(double eps, int max_iter,
                                  int rank, int size,
                                  double &time, int &iters)
    {
        std::vector<double> x(N, 0.0), x_new(N, 0.0);

        std::vector<int> cnt(size), dsp(size);
        int base = N / size, rem = N % size, off = 0;
        for (int i = 0; i < size; i++) {
            cnt[i] = base + (i < rem);
            dsp[i] = off;
            off += cnt[i];
        }

        int s = dsp[rank];
        int e = s + cnt[rank];

        double diff = eps + 1.0;
        iters = 0;

        double t0 = MPI_Wtime();

        while (iters < max_iter && diff > eps) {
            for (int i = s; i < e; i++) {
                double sum = 0.0;
                for (int j = 0; j < N; j++)
                    if (j != i)
                        sum += A[i][j] * x[j];
                x_new[i] = (f[i] - sum) / A[i][i];
            }

            MPI_Allgatherv(x_new.data() + s, cnt[rank], MPI_DOUBLE,
                           x_new.data(), cnt.data(), dsp.data(),
                           MPI_DOUBLE, MPI_COMM_WORLD);

            double local = 0.0;
            for (int i = s; i < e; i++)
                local = std::max(local, fabs(x_new[i] - x[i]));

            MPI_Allreduce(&local, &diff, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);

            x = x_new;
            iters++;
        }

        time = MPI_Wtime() - t0;
        return x;
    }

    std::vector<double> seidelRBMPI(double eps, int max_iter,
                                    int rank, int size,
                                    double &time, int &iters)
    {
        std::vector<double> x(N, 0.0), x_old(N, 0.0);

        std::vector<int> cnt(size), dsp(size);
        int base = N / size, rem = N % size, off = 0;
        for (int i = 0; i < size; i++) {
            cnt[i] = base + (i < rem);
            dsp[i] = off;
            off += cnt[i];
        }

        int s = dsp[rank];
        int e = s + cnt[rank];

        double diff = eps + 1.0;
        iters = 0;

        double t0 = MPI_Wtime();

        while (iters < max_iter && diff > eps) {
            x_old = x;

            // RED - обновляются четные строки
            for (int i = s; i < e; i++) {
                if (i % 2 != 0) continue;
                double sum = 0.0;
                for (int j = 0; j < N; j++)
                    if (j != i)
                        sum += A[i][j] * x[j];
                x[i] = (f[i] - sum) / A[i][i];
            }

            MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_DATATYPE_NULL,
                           x.data(), cnt.data(), dsp.data(),
                           MPI_DOUBLE, MPI_COMM_WORLD);

            // BLACK - обновляются нечет строки
            for (int i = s; i < e; i++) {
                if (i % 2 == 0) continue;
                double sum = 0.0;
                for (int j = 0; j < N; j++)
                    if (j != i)
                        sum += A[i][j] * x[j];
                x[i] = (f[i] - sum) / A[i][i];
            }

            MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_DATATYPE_NULL,
                           x.data(), cnt.data(), dsp.data(),
                           MPI_DOUBLE, MPI_COMM_WORLD);

            double local = 0.0;
            for (int i = s; i < e; i++)
                local = std::max(local, fabs(x[i] - x_old[i]));

            MPI_Allreduce(&local, &diff, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);

            iters++;
        }

        time = MPI_Wtime() - t0;
        return x;
    }

    double norm(const std::vector<double>& x) {
        double n = 0.0;
        for (int i = 0; i < N; i++)
            n = std::max(n, fabs(x[i] - x_true[i]));
        return n;
    }
};


int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (rank == 0)
        std::cout << "MPI processes: " << size << "\n";

    std::vector<int> Ns = {500, 1000, 2000};
    const double eps = 1e-4;
    const int K = 500;

    for (int N : Ns) {
        if (rank == 0) {
            std::cout << "\n=== N = " << N << " ===\n";
            std::cout << "N  Procs  Time     Norm      Iter  Method\n";
        }

        LinearSystemMPI sys(N);

        double tJ, tS;
        int itJ, itS;

        auto xJ = sys.jacobiMPI(eps, K, rank, size, tJ, itJ);
        auto xS = sys.seidelRBMPI(eps, K, rank, size, tS, itS);

        if (rank == 0) {
            std::cout << N << "  " << size << "  "
                      << tJ << "  " << sys.norm(xJ)
                      << "  " << itJ << "  Jacobi\n";

            std::cout << N << "  " << size << "  "
                      << tS << "  " << sys.norm(xS)
                      << "  " << itS << "  Seidel-RB\n";
        }
    }

    MPI_Finalize();
    return 0;
}
// SDKROOT=$(xcrun --show-sdk-path)

// mpicxx -std=c++17 mainMPI.cpp -o mainMPI -isysroot $SDKROOT


mpirun -np 1 ./mainMPI
mpirun -np 2 ./mainMPI
mpirun -np 4 ./mainMPI
mpirun -np 6 ./mainMPI
mpirun -np 8 ./mainMPI
