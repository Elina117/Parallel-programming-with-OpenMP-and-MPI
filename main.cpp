#include <iostream>
#include <vector>
#include <cmath>
#include <omp.h>
#include <iomanip>
#include <fstream>
#include <sstream>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

// Структура для хранения результатов экспериментов
struct ExperimentResult {
    int N;
    int threads;
    double time;
    double norm;
    int iterations;
    double speedup;
    std::string method;
};

class LinearSystem {
private:
    int N;
    std::vector<std::vector<double>> A;
    std::vector<double> x_true;
    std::vector<double> f;
    
public:
    LinearSystem(int n) : N(n) {
        A.resize(N, std::vector<double>(N, 0.0));
        x_true.resize(N, 0.0);
        f.resize(N, 0.0);
        generateSystem();
    }
    
private:
    void generateSystem() {
        std::cout << "Генерация СЛАУ размерности " << N << "..." << std::endl;
        
        // Генерация недиагональных элементов матрицы A
        #pragma omp parallel for collapse(2)
        for (int i = 0; i < N; i++) {
            for (int j = 0; j < N; j++) {
                if (i != j) {
                    A[i][j] = 1.0 / (i + j + 2);
                }
            }
        }
        
        // Вычисление диагональных элементов
        #pragma omp parallel for
        for (int i = 0; i < N; i++) {
            double sum = 0.0;
            for (int j = 0; j < N; j++) {
                if (i != j) {
                    sum += std::abs(A[i][j]);
                }
            }
            A[i][i] = 1.1 * sum;
        }
        
        // Генерация точного решения
        #pragma omp parallel for
        for (int i = 0; i < N; i++) {
            x_true[i] = std::sin(M_PI * i / N);
        }
        
        // Вычисление правой части f = A * x_true
        #pragma omp parallel for
        for (int i = 0; i < N; i++) {
            f[i] = 0.0;
            for (int j = 0; j < N; j++) {
                f[i] += A[i][j] * x_true[j];
            }
        }
        
        std::cout << "СЛАУ сгенерирована успешно!" << std::endl;
    }
    
public:
    // Метод Якоби
    std::vector<double> jacobi(double eps, int max_iter, int num_threads, double& execution_time, int& iterations) {
        std::vector<double> x_old(N, 0.0);
        std::vector<double> x_new(N, 0.0);
        iterations = 0;
        double diff = eps + 1.0;
        
        omp_set_num_threads(num_threads);
        
        auto start_time = omp_get_wtime();
        
        while (iterations < max_iter && diff > eps) {
            diff = 0.0;
            
            #pragma omp parallel for reduction(max:diff)
            for (int i = 0; i < N; i++) {
                double sum = 0.0;
                for (int j = 0; j < N; j++) {
                    if (i != j) {
                        sum += A[i][j] * x_old[j];
                    }
                }
                x_new[i] = (f[i] - sum) / A[i][i];
                
                double local_diff = std::abs(x_new[i] - x_old[i]);
                if (local_diff > diff) {
                    diff = local_diff;
                }
            }
            
            x_old = x_new;
            iterations++;
        }
        
        auto end_time = omp_get_wtime();
        execution_time = end_time - start_time;
        
        return x_new;
    }
    
    // Метод Зейделя
    std::vector<double> seidel(double eps, int max_iter, int num_threads, double& execution_time, int& iterations) {
        std::vector<double> x(N, 0.0);
        std::vector<double> x_old(N, 0.0);
        iterations = 0;
        double diff = eps + 1.0;
        
        omp_set_num_threads(num_threads);
        
        auto start_time = omp_get_wtime();
        
        while (iterations < max_iter && diff > eps) {
            x_old = x;
            diff = 0.0;
            
            #pragma omp parallel for reduction(max:diff)
            for (int i = 0; i < N; i++) {
                double sum1 = 0.0;
                double sum2 = 0.0;
                
                for (int j = 0; j < i; j++) {
                    sum1 += A[i][j] * x[j];
                }
                for (int j = i + 1; j < N; j++) {
                    sum2 += A[i][j] * x_old[j];
                }
                
                x[i] = (f[i] - sum1 - sum2) / A[i][i];
                
                double local_diff = std::abs(x[i] - x_old[i]);
                if (local_diff > diff) {
                    diff = local_diff;
                }
            }
            iterations++;
        }
        
        auto end_time = omp_get_wtime();
        execution_time = end_time - start_time;
        
        return x;
    }
    
    double uniformNorm(const std::vector<double>& y) {
        double norm = 0.0;
        for (int i = 0; i < N; i++) {
            double diff = std::abs(y[i] - x_true[i]);
            if (diff > norm) {
                norm = diff;
            }
        }
        return norm;
    }
    
    int getSize() const { return N; }
};

void printTableHeader() {
    std::cout << std::string(90, '=') << std::endl;
    std::cout << std::setw(8) << "N" << std::setw(10) << "Threads" 
              << std::setw(15) << "Time (sec)" << std::setw(12) << "Norm" 
              << std::setw(12) << "Iter" << std::setw(12) << "Speedup" 
              << std::setw(12) << "Method" << std::endl;
    std::cout << std::string(90, '=') << std::endl;
}

void printTableRow(int N, int threads, double time, double norm, int iterations, double speedup, const std::string& method) {
    std::cout << std::setw(8) << N << std::setw(10) << threads 
              << std::setw(15) << std::fixed << std::setprecision(4) << time
              << std::setw(12) << std::scientific << std::setprecision(2) << norm
              << std::setw(12) << iterations
              << std::setw(12) << std::fixed << std::setprecision(2) << speedup
              << std::setw(12) << method << std::endl;
}

// Функция для сохранения результатов в CSV файл
void saveResultsToCSV(const std::vector<ExperimentResult>& results, const std::string& filename) {
    std::ofstream file(filename);
    file << "N,Threads,Time,Norm,Iterations,Speedup,Method\n";
    
    for (const auto& result : results) {
        file << result.N << ","
             << result.threads << ","
             << std::fixed << std::setprecision(6) << result.time << ","
             << std::scientific << std::setprecision(6) << result.norm << ","
             << result.iterations << ","
             << std::fixed << std::setprecision(4) << result.speedup << ","
             << result.method << "\n";
    }
    
    file.close();
    std::cout << "Результаты сохранены в файл: " << filename << std::endl;
}

std::vector<ExperimentResult> runExperiments() {
    const double eps = 0.0001;
    const int max_iter = 500;
    std::vector<int> dimensions = {500, 1000, 2000};
    std::vector<int> threads = {1, 2, 4, 6, 8};
    
    std::vector<ExperimentResult> all_results;
    
    std::cout << "ПАРАЛЛЕЛЬНАЯ РЕАЛИЗАЦИЯ МЕТОДОВ ЯКОБИ И ЗЕЙДЕЛЯ" << std::endl;
    std::cout << "eps = " << eps << ", Kmax = " << max_iter << std::endl;
    
    printTableHeader();
    
    for (int N : dimensions) {
        std::cout << "\n" << std::string(90, '-') << std::endl;
        std::cout << "РАЗМЕРНОСТЬ N = " << N << std::endl;
        std::cout << std::string(90, '-') << std::endl;
        
        LinearSystem system(N);
        double base_time_jacobi = 0.0;
        double base_time_seidel = 0.0;
        
        // Тестирование метода Якоби
        for (int r : threads) {
            double time = 0.0;
            int iterations = 0;
            auto solution = system.jacobi(eps, max_iter, r, time, iterations);
            double norm = system.uniformNorm(solution);
            
            double speedup = 0.0;
            if (r == 1) {
                base_time_jacobi = time;
                speedup = 1.0;
            } else {
                speedup = base_time_jacobi / time;
            }
            
            printTableRow(N, r, time, norm, iterations, speedup, "Jacobi");
            
            ExperimentResult result{N, r, time, norm, iterations, speedup, "Jacobi"};
            all_results.push_back(result);
        }
        
        // Тестирование метода Зейделя
        for (int r : threads) {
            double time = 0.0;
            int iterations = 0;
            auto solution = system.seidel(eps, max_iter, r, time, iterations);
            double norm = system.uniformNorm(solution);
            
            double speedup = 0.0;
            if (r == 1) {
                base_time_seidel = time;
                speedup = 1.0;
            } else {
                speedup = base_time_seidel / time;
            }
            
            printTableRow(N, r, time, norm, iterations, speedup, "Seidel");
            
            ExperimentResult result{N, r, time, norm, iterations, speedup, "Seidel"};
            all_results.push_back(result);
        }
    }
    
    std::cout << std::string(90, '=') << std::endl;
    
    return all_results;
}

void testCorrectness() {
    std::cout << "\nТЕСТИРОВАНИЕ КОРРЕКТНОСТИ" << std::endl;
    std::cout << "=========================" << std::endl;
    
    LinearSystem system(100);
    double time;
    int iterations;
    
    auto jacobi_sol = system.jacobi(0.0001, 100, 1, time, iterations);
    double jacobi_norm = system.uniformNorm(jacobi_sol);
    std::cout << "Метод Якоби - норма ошибки: " << jacobi_norm << std::endl;
    
    auto seidel_sol = system.seidel(0.0001, 100, 1, time, iterations);
    double seidel_norm = system.uniformNorm(seidel_sol);
    std::cout << "Метод Зейделя - норма ошибки: " << seidel_norm << std::endl;
}

int main() {
    std::cout << "ЛАБОРАТОРНАЯ РАБОТА: ПАРАЛЛЕЛЬНЫЕ МЕТОДЫ РЕШЕНИЯ СЛАУ" << std::endl;
    
    #ifdef _OPENMP
    std::cout << "OpenMP поддерживается! Версия: " << _OPENMP << std::endl;
    #else
    std::cout << "OpenMP не поддерживается!" << std::endl;
    #endif
    
    testCorrectness();
    
    auto results = runExperiments();
    saveResultsToCSV(results, "experiment_results.csv");
    
    std::cout << "\nДля построения графиков выполните: python plot_results.py" << std::endl;
    std::cout << "Программа завершена успешно!" << std::endl;
    
    return 0;
}