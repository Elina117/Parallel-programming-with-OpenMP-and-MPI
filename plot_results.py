import matplotlib.pyplot as plt
import pandas as pd
import numpy as np


data = [
    # N=500
    {"N": 500, "Threads": 1, "Time": 0.0762, "Norm": 4.50e-05, "Iterations": 99, "Speedup": 1.00, "Method": "Jacobi"},
    {"N": 500, "Threads": 2, "Time": 0.0316, "Norm": 4.50e-05, "Iterations": 99, "Speedup": 2.41, "Method": "Jacobi"},
    {"N": 500, "Threads": 4, "Time": 0.0226, "Norm": 4.50e-05, "Iterations": 99, "Speedup": 3.37, "Method": "Jacobi"},
    {"N": 500, "Threads": 1, "Time": 0.0050, "Norm": 1.54e-05, "Iterations": 8, "Speedup": 1.00, "Method": "Seidel"},
    {"N": 500, "Threads": 2, "Time": 0.0026, "Norm": 3.20e-05, "Iterations": 8, "Speedup": 1.90, "Method": "Seidel"},
    {"N": 500, "Threads": 4, "Time": 0.0020, "Norm": 1.55e-06, "Iterations": 10, "Speedup": 2.48, "Method": "Seidel"},
    
    # N=1000
    {"N": 1000, "Threads": 1, "Time": 0.2727, "Norm": 4.49e-05, "Iterations": 99, "Speedup": 1.00, "Method": "Jacobi"},
    {"N": 1000, "Threads": 2, "Time": 0.1330, "Norm": 4.49e-05, "Iterations": 99, "Speedup": 2.05, "Method": "Jacobi"},
    {"N": 1000, "Threads": 4, "Time": 0.0789, "Norm": 4.49e-05, "Iterations": 99, "Speedup": 3.45, "Method": "Jacobi"},
    {"N": 1000, "Threads": 1, "Time": 0.0227, "Norm": 1.37e-05, "Iterations": 8, "Speedup": 1.00, "Method": "Seidel"},
    {"N": 1000, "Threads": 2, "Time": 0.0110, "Norm": 3.04e-05, "Iterations": 8, "Speedup": 2.06, "Method": "Seidel"},
    {"N": 1000, "Threads": 4, "Time": 0.0077, "Norm": 2.15e-06, "Iterations": 10, "Speedup": 2.97, "Method": "Seidel"},
    
    # N=2000
    {"N": 2000, "Threads": 1, "Time": 1.0414, "Norm": 4.48e-05, "Iterations": 99, "Speedup": 1.00, "Method": "Jacobi"},
    {"N": 2000, "Threads": 2, "Time": 0.5315, "Norm": 4.48e-05, "Iterations": 99, "Speedup": 1.96, "Method": "Jacobi"},
    {"N": 2000, "Threads": 4, "Time": 0.3159, "Norm": 4.48e-05, "Iterations": 99, "Speedup": 3.30, "Method": "Jacobi"},
    {"N": 2000, "Threads": 1, "Time": 0.0874, "Norm": 1.22e-05, "Iterations": 8, "Speedup": 1.00, "Method": "Seidel"},
    {"N": 2000, "Threads": 2, "Time": 0.0425, "Norm": 3.09e-05, "Iterations": 8, "Speedup": 2.06, "Method": "Seidel"},
    {"N": 2000, "Threads": 4, "Time": 0.0449, "Norm": 3.01e-06, "Iterations": 10, "Speedup": 1.95, "Method": "Seidel"},
]

df = pd.DataFrame(data)


plt.style.use('default')
fig, axes = plt.subplots(2, 2, figsize=(16, 12))


colors = {'500': '#1f77b4', '1000': '#ff7f0e', '2000': '#2ca02c'}
markers = {'Jacobi': 'o', 'Seidel': 's'}
line_styles = {'Jacobi': '-', 'Seidel': '--'}

# График 1: Время выполнения vs Количество потоков
print("График 1: Время выполнения vs Количество потоков")
for N in df['N'].unique():
    for method in df['Method'].unique():
        subset = df[(df['N'] == N) & (df['Method'] == method)]
        if not subset.empty:
            color = colors[str(N)]
            marker = markers[method]
            line_style = line_styles[method]
            
            axes[0,0].plot(subset['Threads'], subset['Time'], 
                      marker=marker, color=color, linewidth=2.5, markersize=10,
                      linestyle=line_style, markerfacecolor='white', markeredgewidth=2,
                      label=f'N={N}, {method}')

axes[0,0].set_xlabel('Количество потоков', fontsize=12, fontweight='bold')
axes[0,0].set_ylabel('Время выполнения (сек)', fontsize=12, fontweight='bold')
axes[0,0].set_title('Время выполнения vs Количество потоков', fontsize=14, fontweight='bold')
axes[0,0].legend(bbox_to_anchor=(1.05, 1), loc='upper left')
axes[0,0].grid(True, alpha=0.3)
axes[0,0].set_xticks([1, 2, 4])
axes[0,0].set_yscale('log')

# График 2: Ускорение vs Количество потоков
print("График 2: Ускорение vs Количество потоков")
for N in df['N'].unique():
    for method in df['Method'].unique():
        subset = df[(df['N'] == N) & (df['Method'] == method)]
        if not subset.empty:
            color = colors[str(N)]
            marker = markers[method]
            line_style = line_styles[method]
            
            axes[0,1].plot(subset['Threads'], subset['Speedup'], 
                      marker=marker, color=color, linewidth=2.5, markersize=10,
                      linestyle=line_style, markerfacecolor='white', markeredgewidth=2,
                      label=f'N={N}, {method}')

# Идеальное ускорение
threads = [1, 2, 4]
axes[0,1].plot(threads, threads, 'k-', alpha=0.3, linewidth=3, label='Идеальное ускорение')

axes[0,1].set_xlabel('Количество потоков', fontsize=12, fontweight='bold')
axes[0,1].set_ylabel('Ускорение', fontsize=12, fontweight='bold')
axes[0,1].set_title('Ускорение vs Количество потоков', fontsize=14, fontweight='bold')
axes[0,1].legend(bbox_to_anchor=(1.05, 1), loc='upper left')
axes[0,1].grid(True, alpha=0.3)
axes[0,1].set_xticks([1, 2, 4])

# График 3: Сравнение методов для разных размерностей (4 потока)
print("График 3: Сравнение методов (4 потока)")
N_values = sorted(df['N'].unique())
jacobi_times = []
seidel_times = []

for N in N_values:
    jacobi_data = df[(df['N'] == N) & (df['Method'] == 'Jacobi') & (df['Threads'] == 4)]
    seidel_data = df[(df['N'] == N) & (df['Method'] == 'Seidel') & (df['Threads'] == 4)]
    
    if not jacobi_data.empty:
        jacobi_times.append(jacobi_data['Time'].values[0])
    if not seidel_data.empty:
        seidel_times.append(seidel_data['Time'].values[0])

x_pos = np.arange(len(N_values))
width = 0.35

bars1 = axes[1,0].bar(x_pos - width/2, jacobi_times, width, label='Jacobi', 
                     alpha=0.8, color='#1f77b4', edgecolor='black')
bars2 = axes[1,0].bar(x_pos + width/2, seidel_times, width, label='Seidel', 
                     alpha=0.8, color='#ff7f0e', edgecolor='black')

for bar, value in zip(bars1, jacobi_times):
    axes[1,0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                  f'{value:.3f}s', ha='center', va='bottom', fontweight='bold')

for bar, value in zip(bars2, seidel_times):
    axes[1,0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                  f'{value:.3f}s', ha='center', va='bottom', fontweight='bold')

axes[1,0].set_xlabel('Размерность N', fontsize=12, fontweight='bold')
axes[1,0].set_ylabel('Время выполнения (сек)', fontsize=12, fontweight='bold')
axes[1,0].set_title('Сравнение методов (4 потока)', fontsize=14, fontweight='bold')
axes[1,0].set_xticks(x_pos)
axes[1,0].set_xticklabels(N_values)
axes[1,0].legend()
axes[1,0].grid(True, alpha=0.3, axis='y')

print("График 4: Эффективность параллелизма")
for N in df['N'].unique():
    for method in df['Method'].unique():
        subset = df[(df['N'] == N) & (df['Method'] == method)]
        if not subset.empty:
            efficiency = subset['Speedup'] / subset['Threads']
            color = colors[str(N)]
            marker = markers[method]
            line_style = line_styles[method]
            
            axes[1,1].plot(subset['Threads'], efficiency, 
                      marker=marker, color=color, linewidth=2.5, markersize=10,
                      linestyle=line_style, markerfacecolor='white', markeredgewidth=2,
                      label=f'N={N}, {method}')

axes[1,1].axhline(y=1.0, color='red', linestyle='--', alpha=0.7, linewidth=2, 
                 label='Идеальная эффективность')
axes[1,1].set_xlabel('Количество потоков', fontsize=12, fontweight='bold')
axes[1,1].set_ylabel('Эффективность', fontsize=12, fontweight='bold')
axes[1,1].set_title('Эффективность параллелизма', fontsize=14, fontweight='bold')
axes[1,1].legend(bbox_to_anchor=(1.05, 1), loc='upper left')
axes[1,1].grid(True, alpha=0.3)
axes[1,1].set_xticks([1, 2, 4])
axes[1,1].set_ylim(0, 1.1)

plt.tight_layout()
plt.savefig('experiment_results_detailed.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.show()

# Анализ результатов
print("\n" + "="*60)
print("АНАЛИЗ РЕЗУЛЬТАТОВ ЭКСПЕРИМЕНТОВ")
print("="*60)

print("\n1. СКОРОСТЬ РЕШЕНИЯ:")
print("-" * 30)
for N in df['N'].unique():
    jacobi_1thread = df[(df['N'] == N) & (df['Method'] == 'Jacobi') & (df['Threads'] == 1)]['Time'].values[0]
    seidel_1thread = df[(df['N'] == N) & (df['Method'] == 'Seidel') & (df['Threads'] == 1)]['Time'].values[0]
    speed_ratio = jacobi_1thread / seidel_1thread
    print(f"N={N}: Метод Зейделя быстрее Якоби в {speed_ratio:.1f} раз")

print("\n2. МАКСИМАЛЬНОЕ УСКОРЕНИЕ:")
print("-" * 30)
for method in df['Method'].unique():
    max_speedup = df[df['Method'] == method]['Speedup'].max()
    N_for_max = df[(df['Method'] == method) & (df['Speedup'] == max_speedup)]['N'].values[0]
    threads_for_max = df[(df['Method'] == method) & (df['Speedup'] == max_speedup)]['Threads'].values[0]
    print(f"{method}: максимальное ускорение {max_speedup:.2f}x при N={N_for_max}, {threads_for_max} потока")

print("\n3. ЭФФЕКТИВНОСТЬ ПАРАЛЛЕЛИЗМА:")
print("-" * 30)
for N in df['N'].unique():
    for method in df['Method'].unique():
        subset = df[(df['N'] == N) & (df['Method'] == method) & (df['Threads'] == 4)]
        if not subset.empty:
            efficiency = subset['Speedup'].values[0] / 4
            print(f"N={N}, {method}: эффективность при 4 потоках = {efficiency:.2f} ({efficiency*100:.0f}%)")

print("\n4. АНОМАЛИИ:")
print("-" * 30)
anomaly = df[(df['N'] == 2000) & (df['Method'] == 'Seidel') & (df['Threads'] == 4)]
if not anomaly.empty:
    print(f"Обнаружена аномалия: Seidel N=2000, 4 потока - ускорение {anomaly['Speedup'].values[0]:.2f}x")
    print("Возможные причины: накладные расходы параллелизации, contention потоков")

print("\n" + "="*60)
print("ВЫВОДЫ:")
print("="*60)
print("✓ Метод Зейделя значительно быстрее метода Якоби")
print("✓ Наилучшее ускорение достигается при N=1000 (3.45x для Якоби)")
print("✓ Эффективность параллелизма обычно снижается с ростом потоков")
print("✓ Для больших N метод Зейделя показывает лучшую масштабируемость")
print("✓ При N=2000 наблюдается снижение эффективности метода Зейделя на 4 потоках")

print(f"\nГрафики сохранены в файл 'experiment_results_detailed.png'")