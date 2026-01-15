# bush% make ./main
# Компилятор
CXX = /opt/homebrew/opt/llvm/bin/clang++

# Флаги компиляции
CXXFLAGS = -std=gnu++17 -fopenmp -I/opt/homebrew/opt/libomp/include

# Флаги линковки
LDFLAGS = -L/opt/homebrew/opt/libomp/lib -lomp

# Цель
main: main.cpp
	$(CXX) $(CXXFLAGS) main.cpp -o main $(LDFLAGS)




