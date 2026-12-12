# pqtSIM Makefile — RTX 2060 / Ubuntu Bare-Metal Node
# gcc -O3 -march=native pqt_daemon.c -o pqt_daemon -lnvidia-ml -lcuda
# CUDA device kernels require nvcc.

CC      ?= gcc
NVCC    ?= nvcc
CFLAGS  := -O3 -march=native -Wall -Wextra -std=c11
LDFLAGS := -lnvidia-ml -lcuda -lpthread -lm

TARGET  := pqt_daemon
SRC     := pqt_daemon.c
HDR     := pqt_sim.h

.PHONY: all clean run

all: $(TARGET)

$(TARGET): $(SRC) $(HDR)
	$(CC) $(CFLAGS) -o $@ $(SRC) $(LDFLAGS)

run: $(TARGET)
	./$(TARGET) --port 8888 --gpu 0 --threads 12 --mode udt-audit-stencil

clean:
	rm -f $(TARGET)
