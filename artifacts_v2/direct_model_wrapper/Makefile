CC = gcc
CFLAGS = -O3 -std=c11 -Wall -Wextra
LDFLAGS = -lm

.PHONY: all clean run

all: test_model_run

test_model_run: model_weights.c model_run.c test_model_run.c model_weights.h model_run.h
	$(CC) $(CFLAGS) model_weights.c model_run.c test_model_run.c $(LDFLAGS) -o test_model_run

run: test_model_run
	./test_model_run

clean:
	rm -f test_model_run *.o
