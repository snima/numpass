RISCV_CC ?= riscv64-linux-gnu-gcc
CFLAGS ?= -static -march=rv64gcv -mabi=lp64d -O2 -Wall -Wextra
LDFLAGS ?= -lm

BIN_DIR := bin

TARGETS := \
	$(BIN_DIR)/vsum \
	$(BIN_DIR)/dot \
	$(BIN_DIR)/cg_rvv \
	$(BIN_DIR)/mgs_rvv

.PHONY: all clean

all: $(TARGETS)

$(BIN_DIR):
	mkdir -p $(BIN_DIR)

$(BIN_DIR)/vsum: e1_vsum/vsum.c | $(BIN_DIR)
	$(RISCV_CC) $(CFLAGS) $< -o $@ $(LDFLAGS)

$(BIN_DIR)/dot: e1_dot/dot.c | $(BIN_DIR)
	$(RISCV_CC) $(CFLAGS) $< -o $@ $(LDFLAGS)

$(BIN_DIR)/cg_rvv: e2_cg/cg_rvv.c | $(BIN_DIR)
	$(RISCV_CC) $(CFLAGS) $< -o $@ $(LDFLAGS)

$(BIN_DIR)/mgs_rvv: e2_gram_schmidt/mgs_rvv.c | $(BIN_DIR)
	$(RISCV_CC) $(CFLAGS) $< -o $@ $(LDFLAGS)

clean:
	rm -rf $(BIN_DIR)
