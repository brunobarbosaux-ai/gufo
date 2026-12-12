# Q2_0 as a core GGML type

Accept the GGML Q2_0 block format (`gguf_reader.hpp`):
- `GgmlType` gains `kQ2_0 = 42` (64 elements per block, one F16 scale, 2-bit
  codes, 18 bytes per block), so a GGUF with these tensors opens and the model
  binder decides; exhaustive switches over `GgmlType` in extensions must handle
  it.
- `ToString` reports `"Q2_0"`, the block-size table reports 64, and
  `QuantizedRowBytes` sizes a row at 18 bytes per 64 elements.
