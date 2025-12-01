test_writer_order.py — writer/read regression test

Purpose:
- Regression test to verify that the project's `BinaryWriter` writes slab
  bytes in a predictable order and endianness so that reading the
  intermediate WPS-style binary back into a NumPy array reproduces the
  original slab.

How it works:
- Creates a small uniquely-valued synthetic slab shaped `(ny, nx)`.
- Writes it with `intgen.core.spec_output.BinaryWriter` using the same
  record sequence the processor uses.
- Reads the intermediate file using the Fortran-unformatted record layout
  and reconstructs the slab (big-endian float32), then reshapes using
  C-order to match the writer's output.
- Compares the original and read-back arrays and prints a short summary.

Run locally:

```bash
python scripts/test_writer_order.py
```

Notes:
- The script is intentionally lightweight and intended to be run manually
  or invoked from CI as a quick sanity check. It prints `eq_c=True` when
  the C-order readback matches the original slab.
- Ensure `numpy` is available in the environment before running.
