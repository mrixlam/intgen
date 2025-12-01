import io
import struct
import numpy as np

from intgen.core.spec_output import write_fortran_unformatted_record, StructFormats, StructEndian


def test_uint32_scalar_record_big_endian():
    buf = io.BytesIO()
    # write a single INT32 value (4 bytes)
    write_fortran_unformatted_record([5], file=buf, endian=StructEndian.BIG, fmt=StructFormats.INT32)
    data = buf.getvalue()

    # expected: leading uint32 size (4), payload int32(5), trailing uint32 size (4)
    expected = struct.pack('>I', 4) + struct.pack('>i', 5) + struct.pack('>I', 4)
    assert data == expected


def test_numpy_array_record_fortran_order_fp32_big_endian():
    buf = io.BytesIO()
    arr = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    # write array; writer uses asfortranarray with dtype prefix for endianness
    write_fortran_unformatted_record(arr, file=buf, endian=StructEndian.BIG, fmt=StructFormats.FP32)
    data = buf.getvalue()

    # expected payload bytes: Fortran-ordered big-endian float32
    dtype_sub = StructFormats.FP32.to_dtype()
    assert dtype_sub is not None
    dtype_str: str = StructEndian.BIG.value + dtype_sub
    expected_payload = np.asfortranarray(arr, dtype=dtype_str).tobytes()
    expected = struct.pack('>I', len(expected_payload)) + expected_payload + struct.pack('>I', len(expected_payload))
    assert data == expected


def test_variable_length_strings_record():
    buf = io.BytesIO()
    items = ["ABC", "DEF"]
    # two ARRCHAR elements
    write_fortran_unformatted_record(items, file=buf, endian=StructEndian.BIG, fmt=[StructFormats.ARRCHAR, StructFormats.ARRCHAR])
    data = buf.getvalue()

    # payload is concatenation of '>3s' and '>3s'
    payload = struct.pack('>3s', b'ABC') + struct.pack('>3s', b'DEF')
    expected = struct.pack('>I', len(payload)) + payload + struct.pack('>I', len(payload))
    assert data == expected


def test_primary_header_mixed_formats_bit_for_bit():
    import io
    import struct

    buf = io.BytesIO()

    # Construct primary header args matching spec_output.py behavior
    hdate = '2025-11-27_00:00:00'.ljust(24)[0:24]
    xfcst = 0.0
    map_source = 'src'.ljust(32)[0:32]
    field = 'TMP'.ljust(9)[0:9]
    units = 'K'.ljust(25)[0:25]
    desc = 'desc'.ljust(46)[0:46]
    xlvl = 0.0
    nx = 128
    ny = 64
    proj_code = 0

    primary_args = [hdate, xfcst, map_source, field, units, desc, xlvl, nx, ny, proj_code]
    primary_fmt = [
        StructFormats.ARRCHAR,
        StructFormats.FP32,
        StructFormats.ARRCHAR,
        StructFormats.ARRCHAR,
        StructFormats.ARRCHAR,
        StructFormats.ARRCHAR,
        StructFormats.FP32,
        StructFormats.INT32,
        StructFormats.INT32,
        StructFormats.INT32,
    ]

    write_fortran_unformatted_record(primary_args, file=buf, endian=StructEndian.BIG, fmt=primary_fmt)
    data = buf.getvalue()

    # Build expected payload manually
    parts = []
    # hdate (24s)
    parts.append(struct.pack('>24s', hdate.encode('utf-8')))
    # xfcst (float32)
    parts.append(struct.pack('>f', xfcst))
    # map_source (32s)
    parts.append(struct.pack('>32s', map_source.encode('utf-8')))
    # field (9s)
    parts.append(struct.pack('>9s', field.encode('utf-8')))
    # units (25s)
    parts.append(struct.pack('>25s', units.encode('utf-8')))
    # desc (46s)
    parts.append(struct.pack('>46s', desc.encode('utf-8')))
    # xlvl (float32)
    parts.append(struct.pack('>f', xlvl))
    # nx, ny, proj_code (int32 each)
    parts.append(struct.pack('>i', nx))
    parts.append(struct.pack('>i', ny))
    parts.append(struct.pack('>i', proj_code))

    payload = b''.join(parts)
    expected = struct.pack('>I', len(payload)) + payload + struct.pack('>I', len(payload))

    assert data == expected
