#!/usr/bin/env python3
"""Converts the legacy CNN weights (boardvlm/data/cnn.npz) into data/cnn.bin for the C++ build.

Format (little-endian):
    char   magic[8]  = "CVLMCNN1"
    int32  input_size (24)
    int32  ntensors
    for each tensor:
        char   name[16]
        int32  ndims
        int64  dims[ndims]
        float32 data[...]      (row-major, numpy order)
"""
import struct, sys, numpy as np

src, dst = (sys.argv[1], sys.argv[2]) if len(sys.argv) > 2 else ("boardvlm/data/cnn.npz", "data/cnn.bin")
d = np.load(src)
size = int(d["size"]) if "size" in d.files else 24
names = [k for k in ["W1", "b1", "W2", "b2", "W3", "b3", "W4", "b4", "W4h", "b4h"] if k in d.files]
out = bytearray()
out += b"CVLMCNN1"
out += struct.pack("<ii", size, len(names))
for k in names:
    a = np.ascontiguousarray(d[k], dtype="<f4")
    out += k.encode("ascii").ljust(16, b"\0")
    out += struct.pack("<i", a.ndim)
    for dim in a.shape:
        out += struct.pack("<q", dim)
    out += a.tobytes()
open(dst, "wb").write(out)
print("wrote", dst, len(out), "bytes;", names, "size", size)
