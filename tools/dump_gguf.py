import sys, struct, json

GGUF_MAGIC = b"GGUF"

TYPES = {
    0: ("uint8", 1), 1: ("int8", 1), 2: ("uint16", 2), 3: ("int16", 2),
    4: ("uint32", 4), 5: ("int32", 4), 6: ("float32", 4), 7: ("bool", 1),
    8: ("string", None), 9: ("array", None), 10: ("uint64", 8), 11: ("int64", 8),
    12: ("float64", 8),
}

class R:
    def __init__(self, f):
        self.f = f
    def read(self, n):
        b = self.f.read(n)
        if len(b) != n:
            raise EOFError("short read")
        return b
    def u32(self): return struct.unpack("<I", self.read(4))[0]
    def u64(self): return struct.unpack("<Q", self.read(8))[0]
    def i32(self): return struct.unpack("<i", self.read(4))[0]
    def i64(self): return struct.unpack("<q", self.read(8))[0]
    def f32(self): return struct.unpack("<f", self.read(4))[0]
    def f64(self): return struct.unpack("<d", self.read(8))[0]
    def string(self):
        n = self.u64()
        return self.read(n).decode("utf-8", "replace")
    def value(self, t):
        if t == 0: return self.read(1)[0]
        if t == 1: return struct.unpack("<b", self.read(1))[0]
        if t == 2: return struct.unpack("<H", self.read(2))[0]
        if t == 3: return struct.unpack("<h", self.read(2))[0]
        if t == 4: return self.u32()
        if t == 5: return self.i32()
        if t == 6: return self.f32()
        if t == 7: return self.read(1)[0] != 0
        if t == 8: return self.string()
        if t == 10: return self.u64()
        if t == 11: return self.i64()
        if t == 12: return self.f64()
        if t == 9:
            et = self.u32()
            n = self.u64()
            return [self.value(et) for _ in range(n)]
        raise ValueError("bad type %d" % t)

def dump(path):
    with open(path, "rb") as f:
        r = R(f)
        magic = r.read(4)
        assert magic == GGUF_MAGIC, magic
        version = r.u32()
        n_tensors = r.u64()
        n_kv = r.u64()
        print("file", path)
        print("version", version, "n_tensors", n_tensors, "n_kv", n_kv)
        kv = {}
        for _ in range(n_kv):
            key = r.string()
            t = r.u32()
            v = r.value(t)
            kv[key] = v
        tensors = []
        for _ in range(n_tensors):
            name = r.string()
            ndim = r.u32()
            ne = [r.u64() for _ in range(ndim)]
            t = r.u32()
            off = r.u64()
            tensors.append((name, t, ne, off))
        pos = f.tell()
        align = kv.get("general.alignment", 32)
        data_off = (pos + align - 1) // align * align
        print("header_end", pos, "alignment", align, "data_offset", data_off)
        print("--- kv ---")
        for k in sorted(kv):
            v = kv[k]
            s = repr(v)
            if len(s) > 300:
                s = s[:300] + "...<%d>" % len(v)
            print(k, "=", s)
        print("--- first 20 tensors ---")
        for name, t, ne, off in tensors[:20]:
            print(" ", name, "type", t, "ne", ne, "off", off)
        print("--- last 10 tensors ---")
        for name, t, ne, off in tensors[-10:]:
            print(" ", name, "type", t, "ne", ne, "off", off)
        print("--- named ---")
        for name, t, ne, off in tensors:
            if name in ("output.weight", "token_embd.weight", "per_layer_token_embd.weight",
                        "blk.0.attn_qkv_gate.weight", "blk.0.ffn_gate_exps.weight",
                        "blk.0.hc_attn_down_inject.weight", "output_hc_norm.weight"):
                print(" ", name, "type", t, "ne", ne, "off", off)
        types = {}
        for name, t, ne, off in tensors:
            types[t] = types.get(t, 0) + 1
        print("type census", types)

for p in sys.argv[1:]:
    dump(p)
