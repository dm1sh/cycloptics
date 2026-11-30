"""Minimal .litertlm header reader, used to design and verify the app's detector.

Layout (schema/core/litertlm_header_schema.fbs + litertlm_read.cc):
  [0:8]   magic "LITERTLM"
  [8:20]  major/minor/patch (3x uint32 LE)
  [20:24] padding
  [24:32] header_end_offset (uint64 LE)
  [32:..] FlatBuffer LiteRTLMMetaData
"""
import struct
import sys

SECTION_NAMES = [
    "NONE", "GenericBinaryData", "Deprecated", "TFLiteModel", "SP_Tokenizer",
    "LlmMetadataProto", "HF_Tokenizer_Zlib", "TFLiteWeights", "EmbeddingMetadataProto",
    "ExecutorMetadataProto", "Text2SpeechMetadataProto", "Speech2TextMetadataProto",
    "Text2ImageMetadataProto", "Any2AnyMetadataProto",
]
# union VData member -> (struct fmt, size) ; 9 == StringValue (a table)
VDATA_SCALAR = {1: ("B", 1), 2: ("b", 1), 3: ("H", 2), 4: ("h", 2), 5: ("I", 4),
                6: ("i", 4), 7: ("f", 4), 8: ("?", 1), 10: ("Q", 8), 11: ("q", 8), 12: ("d", 8)}


class FB:
    def __init__(self, buf, base):
        self.b = buf
        self.base = base          # absolute offset of the flatbuffer root

    def u8(self, p):  return self.b[p]
    def u16(self, p): return struct.unpack_from("<H", self.b, p)[0]
    def u32(self, p): return struct.unpack_from("<I", self.b, p)[0]
    def u64(self, p): return struct.unpack_from("<Q", self.b, p)[0]

    def table(self, rel):
        """rel is an absolute position holding a uoffset to a table."""
        return rel + self.u32(rel)

    def field(self, t, slot):
        """Absolute position of a table field, or None if absent."""
        vtable = t - struct.unpack_from("<i", self.b, t)[0]
        vt_size = self.u16(vtable)
        if slot >= vt_size:
            return None
        off = self.u16(vtable + slot)
        return None if off == 0 else t + off

    def string(self, rel):
        p = self.table(rel)
        n = self.u32(p)
        return self.b[p + 4:p + 4 + n].decode("utf-8", "replace")

    def vector(self, rel):
        p = self.table(rel)
        return p + 4, self.u32(p)     # first element position, count

    def kv(self, t):
        kp = self.field(t, 4)
        key = self.string(kp) if kp else "?"
        tp = self.field(t, 6)
        vp = self.field(t, 8)
        vt = self.u8(tp) if tp else 0
        val = None
        if vp:
            if vt == 9:
                val = self.string(self.table(vp) + 4 - 4 + 0) if False else self.string_at_table(self.table(vp))
            elif vt in VDATA_SCALAR:
                fmt, _ = VDATA_SCALAR[vt]
                val = struct.unpack_from("<" + fmt, self.b, self.table(vp) + 4)[0]
        return key, val

    def string_at_table(self, t):
        p = self.field(t, 4)
        return self.string(p) if p else None


def parse(path):
    with open(path, "rb") as f:
        head = f.read()
    assert head[:8] == b"LITERTLM", f"bad magic: {head[:8]!r}"
    major, minor, patch = struct.unpack_from("<III", head, 8)
    header_end = struct.unpack_from("<Q", head, 24)[0]
    fb = FB(head, 32)
    root = fb.table(32)
    print(f"  version {major}.{minor}.{patch}  header_end={header_end}  bytes_read={len(head)}")

    sp = fb.field(root, 4)
    if sp:
        st = fb.table(sp)
        ep = fb.field(st, 4)
        if ep:
            pos, n = fb.vector(ep)
            print(f"  system_metadata ({n} entries):")
            for i in range(n):
                k, v = fb.kv(fb.table(pos + 4 * i))
                print(f"    {k} = {v!r}")

    out = []
    sm = fb.field(root, 6)
    st = fb.table(sm)
    op = fb.field(st, 4)
    pos, n = fb.vector(op)
    print(f"  sections ({n}):")
    for i in range(n):
        t = fb.table(pos + 4 * i)
        bp, ep2, dp = fb.field(t, 6), fb.field(t, 8), fb.field(t, 10)
        begin = fb.u64(bp) if bp else 0
        end = fb.u64(ep2) if ep2 else 0
        dt = fb.u8(dp) if dp else 0
        name = SECTION_NAMES[dt] if dt < len(SECTION_NAMES) else f"?{dt}"
        items = {}
        ip = fb.field(t, 4)
        if ip:
            ipos, ino = fb.vector(ip)
            for j in range(ino):
                k, v = fb.kv(fb.table(ipos + 4 * j))
                items[k] = v
        size = end - begin
        print(f"    [{i}] {name:22s} {size:>13,} B  items={items}")
        out.append((name, size, items))
    return out


if __name__ == "__main__":
    for p in sys.argv[1:]:
        print(f"=== {p}")
        parse(p)
