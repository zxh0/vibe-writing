# /// script
# requires-python = ">=3.10"
# ///
"""指令集：每条指令12个字节，可以和一行文本互相转换。"""
from dataclasses import dataclass

OPS = ["HALT", "READ_HOST", "WRITE_HOST", "READ_WEIGHTS",
       "MATMUL", "ACTIVATE", "SYNC"]
FIELDS = {                      # 每种指令用到哪几个字段
    "HALT": (),
    "READ_HOST": ("ub", "rows"),
    "WRITE_HOST": ("ub", "rows"),
    "READ_WEIGHTS": ("tile",),
    "MATMUL": ("ub", "acc", "rows"),
    "ACTIVATE": ("acc", "ub", "rows", "cfg"),
    "SYNC": (),
}
WORDS = {"add": 1, "host": 2}   # 标志位：累加到旧值上；由主机接口来等待


@dataclass
class Inst:
    op: str
    ub: int = 0                 # Unified Buffer的行号，一行是S个字节
    acc: int = 0                # 累加器的行号
    rows: int = 0               # 处理多少行
    cfg: int = 0                # 激活时使用第几组偏置、倍率和零点
    tile: int = 0               # 权重存储里的第几块
    flags: int = 0

    def encode(self):
        """操作码1、标志1、地址3、累加器地址2、长度4、配置1，共12字节。"""
        address = self.tile if self.op == "READ_WEIGHTS" else self.ub
        return b"".join(v.to_bytes(n, "little") for v, n in (
            (OPS.index(self.op), 1), (self.flags, 1), (address, 3),
            (self.acc, 2), (self.rows, 4), (self.cfg, 1)))

    def __str__(self):
        parts = [f"{self.op:<13}"]
        parts += [f"{f}={getattr(self, f)}" for f in FIELDS[self.op]]
        parts += [w for w, bit in WORDS.items() if self.flags & bit]
        return " ".join(parts).rstrip()


def decode(raw):
    def field(a, b):
        return int.from_bytes(raw[a:b], "little")
    op = OPS[raw[0]]
    where = "tile" if op == "READ_WEIGHTS" else "ub"
    return Inst(op, acc=field(5, 7), rows=field(7, 11), cfg=raw[11],
                flags=raw[1], **{where: field(2, 5)})


def parse(line):
    """汇编：把一行文本变成一条指令。"""
    op, *words = line.split()
    inst = Inst(op)
    for w in words:
        if "=" in w:
            name, value = w.split("=")
            setattr(inst, name, int(value))
        else:
            inst.flags |= WORDS[w]
    return inst


if __name__ == "__main__":
    text = "MATMUL ub=64 acc=2048 rows=64 add"
    inst = parse(text)
    raw = inst.encode()
    print(text)
    print(f"{len(raw)}个字节: {raw.hex(' ')}")
    print(f"译码之后: {decode(raw)}")
