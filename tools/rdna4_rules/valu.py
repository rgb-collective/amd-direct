"""Expected gfx1200 text for the two VALU classes lowered in src/isa/rdna4/valu_dpp.rs and
src/isa/rdna4/half16.rs.

DPP (v_*_dpp, DPP16 and DPP8): GFX12 has the same instruction, so the text is the same apart from
mnemonic renames. A 16-bit opcode is the exception when it names a register above v127: the e32
DPP form addresses register halves on GFX11+ and cannot name it, so the instruction must read as
the VOP3 DPP form (v_*_e64_dpp) with the same operands and controls.

16-bit operations in an e32 encoding (v_cvt_f32_f16_e32, v_add_f16_e32, v_cmp_*_f16_e32, ...):
the e32 form addresses register halves on GFX11+, the e64 form does not and its op_sel default
(0) selects the low half of every 16-bit operand, which is what the PS5 instruction means. So
the instruction must read as the e64 form of the same (renamed) opcode with the same operands and
no op_sel. A compare keeps its destination: LLVM prints VCC explicitly in both forms, and v_cmpx
has no destination operand in either."""
import re
from .common import strip, base

def is_16bit(b):
    return "16" in b and "pk" not in b

def expect(o, ctx):
    mn, _, rest = o.partition(" ")
    b, suf = strip(mn)
    new = base.get(b, b)
    if suf == "_dpp":
        if is_16bit(b) and any(int(r) > 127 for r in re.findall(r"\bv(\d+)\b", rest)):
            return [f"{new}_e64_dpp {rest}"]
        return [f"{new}_dpp {rest}"]
    if suf == "_e32" and is_16bit(b):
        return [f"{new}_e64 {rest}"]
    return None
