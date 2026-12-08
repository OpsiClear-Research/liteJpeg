# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 OpsiClear Research
"""Zero-dependency SPIR-V 1.0 compute shader generator for liteJpeg VulkanCompute."""

from __future__ import annotations

import pathlib
from typing import Dict, List, Optional, Tuple

SPV_MAGIC = 0x07230203
SPV_VERSION_1_0 = 0x00010000
SPV_GENERATOR = 0x4C4A5047  # 'LJPG'

# Opcodes (SPIR-V 1.0 Core)
OP_NOP = 0
OP_NAME = 5
OP_EXT_INST_IMPORT = 11
OP_EXT_INST = 12
OP_MEMORY_MODEL = 14
OP_ENTRY_POINT = 15
OP_EXECUTION_MODE = 16
OP_CAPABILITY = 17
OP_TYPE_VOID = 19
OP_TYPE_BOOL = 20
OP_TYPE_INT = 21
OP_TYPE_VECTOR = 23
OP_TYPE_ARRAY = 28
OP_TYPE_RUNTIME_ARRAY = 29
OP_TYPE_STRUCT = 30
OP_TYPE_POINTER = 32
OP_TYPE_FUNCTION = 33
OP_CONSTANT = 43
OP_CONSTANT_COMPOSITE = 44
OP_FUNCTION = 54
OP_FUNCTION_END = 56
OP_VARIABLE = 59
OP_LOAD = 61
OP_STORE = 62
OP_ACCESS_CHAIN = 65
OP_DECORATE = 71
OP_MEMBER_DECORATE = 72
OP_COMPOSITE_EXTRACT = 81
OP_BITCAST = 124
OP_SNegate = 126
OP_IAdd = 128
OP_ISub = 130
OP_IMul = 132
OP_UDiv = 134
OP_UMod = 137
OP_IAddCarry = 149
OP_ISubBorrow = 150
OP_UMulExtended = 151
OP_SMulExtended = 152
OP_LogicalOr = 166
OP_LogicalAnd = 167
OP_LogicalNot = 168
OP_Select = 169
OP_SELECT = 169
OP_IEqual = 170
OP_INotEqual = 171
OP_UGreaterThan = 172
OP_SGreaterThan = 173
OP_UGreaterThanEqual = 174
OP_ULessThan = 176
OP_SLessThan = 177
OP_ULessThanEqual = 178
OP_ShiftRightLogical = 194
OP_ShiftRightArithmetic = 195
OP_ShiftLeftLogical = 196
OP_BitwiseOr = 197
OP_BitwiseXor = 198
OP_BitwiseAnd = 199
OP_ControlBarrier = 224
OP_CONTROL_BARRIER = 224
OP_Phi = 245
OP_PHI = 245
OP_LoopMerge = 246
OP_LOOP_MERGE = 246
OP_SelectionMerge = 247
OP_SELECTION_MERGE = 247
OP_Label = 248
OP_LABEL = 248
OP_Branch = 249
OP_BRANCH = 249
OP_BranchConditional = 250
OP_BRANCH_CONDITIONAL = 250
OP_Return = 253
OP_RETURN = 253

# Storage Classes
SC_UNIFORM_CONSTANT = 0
SC_INPUT = 1
SC_UNIFORM = 2
SC_WORKGROUP = 4
SC_FUNCTION = 7
SC_PUSH_CONSTANT = 9

# Decorations
DEC_BLOCK = 2
DEC_BUFFER_BLOCK = 3
DEC_ARRAY_STRIDE = 6
DEC_BUILTIN = 11
DEC_BINDING = 33
DEC_DESCRIPTOR_SET = 34
DEC_OFFSET = 35

# BuiltIns
BI_WORKGROUP_ID = 26
BI_LOCAL_INVOCATION_ID = 27
BI_GLOBAL_INVOCATION_ID = 28

# GLSL.std.450 extended instructions
GLSL_SABS = 5
GLSL_UMIN = 38
GLSL_SMIN = 39
GLSL_UMAX = 41
GLSL_SMAX = 42
GLSL_SCLAMP = 45


class SpvAsm:
    """Structured SPIR-V 1.0 binary assembler with automatic SSA/variable placement."""

    def __init__(self, local_size: Tuple[int, int, int] = (64, 1, 1)) -> None:
        self._next_id = 1
        self.local_size = local_size
        self.glsl_id = self.alloc_id()

        self.annotations: List[List[int]] = []
        self.types_and_consts: List[List[int]] = []
        self.globals_list: List[List[int]] = []
        self.func_vars: List[List[int]] = []
        self.code: List[List[int]] = []
        self.inputs_in_entry: List[int] = []

        self.const_cache: Dict[Tuple[int, int], int] = {}
        self.ptr_cache: Dict[Tuple[int, int], int] = {}
        self.arr_cache: Dict[Tuple[int, int], int] = {}
        self.vec_cache: Dict[Tuple[int, int], int] = {}
        self.rt_arr_cache: Dict[int, int] = {}

        # Core types
        self.t_void = self.alloc_id()
        self.t_bool = self.alloc_id()
        self.t_u32 = self.alloc_id()
        self.t_i32 = self.alloc_id()
        self.t_fn_void = self.alloc_id()
        self.types_and_consts.append([OP_TYPE_VOID, self.t_void])
        self.types_and_consts.append([OP_TYPE_BOOL, self.t_bool])
        self.types_and_consts.append([OP_TYPE_INT, self.t_u32, 32, 0])
        self.types_and_consts.append([OP_TYPE_INT, self.t_i32, 32, 1])
        self.types_and_consts.append([OP_TYPE_FUNCTION, self.t_fn_void, self.t_void])

        self.t_vu3 = self.vec_type(self.t_u32, 3)
        self.t_p_in_vu3 = self.ptr_type(SC_INPUT, self.t_vu3)
        self.t_p_in_u32 = self.ptr_type(SC_INPUT, self.t_u32)

        # Pair struct { uint32 lo, uint32 hi } for UMulExtended / IAddCarry / ISubBorrow / 64-bit ops
        self.t_u32_pair = self.alloc_id()
        self.types_and_consts.append([OP_TYPE_STRUCT, self.t_u32_pair, self.t_u32, self.t_u32])

        # Signed MulExtended struct { int32 lo, int32 hi }
        self.t_smul_pair = self.alloc_id()
        self.types_and_consts.append([OP_TYPE_STRUCT, self.t_smul_pair, self.t_i32, self.t_i32])

        # Common BuiltIn inputs
        self.v_gid = self._builtin_input(BI_GLOBAL_INVOCATION_ID)
        self.v_lid = self._builtin_input(BI_LOCAL_INVOCATION_ID)
        self.v_wgid = self._builtin_input(BI_WORKGROUP_ID)

        self.main_id = self.alloc_id()
        self.entry_label = self.new_label()

    def alloc_id(self) -> int:
        i = self._next_id
        self._next_id += 1
        return i

    def new_label(self) -> int:
        return self.alloc_id()

    def emit(self, words: List[int]) -> None:
        self.code.append(words)

    def label(self, lid: Optional[int] = None) -> int:
        l = lid if lid is not None else self.new_label()
        self.emit([OP_LABEL, l])
        return l

    def branch(self, target: int) -> None:
        self.emit([OP_BRANCH, target])

    def branch_cond(self, cond: int, t_lbl: int, f_lbl: int, merge: Optional[int] = None) -> None:
        if merge is not None:
            self.emit([OP_SELECTION_MERGE, merge, 0])
        self.emit([OP_BRANCH_CONDITIONAL, cond, t_lbl, f_lbl])

    def loop_merge(self, merge: int, cont: int, ctrl: int = 0) -> None:
        self.emit([OP_LOOP_MERGE, merge, cont, ctrl])

    def sel_merge(self, merge: int) -> None:
        self.emit([OP_SELECTION_MERGE, merge, 0])

    def vec_type(self, elem: int, count: int) -> int:
        key = (elem, count)
        if key not in self.vec_cache:
            tid = self.alloc_id()
            self.types_and_consts.append([OP_TYPE_VECTOR, tid, elem, count])
            self.vec_cache[key] = tid
        return self.vec_cache[key]

    def ptr_type(self, sc: int, pointee: int) -> int:
        key = (sc, pointee)
        if key not in self.ptr_cache:
            tid = self.alloc_id()
            self.types_and_consts.append([OP_TYPE_POINTER, tid, sc, pointee])
            self.ptr_cache[key] = tid
        return self.ptr_cache[key]

    def u32(self, val: int) -> int:
        v = val & 0xFFFFFFFF
        key = (self.t_u32, v)
        if key not in self.const_cache:
            cid = self.alloc_id()
            self.types_and_consts.append([OP_CONSTANT, self.t_u32, cid, v])
            self.const_cache[key] = cid
        return self.const_cache[key]

    def i32(self, val: int) -> int:
        v = val & 0xFFFFFFFF
        key = (self.t_i32, v)
        if key not in self.const_cache:
            cid = self.alloc_id()
            self.types_and_consts.append([OP_CONSTANT, self.t_i32, cid, v])
            self.const_cache[key] = cid
        return self.const_cache[key]

    def arr_type(self, elem: int, length: int) -> int:
        key = (elem, length)
        if key not in self.arr_cache:
            c_len = self.u32(length)
            tid = self.alloc_id()
            self.types_and_consts.append([OP_TYPE_ARRAY, tid, elem, c_len])
            self.arr_cache[key] = tid
        return self.arr_cache[key]

    def rt_u32_array(self) -> int:
        if self.t_u32 not in self.rt_arr_cache:
            tid = self.alloc_id()
            self.types_and_consts.append([OP_TYPE_RUNTIME_ARRAY, tid, self.t_u32])
            self.annotations.append([OP_DECORATE, tid, DEC_ARRAY_STRIDE, 4])
            self.rt_arr_cache[self.t_u32] = tid
        return self.rt_arr_cache[self.t_u32]

    def declare_ssbo_u32(self, binding: int) -> int:
        arr_t = self.rt_u32_array()
        st_t = self.alloc_id()
        self.types_and_consts.append([OP_TYPE_STRUCT, st_t, arr_t])
        self.annotations.append([OP_DECORATE, st_t, DEC_BUFFER_BLOCK])
        self.annotations.append([OP_MEMBER_DECORATE, st_t, 0, DEC_OFFSET, 0])
        ptr_t = self.ptr_type(SC_UNIFORM, st_t)
        var_id = self.alloc_id()
        self.globals_list.append([OP_VARIABLE, ptr_t, var_id, SC_UNIFORM])
        self.annotations.append([OP_DECORATE, var_id, DEC_DESCRIPTOR_SET, 0])
        self.annotations.append([OP_DECORATE, var_id, DEC_BINDING, binding])
        return var_id

    def declare_push_constants_u32(self, count: int) -> int:
        c_len = self.u32(count)
        arr_t = self.alloc_id()
        self.types_and_consts.append([OP_TYPE_ARRAY, arr_t, self.t_u32, c_len])
        self.annotations.append([OP_DECORATE, arr_t, DEC_ARRAY_STRIDE, 4])
        st_t = self.alloc_id()
        self.types_and_consts.append([OP_TYPE_STRUCT, st_t, arr_t])
        self.annotations.append([OP_DECORATE, st_t, DEC_BLOCK])
        self.annotations.append([OP_MEMBER_DECORATE, st_t, 0, DEC_OFFSET, 0])
        ptr_t = self.ptr_type(SC_PUSH_CONSTANT, st_t)
        var_id = self.alloc_id()
        self.globals_list.append([OP_VARIABLE, ptr_t, var_id, SC_PUSH_CONSTANT])
        return var_id

    def declare_shared_array(self, elem_t: int, count: int) -> Tuple[int, int]:
        arr_t = self.arr_type(elem_t, count)
        ptr_t = self.ptr_type(SC_WORKGROUP, arr_t)
        var_id = self.alloc_id()
        self.globals_list.append([OP_VARIABLE, ptr_t, var_id, SC_WORKGROUP])
        return var_id, self.ptr_type(SC_WORKGROUP, elem_t)

    def _builtin_input(self, bi: int) -> int:
        var_id = self.alloc_id()
        self.globals_list.append([OP_VARIABLE, self.t_p_in_vu3, var_id, SC_INPUT])
        self.annotations.append([OP_DECORATE, var_id, DEC_BUILTIN, bi])
        self.inputs_in_entry.append(var_id)
        return var_id

    def local_var(self, elem_t: int, init_val: Optional[int] = None) -> int:
        ptr_t = self.ptr_type(SC_FUNCTION, elem_t)
        vid = self.alloc_id()
        if init_val is not None:
            self.func_vars.append([OP_VARIABLE, ptr_t, vid, SC_FUNCTION, init_val])
        else:
            self.func_vars.append([OP_VARIABLE, ptr_t, vid, SC_FUNCTION])
        return vid

    def load_var(self, elem_t: int, var_id: int) -> int:
        r = self.alloc_id()
        self.emit([OP_LOAD, elem_t, r, var_id])
        return r

    def store_var(self, var_id: int, val_id: int) -> None:
        self.emit([OP_STORE, var_id, val_id])

    def load_builtin_comp(self, builtin_var: int, comp: int) -> int:
        p = self.alloc_id()
        r = self.alloc_id()
        self.emit([OP_ACCESS_CHAIN, self.t_p_in_u32, p, builtin_var, self.u32(comp)])
        self.emit([OP_LOAD, self.t_u32, r, p])
        return r

    def load_pc(self, pc_var: int, idx: int) -> int:
        ptr_t = self.ptr_type(SC_PUSH_CONSTANT, self.t_u32)
        p = self.alloc_id()
        r = self.alloc_id()
        self.emit([OP_ACCESS_CHAIN, ptr_t, p, pc_var, self.u32(0), self.u32(idx)])
        self.emit([OP_LOAD, self.t_u32, r, p])
        return r

    def load_ssbo(self, ssbo_var: int, idx_u32: int) -> int:
        ptr_t = self.ptr_type(SC_UNIFORM, self.t_u32)
        p = self.alloc_id()
        r = self.alloc_id()
        self.emit([OP_ACCESS_CHAIN, ptr_t, p, ssbo_var, self.u32(0), idx_u32])
        self.emit([OP_LOAD, self.t_u32, r, p])
        return r

    def store_ssbo(self, ssbo_var: int, idx_u32: int, val_u32: int) -> None:
        ptr_t = self.ptr_type(SC_UNIFORM, self.t_u32)
        p = self.alloc_id()
        self.emit([OP_ACCESS_CHAIN, ptr_t, p, ssbo_var, self.u32(0), idx_u32])
        self.emit([OP_STORE, p, val_u32])

    def load_shared(self, sh_var: int, sh_ptr_t: int, elem_t: int, idx_u32: int) -> int:
        p = self.alloc_id()
        r = self.alloc_id()
        self.emit([OP_ACCESS_CHAIN, sh_ptr_t, p, sh_var, idx_u32])
        self.emit([OP_LOAD, elem_t, r, p])
        return r

    def store_shared(self, sh_var: int, sh_ptr_t: int, idx_u32: int, val: int) -> None:
        p = self.alloc_id()
        self.emit([OP_ACCESS_CHAIN, sh_ptr_t, p, sh_var, idx_u32])
        self.emit([OP_STORE, p, val])

    def op2(self, opcode: int, res_t: int, a: int, b: int) -> int:
        r = self.alloc_id()
        self.emit([opcode, res_t, r, a, b])
        return r

    def op1(self, opcode: int, res_t: int, a: int) -> int:
        r = self.alloc_id()
        self.emit([opcode, res_t, r, a])
        return r

    def glsl1(self, inst: int, res_t: int, a: int) -> int:
        r = self.alloc_id()
        self.emit([OP_EXT_INST, res_t, r, self.glsl_id, inst, a])
        return r

    def glsl2(self, inst: int, res_t: int, a: int, b: int) -> int:
        r = self.alloc_id()
        self.emit([OP_EXT_INST, res_t, r, self.glsl_id, inst, a, b])
        return r

    def glsl3(self, inst: int, res_t: int, a: int, b: int, c: int) -> int:
        r = self.alloc_id()
        self.emit([OP_EXT_INST, res_t, r, self.glsl_id, inst, a, b, c])
        return r

    def select(self, res_t: int, cond: int, a: int, b: int) -> int:
        r = self.alloc_id()
        self.emit([OP_SELECT, res_t, r, cond, a, b])
        return r

    def extract(self, res_t: int, comp_val: int, idx: int) -> int:
        r = self.alloc_id()
        self.emit([OP_COMPOSITE_EXTRACT, res_t, r, comp_val, idx])
        return r

    def phi(self, res_t: int, *pairs: Tuple[int, int]) -> int:
        r = self.alloc_id()
        words = [OP_PHI, res_t, r]
        for v, b in pairs:
            words.extend([v, b])
        self.emit(words)
        return r

    def barrier_workgroup(self) -> None:
        self.emit([OP_CONTROL_BARRIER, self.u32(2), self.u32(2), self.u32(0x108)])

    # Typed shorthand helpers
    def uadd(self, a: int, b: int) -> int: return self.op2(OP_IAdd, self.t_u32, a, b)
    def usub(self, a: int, b: int) -> int: return self.op2(OP_ISub, self.t_u32, a, b)
    def umul(self, a: int, b: int) -> int: return self.op2(OP_IMul, self.t_u32, a, b)
    def udiv(self, a: int, b: int) -> int: return self.op2(OP_UDiv, self.t_u32, a, b)
    def umod(self, a: int, b: int) -> int: return self.op2(OP_UMod, self.t_u32, a, b)
    def ushl(self, a: int, b: int) -> int: return self.op2(OP_ShiftLeftLogical, self.t_u32, a, b)
    def ushr(self, a: int, b: int) -> int: return self.op2(OP_ShiftRightLogical, self.t_u32, a, b)
    def uand(self, a: int, b: int) -> int: return self.op2(OP_BitwiseAnd, self.t_u32, a, b)
    def uor(self, a: int, b: int) -> int: return self.op2(OP_BitwiseOr, self.t_u32, a, b)
    def uxor(self, a: int, b: int) -> int: return self.op2(OP_BitwiseXor, self.t_u32, a, b)
    def umin(self, a: int, b: int) -> int: return self.glsl2(GLSL_UMIN, self.t_u32, a, b)
    def umax(self, a: int, b: int) -> int: return self.glsl2(GLSL_UMAX, self.t_u32, a, b)

    def iadd(self, a: int, b: int) -> int: return self.op2(OP_IAdd, self.t_i32, a, b)
    def isub(self, a: int, b: int) -> int: return self.op2(OP_ISub, self.t_i32, a, b)
    def imul(self, a: int, b: int) -> int: return self.op2(OP_IMul, self.t_i32, a, b)
    def ishl(self, a: int, b: int) -> int: return self.op2(OP_ShiftLeftLogical, self.t_i32, a, b)
    def isra(self, a: int, b: int) -> int: return self.op2(OP_ShiftRightArithmetic, self.t_i32, a, b)
    def ineg(self, a: int) -> int: return self.op1(OP_SNegate, self.t_i32, a)
    def iabs(self, a: int) -> int: return self.glsl1(GLSL_SABS, self.t_i32, a)
    def smin(self, a: int, b: int) -> int: return self.glsl2(GLSL_SMIN, self.t_i32, a, b)
    def smax(self, a: int, b: int) -> int: return self.glsl2(GLSL_SMAX, self.t_i32, a, b)
    def sclamp(self, a: int, lo: int, hi: int) -> int: return self.glsl3(GLSL_SCLAMP, self.t_i32, a, lo, hi)
    def i2u(self, a: int) -> int: return self.op1(OP_BITCAST, self.t_u32, a)
    def u2i(self, a: int) -> int: return self.op1(OP_BITCAST, self.t_i32, a)

    def b_eq(self, a: int, b: int) -> int: return self.op2(OP_IEqual, self.t_bool, a, b)
    def b_ne(self, a: int, b: int) -> int: return self.op2(OP_INotEqual, self.t_bool, a, b)
    def b_ult(self, a: int, b: int) -> int: return self.op2(OP_ULessThan, self.t_bool, a, b)
    def b_ule(self, a: int, b: int) -> int: return self.op2(OP_ULessThanEqual, self.t_bool, a, b)
    def b_ugt(self, a: int, b: int) -> int: return self.op2(OP_UGreaterThan, self.t_bool, a, b)
    def b_uge(self, a: int, b: int) -> int: return self.op2(OP_UGreaterThanEqual, self.t_bool, a, b)
    def b_slt(self, a: int, b: int) -> int: return self.op2(OP_SLessThan, self.t_bool, a, b)
    def b_sgt(self, a: int, b: int) -> int: return self.op2(OP_SGreaterThan, self.t_bool, a, b)
    def b_or(self, a: int, b: int) -> int: return self.op2(OP_LogicalOr, self.t_bool, a, b)
    def b_and(self, a: int, b: int) -> int: return self.op2(OP_LogicalAnd, self.t_bool, a, b)
    def b_not(self, a: int) -> int: return self.op1(OP_LogicalNot, self.t_bool, a)

    # Emulated signed 64-bit arithmetic on (lo: u32, hi: u32)
    def s64_from_i32(self, a: int) -> Tuple[int, int]:
        lo = self.i2u(a)
        hi = self.i2u(self.isra(a, self.i32(31)))
        return lo, hi

    def s64_add(self, a: Tuple[int, int], b: Tuple[int, int]) -> Tuple[int, int]:
        st = self.op2(OP_IAddCarry, self.t_u32_pair, a[0], b[0])
        lo = self.extract(self.t_u32, st, 0)
        carry = self.extract(self.t_u32, st, 1)
        hi = self.uadd(self.uadd(a[1], b[1]), carry)
        return lo, hi

    def s64_sub(self, a: Tuple[int, int], b: Tuple[int, int]) -> Tuple[int, int]:
        st = self.op2(OP_ISubBorrow, self.t_u32_pair, a[0], b[0])
        lo = self.extract(self.t_u32, st, 0)
        borrow = self.extract(self.t_u32, st, 1)
        hi = self.usub(self.usub(a[1], b[1]), borrow)
        return lo, hi

    def s64_mul_const(self, a: Tuple[int, int], k_imm: int) -> Tuple[int, int]:
        kl = self.u32(k_imm & 0xFFFFFFFF)
        st = self.op2(OP_UMulExtended, self.t_u32_pair, a[0], kl)
        lo = self.extract(self.t_u32, st, 0)
        hi_u = self.extract(self.t_u32, st, 1)
        hi = self.uadd(hi_u, self.umul(a[1], kl))
        if k_imm < 0:
            hi = self.usub(hi, a[0])
        return lo, hi

    def s64_smul_i32_const(self, a_i32: int, k_imm: int) -> Tuple[int, int]:
        st = self.op2(OP_SMulExtended, self.t_smul_pair, a_i32, self.i32(k_imm))
        lo = self.i2u(self.extract(self.t_i32, st, 0))
        hi = self.i2u(self.extract(self.t_i32, st, 1))
        return lo, hi

    def s64_shr_imm(self, a: Tuple[int, int], shift: int) -> Tuple[int, int]:
        lo = self.uor(self.ushr(a[0], self.u32(shift)), self.ushl(a[1], self.u32(32 - shift)))
        hi = self.i2u(self.isra(self.u2i(a[1]), self.i32(shift)))
        return lo, hi

    def s64_descale(self, a: Tuple[int, int], shift: int) -> Tuple[int, int]:
        s = self.s64_add(a, (self.u32(1 << (shift - 1)), self.u32(0)))
        return self.s64_shr_imm(s, shift)

    @staticmethod
    def _encode_str(s: str) -> List[int]:
        raw = s.encode("utf-8") + b"\x00"
        while len(raw) % 4 != 0:
            raw += b"\x00"
        return [int.from_bytes(raw[i:i + 4], "little") for i in range(0, len(raw), 4)]

    def build(self) -> List[int]:
        out: List[int] = [SPV_MAGIC, SPV_VERSION_1_0, SPV_GENERATOR, self._next_id, 0]

        def emit_inst(words: List[int]) -> None:
            op = words[0] & 0xFFFF
            out.append((len(words) << 16) | op)
            out.extend(words[1:])

        emit_inst([OP_CAPABILITY, 1])  # Shader
        emit_inst([OP_EXT_INST_IMPORT, self.glsl_id, *self._encode_str("GLSL.std.450")])
        emit_inst([OP_MEMORY_MODEL, 0, 1])  # Logical, GLSL450
        emit_inst([OP_ENTRY_POINT, 5, self.main_id, *self._encode_str("main"), *self.inputs_in_entry])
        emit_inst([OP_EXECUTION_MODE, self.main_id, 17, *self.local_size])  # LocalSize

        for ann in self.annotations:
            emit_inst(ann)
        for tc in self.types_and_consts:
            emit_inst(tc)
        for gv in self.globals_list:
            emit_inst(gv)

        emit_inst([OP_FUNCTION, self.t_void, self.main_id, 0, self.t_fn_void])
        emit_inst([OP_LABEL, self.entry_label])
        for fv in self.func_vars:
            emit_inst(fv)
        for insn in self.code:
            emit_inst(insn)
        emit_inst([OP_FUNCTION_END])
        return out


def validate_spirv(words: List[int], name: str) -> None:
    if len(words) < 5 or words[0] != SPV_MAGIC or words[1] != SPV_VERSION_1_0:
        raise ValueError(f"{name}: bad SPIR-V header")
    bound = words[3]
    idx = 5
    in_fn = False
    first_block = False
    after_var = False
    prev_op = 0
    while idx < len(words):
        hdr = words[idx]
        wc = hdr >> 16
        op = hdr & 0xFFFF
        if wc == 0 or idx + wc > len(words):
            raise ValueError(f"{name}: truncated instruction at word {idx}")
        if op == OP_FUNCTION:
            in_fn = True
            first_block = True
        elif op == OP_FUNCTION_END:
            in_fn = False
        elif in_fn:
            if op == OP_LABEL:
                if not first_block:
                    after_var = True
            elif op == OP_VARIABLE:
                if after_var:
                    raise ValueError(f"{name}: OpVariable outside entry block prologue at {idx}")
            else:
                after_var = True
                if first_block and op not in (OP_VARIABLE,):
                    first_block = False
            if op == OP_BRANCH_CONDITIONAL and prev_op not in (OP_SELECTION_MERGE, OP_LOOP_MERGE):
                raise ValueError(f"{name}: OpBranchConditional without merge at word {idx}")
        prev_op = op
        idx += wc
    if bound <= 1:
        raise ValueError(f"{name}: invalid ID bound")

    # Verify CFG completeness and strict SSA dominance
    i = 5
    defs: Dict[int, int] = {}
    in_fn_d = False
    cur_blk: Optional[int] = None
    entry_blk: Optional[int] = None
    blocks: Dict[int, Dict[str, object]] = {}
    while i < len(words):
        wc = words[i] >> 16
        op = words[i] & 0xFFFF
        inst = words[i:i + wc]
        i += wc
        if op == OP_FUNCTION:
            defs[inst[2]] = 0
            in_fn_d = True
            cur_blk = None
            continue
        if op == OP_FUNCTION_END:
            in_fn_d = False
            continue
        if not in_fn_d:
            if op in (OP_EXT_INST_IMPORT, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33):
                defs[inst[1]] = 0
            elif op in (41, 42, OP_CONSTANT, OP_CONSTANT_COMPOSITE, 45, 46, OP_VARIABLE):
                defs[inst[2]] = 0
            continue
        if op == OP_LABEL:
            cur_blk = inst[1]
            if entry_blk is None:
                entry_blk = cur_blk
            blocks[cur_blk] = {"succ": [], "uses": [], "term": False}
            defs[cur_blk] = 0
        elif cur_blk is not None:
            blk = blocks[cur_blk]
            if op in (OP_LOOP_MERGE, OP_SELECTION_MERGE):
                pass
            elif op == OP_BRANCH:
                blk["succ"].append(inst[1])  # type: ignore[attr-defined]
                blk["term"] = True
            elif op == OP_BRANCH_CONDITIONAL:
                blk["uses"].append((op, inst[1], None))  # type: ignore[attr-defined]
                blk["succ"].extend([inst[2], inst[3]])  # type: ignore[attr-defined]
                blk["term"] = True
            elif op == OP_RETURN:
                blk["term"] = True
            elif op == OP_VARIABLE:
                defs[inst[2]] = cur_blk
                if len(inst) > 4:
                    blk["uses"].append((op, inst[4], None))  # type: ignore[attr-defined]
            elif op == OP_PHI:
                defs[inst[2]] = cur_blk
                for k in range(3, len(inst), 2):
                    blk["uses"].append((op, inst[k], inst[k + 1]))  # type: ignore[attr-defined]
            elif op in (OP_STORE, OP_CONTROL_BARRIER):
                for u in inst[1:]:
                    blk["uses"].append((op, u, None))  # type: ignore[attr-defined]
            else:
                defs[inst[2]] = cur_blk
                if op == OP_COMPOSITE_EXTRACT:
                    blk["uses"].append((op, inst[3], None))  # type: ignore[attr-defined]
                else:
                    start = 5 if op == OP_EXT_INST else 3
                    for u in inst[start:]:
                        blk["uses"].append((op, u, None))  # type: ignore[attr-defined]

    if entry_blk is not None:
        order: List[int] = []
        seen_b: set[int] = set()

        def dfs_cfg(b: int) -> None:
            seen_b.add(b)
            for s in blocks[b]["succ"]:  # type: ignore[attr-defined]
                if s not in seen_b:
                    dfs_cfg(s)
            order.append(b)

        dfs_cfg(entry_blk)
        order.reverse()
        preds: Dict[int, List[int]] = {b: [] for b in order}
        for b in order:
            if not blocks[b]["term"]:
                raise ValueError(f"{name}: block {b} lacks terminator")
            for s in blocks[b]["succ"]:  # type: ignore[attr-defined]
                preds[s].append(b)
        dom: Dict[int, set[int]] = {entry_blk: {entry_blk}}
        all_b = set(order)
        for b in order[1:]:
            dom[b] = set(all_b)
        changed = True
        while changed:
            changed = False
            for b in order[1:]:
                ps = [dom[p] for p in preds[b] if p in dom]
                new_d = (set.intersection(*ps) if ps else set()) | {b}
                if new_d != dom[b]:
                    dom[b] = new_d
                    changed = True
        for b in order:
            for op, u, phi_b in blocks[b]["uses"]:  # type: ignore[attr-defined]
                db = defs.get(u, -1)
                if db == -1:
                    raise ValueError(f"{name}: undefined ID {u} used by op {op} in block {b}")
                if db != 0:
                    chk_b = phi_b if phi_b is not None else b
                    if db not in dom[chk_b]:
                        raise ValueError(f"{name}: SSA dominance violation in block {b}: id {u} defined in {db}")


def _emulate_s64_verify() -> None:
    """Self-test 64-bit two's complement helpers against arbitrary-precision Python ints."""
    def to_u32_pair(v: int) -> Tuple[int, int]:
        return v & 0xFFFFFFFF, (v >> 32) & 0xFFFFFFFF

    def from_u32_pair(lo: int, hi: int) -> int:
        val = ((hi & 0xFFFFFFFF) << 32) | (lo & 0xFFFFFFFF)
        return val - (1 << 64) if (val & (1 << 63)) else val

    for a in (-32768 * 65535, 32767 * 65535, -1, 0, 1, -16384):
        for b in (-32768 * 65535, 100000, -100000, 7, -8):
            pa, pb = to_u32_pair(a), to_u32_pair(b)
            # add
            s = pa[0] + pb[0]
            r_add = from_u32_pair(s & 0xFFFFFFFF, (pa[1] + pb[1] + (s >> 32)) & 0xFFFFFFFF)
            assert r_add == a + b
            # sub
            borrow = 1 if pa[0] < pb[0] else 0
            r_sub = from_u32_pair((pa[0] - pb[0]) & 0xFFFFFFFF, (pa[1] - pb[1] - borrow) & 0xFFFFFFFF)
            assert r_sub == a - b
            # mul_const
            for k in (8192, 4433, -15137, 25172, -20995, -11363):
                uprod = pa[0] * (k & 0xFFFFFFFF)
                lo = uprod & 0xFFFFFFFF
                hi = ((uprod >> 32) + pa[1] * (k & 0xFFFFFFFF) - (pa[0] if k < 0 else 0)) & 0xFFFFFFFF
                assert from_u32_pair(lo, hi) == a * k
                # descale by 11
                ls = lo + 1024
                shi = (hi + (ls >> 32)) & 0xFFFFFFFF
                llo = ls & 0xFFFFFFFF
                shi_s = shi - (1 << 32) if (shi & 0x80000000) else shi
                dlo = ((llo >> 11) | (shi << 21)) & 0xFFFFFFFF
                dhi = (shi_s >> 11) & 0xFFFFFFFF
                assert from_u32_pair(dlo, dhi) == ((a * k + 1024) >> 11)
    for v in (-129, -1, 0, 127, 128, 256, -100000, 100000):
        lo128, hi128 = to_u32_pair(v + 128)
        hi_i = hi128 - (1 << 32) if (hi128 & 0x80000000) else hi128
        is_neg = hi_i < 0
        is_big = (hi_i > 0) or (lo128 > 255)
        c = 255 if is_big else lo128
        res = 0 if is_neg else c
        assert res == max(0, min(255, v + 128))


def build_idct_shader() -> List[int]:
    asm = SpvAsm((64, 1, 1))
    b_coeffs = asm.declare_ssbo_u32(0)
    b_quants = asm.declare_ssbo_u32(1)
    b_planar = asm.declare_ssbo_u32(2)
    pc = asm.declare_push_constants_u32(8)

    # Shared memory: 8 blocks * 8 rows * stride 9 -> 576 ints each for lo, hi, plus 8 wide flags
    sh_lo, pt_sh_lo = asm.declare_shared_array(asm.t_i32, 576)
    sh_hi, pt_sh_hi = asm.declare_shared_array(asm.t_i32, 576)
    sh_flag, pt_sh_flag = asm.declare_shared_array(asm.t_u32, 8)

    wgid_x = asm.load_builtin_comp(asm.v_wgid, 0)
    lid_x = asm.load_builtin_comp(asm.v_lid, 0)
    slot = asm.ushr(lid_x, asm.u32(3))
    lane = asm.uand(lid_x, asm.u32(7))

    pc_c_off = asm.load_pc(pc, 0)
    pc_q_off = asm.load_pc(pc, 1)
    pc_o_off = asm.load_pc(pc, 2)
    pc_bh = asm.load_pc(pc, 3)
    pc_mbh = asm.load_pc(pc, 4)
    pc_bv = asm.load_pc(pc, 5)
    pc_dct = asm.load_pc(pc, 6)

    block_idx = asm.uadd(asm.umul(wgid_x, asm.u32(8)), slot)
    total_blocks = asm.umul(pc_bh, pc_bv)
    active = asm.b_ult(block_idx, total_blocks)
    bx = asm.umod(block_idx, asm.umax(pc_bh, asm.u32(1)))
    by = asm.udiv(block_idx, asm.umax(pc_bh, asm.u32(1)))
    is_dct4 = asm.b_eq(pc_dct, asm.u32(4))
    sh_base = asm.umul(slot, asm.u32(72))

    # Clear per-slot wide flag cleanly on lane 0
    is_l0 = asm.b_eq(lane, asm.u32(0))
    l_clr_t, l_clr_m = asm.new_label(), asm.new_label()
    asm.branch_cond(is_l0, l_clr_t, l_clr_m, l_clr_m)
    asm.label(l_clr_t)
    asm.store_shared(sh_flag, pt_sh_flag, slot, asm.u32(0))
    asm.branch(l_clr_m)
    asm.label(l_clr_m)
    asm.barrier_workgroup()

    def loeffler_32(vals: List[int], shift: int) -> List[int]:
        i0, i1, i2, i3, i4, i5, i6, i7 = vals
        bias = asm.i32(1 << (shift - 1))
        sh_c = asm.i32(shift)
        z = asm.imul(asm.iadd(i2, i6), asm.i32(4433))
        e2 = asm.isub(z, asm.imul(i6, asm.i32(15137)))
        e3 = asm.iadd(z, asm.imul(i2, asm.i32(6270)))
        e0 = asm.imul(asm.iadd(i0, i4), asm.i32(8192))
        e1 = asm.imul(asm.isub(i0, i4), asm.i32(8192))
        z1 = asm.imul(asm.iadd(i7, i1), asm.i32(-7373))
        z2 = asm.imul(asm.iadd(i5, i3), asm.i32(-20995))
        p = asm.iadd(i7, i3)
        q = asm.iadd(i5, i1)
        z5 = asm.imul(asm.iadd(p, q), asm.i32(9633))
        z3 = asm.isub(z5, asm.imul(p, asm.i32(16069)))
        z4 = asm.isub(z5, asm.imul(q, asm.i32(3196)))
        o0 = asm.iadd(asm.iadd(asm.imul(i7, asm.i32(2446)), z1), z3)
        o1 = asm.iadd(asm.iadd(asm.imul(i5, asm.i32(16819)), z2), z4)
        o2 = asm.iadd(asm.iadd(asm.imul(i3, asm.i32(25172)), z2), z3)
        o3 = asm.iadd(asm.iadd(asm.imul(i1, asm.i32(12299)), z1), z4)
        ep0 = asm.iadd(e0, e3)
        em0 = asm.isub(e0, e3)
        ep1 = asm.iadd(e1, e2)
        em1 = asm.isub(e1, e2)
        return [
            asm.isra(asm.iadd(asm.iadd(ep0, o3), bias), sh_c),
            asm.isra(asm.iadd(asm.iadd(ep1, o2), bias), sh_c),
            asm.isra(asm.iadd(asm.iadd(em1, o1), bias), sh_c),
            asm.isra(asm.iadd(asm.iadd(em0, o0), bias), sh_c),
            asm.isra(asm.iadd(asm.isub(em0, o0), bias), sh_c),
            asm.isra(asm.iadd(asm.isub(em1, o1), bias), sh_c),
            asm.isra(asm.iadd(asm.isub(ep1, o2), bias), sh_c),
            asm.isra(asm.iadd(asm.isub(ep0, o3), bias), sh_c),
        ]

    def reduced4_32(vals: List[int], shift: int) -> List[int]:
        a0, a1, a2, a3, _a4, a5, a6, a7 = vals
        bias = asm.i32(1 << (shift - 1))
        sh_c = asm.i32(shift)
        dc = asm.iadd(asm.imul(a0, asm.i32(16384)), bias)
        even = asm.isub(asm.imul(a2, asm.i32(15137)), asm.imul(a6, asm.i32(6270)))
        inner = asm.iadd(
            asm.isub(asm.imul(a1, asm.i32(8697)), asm.imul(a3, asm.i32(17799))),
            asm.isub(asm.imul(a5, asm.i32(11893)), asm.imul(a7, asm.i32(1730))),
        )
        outer = asm.iadd(
            asm.iadd(asm.imul(a1, asm.i32(20995)), asm.imul(a3, asm.i32(7373))),
            asm.isub(asm.imul(a5, asm.i32(-4926)), asm.imul(a7, asm.i32(4176))),
        )
        plus = asm.iadd(dc, even)
        minus = asm.isub(dc, even)
        return [
            asm.isra(asm.iadd(plus, outer), sh_c),
            asm.isra(asm.iadd(minus, inner), sh_c),
            asm.isra(asm.isub(minus, inner), sh_c),
            asm.isra(asm.isub(plus, outer), sh_c),
        ]

    def loeffler_64(vals: List[Tuple[int, int]], shift: int) -> List[Tuple[int, int]]:
        i0, i1, i2, i3, i4, i5, i6, i7 = vals
        z = asm.s64_mul_const(asm.s64_add(i2, i6), 4433)
        e2 = asm.s64_sub(z, asm.s64_mul_const(i6, 15137))
        e3 = asm.s64_add(z, asm.s64_mul_const(i2, 6270))
        e0 = asm.s64_mul_const(asm.s64_add(i0, i4), 8192)
        e1 = asm.s64_mul_const(asm.s64_sub(i0, i4), 8192)
        z1 = asm.s64_mul_const(asm.s64_add(i7, i1), -7373)
        z2 = asm.s64_mul_const(asm.s64_add(i5, i3), -20995)
        p = asm.s64_add(i7, i3)
        q = asm.s64_add(i5, i1)
        z5 = asm.s64_mul_const(asm.s64_add(p, q), 9633)
        z3 = asm.s64_sub(z5, asm.s64_mul_const(p, 16069))
        z4 = asm.s64_sub(z5, asm.s64_mul_const(q, 3196))
        o0 = asm.s64_add(asm.s64_add(asm.s64_mul_const(i7, 2446), z1), z3)
        o1 = asm.s64_add(asm.s64_add(asm.s64_mul_const(i5, 16819), z2), z4)
        o2 = asm.s64_add(asm.s64_add(asm.s64_mul_const(i3, 25172), z2), z3)
        o3 = asm.s64_add(asm.s64_add(asm.s64_mul_const(i1, 12299), z1), z4)
        ep0 = asm.s64_add(e0, e3)
        em0 = asm.s64_sub(e0, e3)
        ep1 = asm.s64_add(e1, e2)
        em1 = asm.s64_sub(e1, e2)
        return [
            asm.s64_descale(asm.s64_add(ep0, o3), shift),
            asm.s64_descale(asm.s64_add(ep1, o2), shift),
            asm.s64_descale(asm.s64_add(em1, o1), shift),
            asm.s64_descale(asm.s64_add(em0, o0), shift),
            asm.s64_descale(asm.s64_sub(em0, o0), shift),
            asm.s64_descale(asm.s64_sub(em1, o1), shift),
            asm.s64_descale(asm.s64_sub(ep1, o2), shift),
            asm.s64_descale(asm.s64_sub(ep0, o3), shift),
        ]

    def reduced4_64(vals: List[Tuple[int, int]], shift: int) -> List[Tuple[int, int]]:
        a0, a1, a2, a3, _a4, a5, a6, a7 = vals
        dc = asm.s64_mul_const(a0, 16384)
        even = asm.s64_sub(asm.s64_mul_const(a2, 15137), asm.s64_mul_const(a6, 6270))
        inner = asm.s64_add(
            asm.s64_sub(asm.s64_mul_const(a1, 8697), asm.s64_mul_const(a3, 17799)),
            asm.s64_sub(asm.s64_mul_const(a5, 11893), asm.s64_mul_const(a7, 1730)),
        )
        outer = asm.s64_add(
            asm.s64_add(asm.s64_mul_const(a1, 20995), asm.s64_mul_const(a3, 7373)),
            asm.s64_sub(asm.s64_mul_const(a5, -4926), asm.s64_mul_const(a7, 4176)),
        )
        plus = asm.s64_add(dc, even)
        minus = asm.s64_sub(dc, even)
        return [
            asm.s64_descale(asm.s64_add(plus, outer), shift),
            asm.s64_descale(asm.s64_add(minus, inner), shift),
            asm.s64_descale(asm.s64_sub(minus, inner), shift),
            asm.s64_descale(asm.s64_sub(plus, outer), shift),
        ]

    # Pass 1 (only when active)
    l_p1_act, l_p1_done = asm.new_label(), asm.new_label()
    asm.branch_cond(active, l_p1_act, l_p1_done, l_p1_done)
    asm.label(l_p1_act)

    src_blk = asm.uadd(asm.umul(by, pc_mbh), bx)
    blk_word_off = asm.uadd(pc_c_off, asm.umul(src_blk, asm.u32(32)))
    lane_half = asm.ushr(lane, asm.u32(1))
    odd_lane = asm.uand(lane, asm.u32(1))
    shift_r = asm.umul(odd_lane, asm.u32(16))
    shift_l = asm.usub(asm.u32(16), shift_r)

    raw_c: List[int] = []
    raw_q: List[int] = []
    for r in range(8):
        w_idx_c = asm.uadd(blk_word_off, asm.uadd(asm.u32(r * 4), lane_half))
        w_idx_q = asm.uadd(pc_q_off, asm.uadd(asm.u32(r * 4), lane_half))
        wc = asm.load_ssbo(b_coeffs, w_idx_c)
        wq = asm.load_ssbo(b_quants, w_idx_q)
        c_val = asm.isra(asm.u2i(asm.ushl(wc, shift_l)), asm.i32(16))
        q_val = asm.u2i(asm.uand(asm.ushr(wq, shift_r), asm.u32(0xFFFF)))
        raw_c.append(c_val)
        raw_q.append(q_val)

    # Check if wide input (any q >= 32768 or abs(c * q) > 16383). Notice c in [-32768, 32767], q in [0, 65535].
    # Use SMulExtended(c, q) or separate low check: abs(c * q) > 16383 iff s64 != fits! Actually wait:
    # if abs(c) <= 16383 and q <= 16383? No, just compute exact 64-bit product ONLY if max(|c|) * max(q) risk, OR
    # fast exact check: c * q in 32-bit NEVER overflows signed int32! Because |c| <= 32768 and 0 <= q <= 65535 =>
    # 32768 * 65535 = 2,147,450,880 <= 2,147,483,647 (INT32_MAX) and -32768 * 65535 = -2,147,450,880 >= INT32_MIN!!
    deq32 = [asm.imul(raw_c[r], raw_q[r]) for r in range(8)]
    max_deq = asm.iabs(deq32[0])
    for r in range(1, 8):
        max_deq = asm.smax(max_deq, asm.iabs(deq32[r]))
    need_wide_p1 = asm.b_sgt(max_deq, asm.i32(8191))

    l_w1, l_n1, l_m1 = asm.new_label(), asm.new_label(), asm.new_label()
    asm.branch_cond(need_wide_p1, l_w1, l_n1, l_m1)

    # Narrow Pass 1 (always sign-extend into sh_hi in case another lane triggers wide Pass 1)
    asm.label(l_n1)
    l_n1_d4, l_n1_d8, l_n1_m = asm.new_label(), asm.new_label(), asm.new_label()
    asm.branch_cond(is_dct4, l_n1_d4, l_n1_d8, l_n1_m)

    asm.label(l_n1_d4)
    p1_n4 = reduced4_32(deq32, 12)
    for r in range(4):
        idx = asm.uadd(sh_base, asm.uadd(asm.u32(r * 9), lane))
        asm.store_shared(sh_lo, pt_sh_lo, idx, p1_n4[r])
        asm.store_shared(sh_hi, pt_sh_hi, idx, asm.isra(p1_n4[r], asm.i32(31)))
    asm.branch(l_n1_m)

    asm.label(l_n1_d8)
    p1_n8 = loeffler_32(deq32, 11)
    for r in range(8):
        idx = asm.uadd(sh_base, asm.uadd(asm.u32(r * 9), lane))
        asm.store_shared(sh_lo, pt_sh_lo, idx, p1_n8[r])
        asm.store_shared(sh_hi, pt_sh_hi, idx, asm.isra(p1_n8[r], asm.i32(31)))
    asm.branch(l_n1_m)

    asm.label(l_n1_m)
    asm.branch(l_m1)

    # Wide Pass 1 (exact 64-bit)
    asm.label(l_w1)
    asm.store_shared(sh_flag, pt_sh_flag, slot, asm.u32(1))
    deq64 = [asm.s64_from_i32(deq32[r]) for r in range(8)]
    l_w1_d4, l_w1_d8, l_w1_m = asm.new_label(), asm.new_label(), asm.new_label()
    asm.branch_cond(is_dct4, l_w1_d4, l_w1_d8, l_w1_m)

    asm.label(l_w1_d4)
    p1_w4 = reduced4_64(deq64, 12)
    for r in range(4):
        idx = asm.uadd(sh_base, asm.uadd(asm.u32(r * 9), lane))
        asm.store_shared(sh_lo, pt_sh_lo, idx, asm.u2i(p1_w4[r][0]))
        asm.store_shared(sh_hi, pt_sh_hi, idx, asm.u2i(p1_w4[r][1]))
    asm.branch(l_w1_m)

    asm.label(l_w1_d8)
    p1_w8 = loeffler_64(deq64, 11)
    for r in range(8):
        idx = asm.uadd(sh_base, asm.uadd(asm.u32(r * 9), lane))
        asm.store_shared(sh_lo, pt_sh_lo, idx, asm.u2i(p1_w8[r][0]))
        asm.store_shared(sh_hi, pt_sh_hi, idx, asm.u2i(p1_w8[r][1]))
    asm.branch(l_w1_m)

    asm.label(l_w1_m)
    asm.branch(l_m1)

    asm.label(l_m1)
    asm.branch(l_p1_done)
    asm.label(l_p1_done)
    asm.barrier_workgroup()

    # Pass 2 (row = lane, guarded on active && (dct == 8 || lane < 4))
    row_ok = asm.b_and(active, asm.b_or(asm.b_not(is_dct4), asm.b_ult(lane, asm.u32(4))))
    l_p2_act, l_p2_done = asm.new_label(), asm.new_label()
    asm.branch_cond(row_ok, l_p2_act, l_p2_done, l_p2_done)
    asm.label(l_p2_act)

    sh_row_base = asm.uadd(asm.umul(slot, asm.u32(72)), asm.umul(lane, asm.u32(9)))
    in_lo = [asm.load_shared(sh_lo, pt_sh_lo, asm.t_i32, asm.uadd(sh_row_base, asm.u32(k))) for k in range(8)]
    flag_val = asm.load_shared(sh_flag, pt_sh_flag, asm.t_u32, slot)
    max_p2 = asm.iabs(in_lo[0])
    for k in range(1, 8):
        max_p2 = asm.smax(max_p2, asm.iabs(in_lo[k]))
    use_wide_p2 = asm.b_or(asm.b_ne(flag_val, asm.u32(0)), asm.b_sgt(max_p2, asm.i32(8191)))

    l_w2, l_n2, l_m2 = asm.new_label(), asm.new_label(), asm.new_label()
    asm.branch_cond(use_wide_p2, l_w2, l_n2, l_m2)

    def pack_and_store_4x_u8(bytes_u32: List[int], word_idx: int) -> None:
        w = asm.uor(
            asm.uor(bytes_u32[0], asm.ushl(bytes_u32[1], asm.u32(8))),
            asm.uor(asm.ushl(bytes_u32[2], asm.u32(16)), asm.ushl(bytes_u32[3], asm.u32(24))),
        )
        asm.store_ssbo(b_planar, word_idx, w)

    # Narrow Pass 2
    asm.label(l_n2)
    l_n2_d4, l_n2_d8, l_n2_m = asm.new_label(), asm.new_label(), asm.new_label()
    asm.branch_cond(is_dct4, l_n2_d4, l_n2_d8, l_n2_m)

    asm.label(l_n2_d4)
    p2_n4 = reduced4_32(in_lo, 19)
    n4_u8 = [asm.i2u(asm.sclamp(asm.iadd(v, asm.i32(128)), asm.i32(0), asm.i32(255))) for v in p2_n4]
    out_w_d4 = asm.uadd(pc_o_off, asm.uadd(asm.umul(asm.uadd(asm.umul(by, asm.u32(4)), lane), pc_bh), bx))
    pack_and_store_4x_u8(n4_u8, out_w_d4)
    asm.branch(l_n2_m)

    asm.label(l_n2_d8)
    p2_n8 = loeffler_32(in_lo, 18)
    n8_u8 = [asm.i2u(asm.sclamp(asm.iadd(v, asm.i32(128)), asm.i32(0), asm.i32(255))) for v in p2_n8]
    out_w_d8 = asm.uadd(
        pc_o_off,
        asm.uadd(asm.umul(asm.uadd(asm.umul(by, asm.u32(8)), lane), asm.umul(pc_bh, asm.u32(2))), asm.umul(bx, asm.u32(2))),
    )
    pack_and_store_4x_u8(n8_u8[0:4], out_w_d8)
    pack_and_store_4x_u8(n8_u8[4:8], asm.uadd(out_w_d8, asm.u32(1)))
    asm.branch(l_n2_m)

    asm.label(l_n2_m)
    asm.branch(l_m2)

    # Wide Pass 2 (load sh_hi if sh_flag != 0, else sign extend in_lo)
    asm.label(l_w2)
    has_sh_hi = asm.b_ne(flag_val, asm.u32(0))
    in64: List[Tuple[int, int]] = []
    for k in range(8):
        hi_if = asm.load_shared(sh_hi, pt_sh_hi, asm.t_i32, asm.uadd(sh_row_base, asm.u32(k)))
        hi_sex = asm.isra(in_lo[k], asm.i32(31))
        hi_u = asm.i2u(asm.select(asm.t_i32, has_sh_hi, hi_if, hi_sex))
        in64.append((asm.i2u(in_lo[k]), hi_u))

    def s64_clamp_u8(v: Tuple[int, int]) -> int:
        v128 = asm.s64_add(v, (asm.u32(128), asm.u32(0)))
        hi_i = asm.u2i(v128[1])
        is_neg = asm.b_slt(hi_i, asm.i32(0))
        is_big = asm.b_or(asm.b_sgt(hi_i, asm.i32(0)), asm.b_ugt(v128[0], asm.u32(255)))
        c = asm.select(asm.t_u32, is_big, asm.u32(255), v128[0])
        return asm.select(asm.t_u32, is_neg, asm.u32(0), c)

    l_w2_d4, l_w2_d8, l_w2_m = asm.new_label(), asm.new_label(), asm.new_label()
    asm.branch_cond(is_dct4, l_w2_d4, l_w2_d8, l_w2_m)

    asm.label(l_w2_d4)
    p2_w4 = reduced4_64(in64, 19)
    w4_u8 = [s64_clamp_u8(v) for v in p2_w4]
    out_w_d4_w = asm.uadd(pc_o_off, asm.uadd(asm.umul(asm.uadd(asm.umul(by, asm.u32(4)), lane), pc_bh), bx))
    pack_and_store_4x_u8(w4_u8, out_w_d4_w)
    asm.branch(l_w2_m)

    asm.label(l_w2_d8)
    p2_w8 = loeffler_64(in64, 18)
    w8_u8 = [s64_clamp_u8(v) for v in p2_w8]
    out_w_d8_w = asm.uadd(
        pc_o_off,
        asm.uadd(asm.umul(asm.uadd(asm.umul(by, asm.u32(8)), lane), asm.umul(pc_bh, asm.u32(2))), asm.umul(bx, asm.u32(2))),
    )
    pack_and_store_4x_u8(w8_u8[0:4], out_w_d8_w)
    pack_and_store_4x_u8(w8_u8[4:8], asm.uadd(out_w_d8_w, asm.u32(1)))
    asm.branch(l_w2_m)

    asm.label(l_w2_m)
    asm.branch(l_m2)

    asm.label(l_m2)
    asm.branch(l_p2_done)
    asm.label(l_p2_done)
    asm.emit([OP_RETURN])
    words = asm.build()
    validate_spirv(words, "kIdctIslowSpv")
    return words


def build_color_pack_shader() -> List[int]:
    asm = SpvAsm((64, 1, 1))
    b_planar = asm.declare_ssbo_u32(2)
    b_dst = asm.declare_ssbo_u32(3)
    pc = asm.declare_push_constants_u32(20)

    w_idx = asm.load_builtin_comp(asm.v_gid, 0)
    pc_dst_off = asm.load_pc(pc, 0)
    pc_tot_w = asm.load_pc(pc, 1)
    pc_out_p = asm.load_pc(pc, 2)
    pc_out_w = asm.load_pc(pc, 3)
    pc_out_h = asm.load_pc(pc, 4)
    pc_roi_x = asm.load_pc(pc, 5)
    pc_roi_y = asm.load_pc(pc, 6)
    pc_y_off = asm.load_pc(pc, 7)
    pc_y_p = asm.load_pc(pc, 8)
    pc_cb_off = asm.load_pc(pc, 9)
    pc_cb_p = asm.load_pc(pc, 10)
    pc_cr_off = asm.load_pc(pc, 11)
    pc_cr_p = asm.load_pc(pc, 12)
    pc_cw = asm.load_pc(pc, 13)
    pc_ch = asm.load_pc(pc, 14)
    pc_fmt = asm.load_pc(pc, 15)
    pc_flags = asm.load_pc(pc, 16)
    pc_p1_off = asm.load_pc(pc, 17)
    pc_p1_p = asm.load_pc(pc, 18)
    pc_p2_off = asm.load_pc(pc, 19)

    fancy = asm.b_ne(asm.uand(pc_flags, asm.u32(1)), asm.u32(0))
    h_ratio = asm.uand(asm.ushr(pc_flags, asm.u32(1)), asm.u32(3))
    v_ratio = asm.uand(asm.ushr(pc_flags, asm.u32(3)), asm.u32(3))
    is_gray_src = asm.b_ne(asm.uand(pc_flags, asm.u32(32)), asm.u32(0))
    is_rgb_cs = asm.b_ne(asm.uand(pc_flags, asm.u32(64)), asm.u32(0))

    in_bounds = asm.b_ult(w_idx, pc_tot_w)
    l_go, l_exit = asm.new_label(), asm.new_label()
    asm.branch_cond(in_bounds, l_go, l_exit, l_exit)
    asm.label(l_go)

    # Helper to read 1 uint8 from planar_in
    def read_u8(w_off: int, pitch: int, x: int, y: int) -> int:
        boff = asm.uadd(asm.umul(y, pitch), x)
        w = asm.load_ssbo(b_planar, asm.uadd(w_off, asm.ushr(boff, asm.u32(2))))
        sh = asm.umul(asm.uand(boff, asm.u32(3)), asm.u32(8))
        return asm.uand(asm.ushr(w, sh), asm.u32(0xFF))

    def read_i8(w_off: int, pitch: int, x: int, y: int) -> int:
        return asm.isub(asm.u2i(read_u8(w_off, pitch, x, y)), asm.i32(128))

    # Neighbor helper (phase = 0 -> left/up, 1 -> right/down)
    def neighbor(i: int, ext: int, phase: int) -> int:
        nz = asm.b_ne(i, asm.u32(0))
        dec = asm.select(asm.t_u32, nz, asm.usub(i, asm.u32(1)), asm.u32(0))
        inc = asm.umin(asm.uadd(i, asm.u32(1)), asm.usub(ext, asm.u32(1)))
        return asm.select(asm.t_u32, asm.b_ne(phase, asm.u32(0)), inc, dec)

    # Fancy/Box chroma sample returning centered int32 [-128..127]
    v_res = asm.local_var(asm.t_i32)

    def sample_chroma_i32(w_off: int, pitch: int, gx: int, gy: int) -> int:
        cx = asm.udiv(gx, h_ratio)
        cy = asm.udiv(gy, v_ratio)
        cur = read_i8(w_off, pitch, cx, cy)
        no_up = asm.b_and(asm.b_eq(h_ratio, asm.u32(1)), asm.b_eq(v_ratio, asm.u32(1)))
        narrow_cw = asm.b_and(asm.b_eq(h_ratio, asm.u32(2)), asm.b_ule(pc_cw, asm.u32(2)))
        is_box = asm.b_or(asm.b_not(fancy), asm.b_or(no_up, narrow_cw))

        l_box, l_fc, l_done = asm.new_label(), asm.new_label(), asm.new_label()
        asm.branch_cond(is_box, l_box, l_fc, l_done)

        asm.label(l_box)
        asm.store_var(v_res, cur)
        asm.branch(l_done)

        asm.label(l_fc)
        gx_p = asm.uand(gx, asm.u32(1))
        gy_p = asm.uand(gy, asm.u32(1))
        nx = neighbor(cx, pc_cw, gx_p)
        l_v1, l_v2, l_fm = asm.new_label(), asm.new_label(), asm.new_label()
        asm.branch_cond(asm.b_eq(v_ratio, asm.u32(1)), l_v1, l_v2, l_fm)

        asm.label(l_v1)
        s_v1 = asm.isra(
            asm.iadd(asm.iadd(asm.imul(cur, asm.i32(3)), read_i8(w_off, pitch, nx, cy)),
                     asm.iadd(asm.i32(1), asm.u2i(gx_p))),
            asm.i32(2),
        )
        asm.store_var(v_res, s_v1)
        asm.branch(l_fm)

        asm.label(l_v2)
        ny = neighbor(cy, pc_ch, gy_p)
        center = asm.iadd(asm.imul(cur, asm.i32(3)), read_i8(w_off, pitch, cx, ny))
        l_h1, l_h2, l_hm = asm.new_label(), asm.new_label(), asm.new_label()
        asm.branch_cond(asm.b_eq(h_ratio, asm.u32(1)), l_h1, l_h2, l_hm)

        asm.label(l_h1)
        s_h1 = asm.isra(asm.iadd(center, asm.iadd(asm.i32(1), asm.u2i(gy_p))), asm.i32(2))
        asm.store_var(v_res, s_h1)
        asm.branch(l_hm)

        asm.label(l_h2)
        side = asm.iadd(asm.imul(read_i8(w_off, pitch, nx, cy), asm.i32(3)), read_i8(w_off, pitch, nx, ny))
        s_h2 = asm.isra(
            asm.iadd(asm.iadd(asm.imul(center, asm.i32(3)), side), asm.isub(asm.i32(8), asm.u2i(gx_p))),
            asm.i32(4),
        )
        asm.store_var(v_res, s_h2)
        asm.branch(l_hm)

        asm.label(l_hm)
        asm.branch(l_fm)

        asm.label(l_fm)
        asm.branch(l_done)

        asm.label(l_done)
        return asm.load_var(asm.t_i32, v_res)

    # Pixel evaluation returning R, G, B (u32 each) at active (ox, oy)
    v_rgb_r = asm.local_var(asm.t_u32)
    v_rgb_g = asm.local_var(asm.t_u32)
    v_rgb_b = asm.local_var(asm.t_u32)

    def eval_rgb(ox: int, oy: int) -> Tuple[int, int, int]:
        gx = asm.uadd(pc_roi_x, ox)
        gy = asm.uadd(pc_roi_y, oy)
        yy = read_u8(pc_y_off, pc_y_p, gx, gy)

        l_gray, l_col, l_done = asm.new_label(), asm.new_label(), asm.new_label()
        asm.branch_cond(is_gray_src, l_gray, l_col, l_done)

        asm.label(l_gray)
        asm.store_var(v_rgb_r, yy)
        asm.store_var(v_rgb_g, yy)
        asm.store_var(v_rgb_b, yy)
        asm.branch(l_done)

        asm.label(l_col)
        cb_i = sample_chroma_i32(pc_cb_off, pc_cb_p, gx, gy)
        cr_i = sample_chroma_i32(pc_cr_off, pc_cr_p, gx, gy)
        l_rcs, l_ycs, l_cm = asm.new_label(), asm.new_label(), asm.new_label()
        asm.branch_cond(is_rgb_cs, l_rcs, l_ycs, l_cm)

        asm.label(l_rcs)
        asm.store_var(v_rgb_r, yy)
        asm.store_var(v_rgb_g, asm.i2u(asm.iadd(cb_i, asm.i32(128))))
        asm.store_var(v_rgb_b, asm.i2u(asm.iadd(cr_i, asm.i32(128))))
        asm.branch(l_cm)

        asm.label(l_ycs)
        yy_i = asm.u2i(yy)
        r_i = asm.sclamp(
            asm.iadd(yy_i, asm.isra(asm.iadd(asm.imul(cr_i, asm.i32(91881)), asm.i32(32768)), asm.i32(16))),
            asm.i32(0), asm.i32(255),
        )
        g_i = asm.sclamp(
            asm.iadd(yy_i, asm.isra(asm.iadd(
                asm.iadd(asm.imul(cb_i, asm.i32(-22554)), asm.imul(cr_i, asm.i32(-46802))),
                asm.i32(32768)), asm.i32(16))),
            asm.i32(0), asm.i32(255),
        )
        b_i = asm.sclamp(
            asm.iadd(yy_i, asm.isra(asm.iadd(asm.imul(cb_i, asm.i32(116130)), asm.i32(32768)), asm.i32(16))),
            asm.i32(0), asm.i32(255),
        )
        asm.store_var(v_rgb_r, asm.i2u(r_i))
        asm.store_var(v_rgb_g, asm.i2u(g_i))
        asm.store_var(v_rgb_b, asm.i2u(b_i))
        asm.branch(l_cm)

        asm.label(l_cm)
        asm.branch(l_done)

        asm.label(l_done)
        return (asm.load_var(asm.t_u32, v_rgb_r),
                asm.load_var(asm.t_u32, v_rgb_g),
                asm.load_var(asm.t_u32, v_rgb_b))

    # Fast path for aligned RGBA32/BGRA32: (fmt == 2 || fmt == 3) && (out_pitch & 3) == 0
    is_rgba_bgra = asm.b_or(asm.b_eq(pc_fmt, asm.u32(2)), asm.b_eq(pc_fmt, asm.u32(3)))
    fast_rgba = asm.b_and(is_rgba_bgra, asm.b_eq(asm.uand(pc_out_p, asm.u32(3)), asm.u32(0)))
    l_fast4, l_gen, l_out_done = asm.new_label(), asm.new_label(), asm.new_label()
    asm.branch_cond(fast_rgba, l_fast4, l_gen, l_out_done)

    asm.label(l_fast4)
    p_stride = asm.ushr(pc_out_p, asm.u32(2))
    oy4 = asm.udiv(w_idx, asm.umax(p_stride, asm.u32(1)))
    ox4 = asm.umod(w_idx, asm.umax(p_stride, asm.u32(1)))
    ok4 = asm.b_and(asm.b_ult(oy4, pc_out_h), asm.b_ult(ox4, pc_out_w))
    l_f4_go, l_f4_m = asm.new_label(), asm.new_label()
    asm.branch_cond(ok4, l_f4_go, l_f4_m, l_f4_m)
    asm.label(l_f4_go)
    r4, g4, b4 = eval_rgb(ox4, oy4)
    is_bgr4 = asm.b_eq(pc_fmt, asm.u32(3))
    c0_4 = asm.select(asm.t_u32, is_bgr4, b4, r4)
    c2_4 = asm.select(asm.t_u32, is_bgr4, r4, b4)
    pk4 = asm.uor(
        asm.uor(c0_4, asm.ushl(g4, asm.u32(8))),
        asm.uor(asm.ushl(c2_4, asm.u32(16)), asm.u32(0xFF000000)),
    )
    asm.store_ssbo(b_dst, asm.uadd(pc_dst_off, w_idx), pk4)
    asm.branch(l_f4_m)
    asm.label(l_f4_m)
    asm.branch(l_out_done)

    # General 4-byte loop (RGB24, BGR24, Gray8, PlanarYCbCr8, NV12, NV21, unaligned RGBA/BGRA)
    asm.label(l_gen)
    b_base = asm.umul(w_idx, asm.u32(4))
    is_planar = asm.b_eq(pc_fmt, asm.u32(5))
    is_semi = asm.b_or(asm.b_eq(pc_fmt, asm.u32(6)), asm.b_eq(pc_fmt, asm.u32(7)))
    is_nv21 = asm.b_eq(pc_fmt, asm.u32(7))
    is_gray_fmt = asm.b_eq(pc_fmt, asm.u32(4))
    is_bgr = asm.b_or(asm.b_eq(pc_fmt, asm.u32(1)), asm.b_eq(pc_fmt, asm.u32(3)))
    bpp_3 = asm.b_or(asm.b_eq(pc_fmt, asm.u32(0)), asm.b_eq(pc_fmt, asm.u32(1)))
    bpp = asm.select(asm.t_u32, bpp_3, asm.u32(3),
                     asm.select(asm.t_u32, is_rgba_bgra, asm.u32(4), asm.u32(1)))
    act_row_bytes = asm.umul(pc_out_w, bpp)

    # Cache last packed RGB pixel so RGB24/BGR24 evaluates at most 2 pixels across 4 bytes
    v_cache_ox = asm.local_var(asm.t_u32, asm.u32(0xFFFFFFFF))
    v_cache_oy = asm.local_var(asm.t_u32, asm.u32(0xFFFFFFFF))
    v_cache_r = asm.local_var(asm.t_u32, asm.u32(0))
    v_cache_g = asm.local_var(asm.t_u32, asm.u32(0))
    v_cache_b = asm.local_var(asm.t_u32, asm.u32(0))
    v_out_word = asm.local_var(asm.t_u32, asm.u32(0))
    v_any_act = asm.local_var(asm.t_u32, asm.u32(0))
    v_orig_loaded = asm.local_var(asm.t_u32, asm.u32(0))
    v_orig_word = asm.local_var(asm.t_u32, asm.u32(0))
    v_byte_val = asm.local_var(asm.t_u32, asm.u32(0))
    v_byte_act = asm.local_var(asm.t_u32, asm.u32(0))

    def get_inactive_byte(k_idx: int) -> int:
        loaded = asm.b_ne(asm.load_var(asm.t_u32, v_orig_loaded), asm.u32(0))
        l_ld, l_got = asm.new_label(), asm.new_label()
        asm.branch_cond(asm.b_not(loaded), l_ld, l_got, l_got)
        asm.label(l_ld)
        asm.store_var(v_orig_word, asm.load_ssbo(b_dst, asm.uadd(pc_dst_off, w_idx)))
        asm.store_var(v_orig_loaded, asm.u32(1))
        asm.branch(l_got)
        asm.label(l_got)
        return asm.uand(asm.ushr(asm.load_var(asm.t_u32, v_orig_word), asm.u32(k_idx * 8)), asm.u32(0xFF))

    uv_w = asm.uand(asm.uadd(pc_out_w, asm.u32(1)), asm.u32(0xFFFFFFFE))
    uv_h = asm.ushr(asm.uadd(pc_out_h, asm.u32(1)), asm.u32(1))
    is_y_only_gray = asm.b_and(asm.b_and(is_gray_fmt, is_gray_src), asm.b_true if False else asm.b_eq(asm.u32(0), asm.u32(0)))
    (void_y_g := is_y_only_gray)

    for k in range(4):
        b_cur = asm.uadd(b_base, asm.u32(k))
        asm.store_var(v_byte_act, asm.u32(0))
        asm.store_var(v_byte_val, asm.u32(0))

        l_pl, l_not_pl, l_byte_m = asm.new_label(), asm.new_label(), asm.new_label()
        asm.branch_cond(asm.b_or(is_planar, is_semi), l_pl, l_not_pl, l_byte_m)

        # PlanarYCbCr8 / NV12 / NV21 branch
        asm.label(l_pl)
        in_p0 = asm.b_ult(b_cur, pc_p1_off)
        l_p0, l_p12, l_pm = asm.new_label(), asm.new_label(), asm.new_label()
        asm.branch_cond(in_p0, l_p0, l_p12, l_pm)

        asm.label(l_p0)
        y0 = asm.udiv(b_cur, asm.umax(pc_out_p, asm.u32(1)))
        x0 = asm.umod(b_cur, asm.umax(pc_out_p, asm.u32(1)))
        ok0 = asm.b_and(asm.b_ult(y0, pc_out_h), asm.b_ult(x0, pc_out_w))
        l_p0_ok, l_p0_m = asm.new_label(), asm.new_label()
        asm.branch_cond(ok0, l_p0_ok, l_p0_m, l_p0_m)
        asm.label(l_p0_ok)
        asm.store_var(v_byte_act, asm.u32(1))
        asm.store_var(v_byte_val, read_u8(pc_y_off, pc_y_p, asm.uadd(pc_roi_x, x0), asm.uadd(pc_roi_y, y0)))
        asm.branch(l_p0_m)
        asm.label(l_p0_m)
        asm.branch(l_pm)

        asm.label(l_p12)
        in_p1 = asm.b_ult(b_cur, pc_p2_off)
        l_p12_pl, l_p12_nv, l_p12_m = asm.new_label(), asm.new_label(), asm.new_label()
        asm.branch_cond(is_planar, l_p12_pl, l_p12_nv, l_p12_m)

        # Planar Cb / Cr planes
        asm.label(l_p12_pl)
        out_cw = asm.select(
            asm.t_u32, asm.b_eq(h_ratio, asm.u32(1)), pc_out_w, asm.ushr(asm.uadd(pc_out_w, asm.u32(1)), asm.u32(1))
        )
        out_ch = asm.select(
            asm.t_u32, asm.b_eq(v_ratio, asm.u32(1)), pc_out_h, asm.ushr(asm.uadd(pc_out_h, asm.u32(1)), asm.u32(1))
        )
        rel_c = asm.select(asm.t_u32, in_p1, asm.usub(b_cur, pc_p1_off), asm.usub(b_cur, pc_p2_off))
        yc = asm.udiv(rel_c, asm.umax(pc_p1_p, asm.u32(1)))
        xc = asm.umod(rel_c, asm.umax(pc_p1_p, asm.u32(1)))
        okc = asm.b_and(asm.b_ult(yc, out_ch), asm.b_ult(xc, out_cw))
        l_pc_ok, l_pc_m = asm.new_label(), asm.new_label()
        asm.branch_cond(okc, l_pc_ok, l_pc_m, l_pc_m)
        asm.label(l_pc_ok)
        asm.store_var(v_byte_act, asm.u32(1))
        w_plane = asm.select(asm.t_u32, in_p1, pc_cb_off, pc_cr_off)
        p_plane = asm.select(asm.t_u32, in_p1, pc_cb_p, pc_cr_p)
        sx_c = asm.uadd(xc, asm.udiv(pc_roi_x, h_ratio))
        sy_c = asm.uadd(yc, asm.udiv(pc_roi_y, v_ratio))
        asm.store_var(v_byte_val, read_u8(w_plane, p_plane, sx_c, sy_c))
        asm.branch(l_pc_m)
        asm.label(l_pc_m)
        asm.branch(l_p12_m)

        # NV12 / NV21 interleaved chroma plane
        asm.label(l_p12_nv)
        l_nv_in, l_nv_m = asm.new_label(), asm.new_label()
        asm.branch_cond(in_p1, l_nv_in, l_nv_m, l_nv_m)
        asm.label(l_nv_in)
        rel_nv = asm.usub(b_cur, pc_p1_off)
        uy = asm.udiv(rel_nv, asm.umax(pc_p1_p, asm.u32(1)))
        ux = asm.umod(rel_nv, asm.umax(pc_p1_p, asm.u32(1)))
        ok_nv = asm.b_and(asm.b_ult(uy, uv_h), asm.b_ult(ux, uv_w))
        l_nv_ok, l_nv_ok_m = asm.new_label(), asm.new_label()
        asm.branch_cond(ok_nv, l_nv_ok, l_nv_ok_m, l_nv_ok_m)
        asm.label(l_nv_ok)
        asm.store_var(v_byte_act, asm.u32(1))
        l_nv_gray, l_nv_col, l_nv_res_m = asm.new_label(), asm.new_label(), asm.new_label()
        asm.branch_cond(is_gray_src, l_nv_gray, l_nv_col, l_nv_res_m)
        asm.label(l_nv_gray)
        asm.store_var(v_byte_val, asm.u32(128))
        asm.branch(l_nv_res_m)
        asm.label(l_nv_col)
        is_cr = asm.b_ne(asm.uxor(asm.uand(ux, asm.u32(1)), asm.select(asm.t_u32, is_nv21, asm.u32(1), asm.u32(0))), asm.u32(0))
        cw_off = asm.select(asm.t_u32, is_cr, pc_cr_off, pc_cb_off)
        cp_p = asm.select(asm.t_u32, is_cr, pc_cr_p, pc_cb_p)
        gx0 = asm.uadd(pc_roi_x, asm.uand(ux, asm.u32(0xFFFFFFFE)))
        gy0 = asm.uadd(pc_roi_y, asm.umul(uy, asm.u32(2)))
        cx0 = asm.udiv(gx0, h_ratio)
        cx1 = asm.umin(asm.udiv(asm.uadd(gx0, asm.u32(1)), h_ratio), asm.usub(pc_cw, asm.u32(1)))
        cy0 = asm.udiv(gy0, v_ratio)
        cy1 = asm.umin(asm.udiv(asm.uadd(gy0, asm.u32(1)), v_ratio), asm.usub(pc_ch, asm.u32(1)))
        s00 = read_u8(cw_off, cp_p, cx0, cy0)
        s10 = read_u8(cw_off, cp_p, cx1, cy0)
        s01 = read_u8(cw_off, cp_p, cx0, cy1)
        s11 = read_u8(cw_off, cp_p, cx1, cy1)
        sum4 = asm.uadd(asm.uadd(s00, s10), asm.uadd(s01, s11))
        asm.store_var(v_byte_val, asm.ushr(asm.uadd(sum4, asm.u32(2)), asm.u32(2)))
        asm.branch(l_nv_res_m)
        asm.label(l_nv_res_m)
        asm.branch(l_nv_ok_m)
        asm.label(l_nv_ok_m)
        asm.branch(l_nv_m)
        asm.label(l_nv_m)
        asm.branch(l_p12_m)

        asm.label(l_p12_m)
        asm.branch(l_pm)
        asm.label(l_pm)
        asm.branch(l_byte_m)

        # Packed formats (RGB24, BGR24, unaligned RGBA/BGRA, Gray8)
        asm.label(l_not_pl)
        oy_k = asm.udiv(b_cur, asm.umax(pc_out_p, asm.u32(1)))
        rem_k = asm.umod(b_cur, asm.umax(pc_out_p, asm.u32(1)))
        ok_pk = asm.b_and(asm.b_ult(oy_k, pc_out_h), asm.b_ult(rem_k, act_row_bytes))
        l_pk_go, l_pk_m = asm.new_label(), asm.new_label()
        asm.branch_cond(ok_pk, l_pk_go, l_pk_m, l_pk_m)

        asm.label(l_pk_go)
        asm.store_var(v_byte_act, asm.u32(1))
        ox_k = asm.udiv(rem_k, bpp)
        ch_k = asm.umod(rem_k, bpp)

        is_ch3 = asm.b_eq(ch_k, asm.u32(3))
        l_alpha, l_pix, l_pk_v_m = asm.new_label(), asm.new_label(), asm.new_label()
        asm.branch_cond(is_ch3, l_alpha, l_pix, l_pk_v_m)

        asm.label(l_alpha)
        asm.store_var(v_byte_val, asm.u32(255))
        asm.branch(l_pk_v_m)

        asm.label(l_pix)
        is_y_gray = asm.b_and(is_gray_fmt, asm.b_not(is_rgb_cs))
        l_y_gray, l_rgb_pix, l_pix_done = asm.new_label(), asm.new_label(), asm.new_label()
        asm.branch_cond(is_y_gray, l_y_gray, l_rgb_pix, l_pix_done)

        asm.label(l_y_gray)
        asm.store_var(v_byte_val, read_u8(pc_y_off, pc_y_p, asm.uadd(pc_roi_x, ox_k), asm.uadd(pc_roi_y, oy_k)))
        asm.branch(l_pix_done)

        asm.label(l_rgb_pix)
        hit = asm.b_and(
            asm.b_eq(ox_k, asm.load_var(asm.t_u32, v_cache_ox)),
            asm.b_eq(oy_k, asm.load_var(asm.t_u32, v_cache_oy)),
        )
        l_miss, l_cached = asm.new_label(), asm.new_label()
        asm.branch_cond(asm.b_not(hit), l_miss, l_cached, l_cached)
        asm.label(l_miss)
        rk, gk, bk = eval_rgb(ox_k, oy_k)
        asm.store_var(v_cache_ox, ox_k)
        asm.store_var(v_cache_oy, oy_k)
        asm.store_var(v_cache_r, rk)
        asm.store_var(v_cache_g, gk)
        asm.store_var(v_cache_b, bk)
        asm.branch(l_cached)
        asm.label(l_cached)

        cr_v = asm.load_var(asm.t_u32, v_cache_r)
        cg_v = asm.load_var(asm.t_u32, v_cache_g)
        cb_v = asm.load_var(asm.t_u32, v_cache_b)
        gray_val = asm.ushr(
            asm.uadd(asm.uadd(asm.umul(cr_v, asm.u32(19595)), asm.umul(cg_v, asm.u32(38470))),
                     asm.uadd(asm.umul(cb_v, asm.u32(7471)), asm.u32(32768))),
            asm.u32(16),
        )
        c0 = asm.select(asm.t_u32, is_bgr, cb_v, cr_v)
        c2 = asm.select(asm.t_u32, is_bgr, cr_v, cb_v)
        ch_sel = asm.select(
            asm.t_u32, asm.b_eq(ch_k, asm.u32(0)), c0,
            asm.select(asm.t_u32, asm.b_eq(ch_k, asm.u32(1)), cg_v, c2),
        )
        asm.store_var(v_byte_val, asm.select(asm.t_u32, is_gray_fmt, gray_val, ch_sel))
        asm.branch(l_pix_done)

        asm.label(l_pix_done)
        asm.branch(l_pk_v_m)

        asm.label(l_pk_v_m)
        asm.branch(l_pk_m)
        asm.label(l_pk_m)
        asm.branch(l_byte_m)

        # Merge byte k into v_out_word
        asm.label(l_byte_m)
        byte_act_b = asm.b_ne(asm.load_var(asm.t_u32, v_byte_act), asm.u32(0))
        l_ba_t, l_ba_f, l_ba_m = asm.new_label(), asm.new_label(), asm.new_label()
        asm.branch_cond(byte_act_b, l_ba_t, l_ba_f, l_ba_m)

        asm.label(l_ba_t)
        asm.store_var(v_any_act, asm.u32(1))
        shifted = asm.ushl(asm.load_var(asm.t_u32, v_byte_val), asm.u32(k * 8))
        asm.store_var(v_out_word, asm.uor(asm.load_var(asm.t_u32, v_out_word), shifted))
        asm.branch(l_ba_m)

        asm.label(l_ba_f)
        inact_b = get_inactive_byte(k)
        shifted_in = asm.ushl(inact_b, asm.u32(k * 8))
        asm.store_var(v_out_word, asm.uor(asm.load_var(asm.t_u32, v_out_word), shifted_in))
        asm.branch(l_ba_m)

        asm.label(l_ba_m)

    any_act_b = asm.b_ne(asm.load_var(asm.t_u32, v_any_act), asm.u32(0))
    l_st, l_st_m = asm.new_label(), asm.new_label()
    asm.branch_cond(any_act_b, l_st, l_st_m, l_st_m)
    asm.label(l_st)
    asm.store_ssbo(b_dst, asm.uadd(pc_dst_off, w_idx), asm.load_var(asm.t_u32, v_out_word))
    asm.branch(l_st_m)
    asm.label(l_st_m)
    asm.branch(l_out_done)

    asm.label(l_out_done)
    asm.branch(l_exit)
    asm.label(l_exit)
    asm.emit([OP_RETURN])
    words = asm.build()
    validate_spirv(words, "kColorPackSpv")
    return words


def format_array(name: str, words: List[int]) -> str:
    lines = [f"inline constexpr uint32_t {name}[{len(words)}] = {{"]
    for i in range(0, len(words), 10):
        chunk = ", ".join(f"0x{w:08x}u" for w in words[i:i + 10])
        comma = "," if i + 10 < len(words) else ""
        lines.append(f"    {chunk}{comma}")
    lines.append("};")
    return "\n".join(lines)


def main() -> int:
    _emulate_s64_verify()
    idct_words = build_idct_shader()
    color_words = build_color_pack_shader()

    repo = pathlib.Path(__file__).resolve().parent.parent
    out_path = repo / "src" / "backends" / "vulkan_compute" / "generated" / "vulkan_decode_spv.hpp"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "// SPDX-License-Identifier: Apache-2.0\n"
        "// Copyright 2026 OpsiClear Research\n"
        "// Generated by scripts/gen_vulkan_spv.py — do not edit by hand.\n\n"
        "#pragma once\n\n"
        "#include <cstdint>\n\n"
        "namespace litejpeg::vulkan_spv {\n\n"
        + format_array("kIdctIslowSpv", idct_words)
        + "\n\n"
        + format_array("kColorPackSpv", color_words)
        + "\n\n} // namespace litejpeg::vulkan_spv\n"
    )
    out_path.write_text(header, encoding="utf-8")
    print(f"Generated {out_path.relative_to(repo).as_posix()}: "
          f"idct={len(idct_words)} words, color={len(color_words)} words")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
