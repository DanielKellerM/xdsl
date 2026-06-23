from dataclasses import dataclass

from xdsl.backend.riscv.lowering import (
    convert_arith_to_riscv,
    convert_arith_to_riscv_snitch,
    convert_func_to_riscv_func,
    convert_memref_to_riscv,
    convert_riscv_scf_to_riscv_cf,
    convert_scf_to_riscv_scf,
    convert_snitch_stream_to_snitch,
)
from xdsl.context import Context
from xdsl.dialects import builtin
from xdsl.passes import ModulePass
from xdsl.transforms import (
    canonicalize,
    common_subexpression_elimination,
    convert_linalg_to_memref_stream,
    convert_memref_stream_to_loops,
    convert_memref_stream_to_snitch_stream,
    convert_riscv_scf_for_to_frep,
    expand_math_to_polynomials,
    lower_affine,
    lower_snitch,
    memref_stream_fold_fill,
    memref_stream_generalize_fill,
    memref_stream_infer_fill,
    memref_stream_interleave,
    memref_stream_legalize,
    memref_stream_tile_outer_loops,
    memref_stream_unnest_out_parameters,
    memref_streamify,
    reconcile_unrealized_casts,
    riscv_allocate_registers,
    riscv_lower_parallel_mov,
    riscv_scf_for_infer_constant_step,
    riscv_scf_loop_range_folding,
    scf_for_loop_flatten,
    snitch_allocate_registers,
)

OPTIMISE_MEMREF_STREAM_PASSES: tuple[ModulePass, ...] = (
    canonicalize.CanonicalizePass(),
    memref_stream_infer_fill.MemRefStreamInferFillPass(),
    memref_stream_unnest_out_parameters.MemRefStreamUnnestOutParametersPass(),
    memref_stream_fold_fill.MemRefStreamFoldFillPass(),
    memref_stream_generalize_fill.MemRefStreamGeneralizeFillPass(),
    memref_stream_interleave.MemRefStreamInterleavePass(),
    memref_stream_tile_outer_loops.MemRefStreamTileOuterLoopsPass(target_rank=4),
    memref_streamify.MemRefStreamifyPass(),
    convert_memref_stream_to_loops.ConvertMemRefStreamToLoopsPass(),
    canonicalize.CanonicalizePass(),
    scf_for_loop_flatten.ScfForLoopFlattenPass(),
)

LOWER_MEMREF_STREAM_TO_SNITCH_STREAM_PASSES: tuple[ModulePass, ...] = (
    canonicalize.CanonicalizePass(),
    convert_memref_to_riscv.ConvertMemRefToRiscvPass(),
    lower_affine.LowerAffinePass(),
    convert_scf_to_riscv_scf.ConvertScfToRiscvPass(),
    expand_math_to_polynomials.ExpandMathToPolynomialsPass(),
    convert_arith_to_riscv_snitch.ConvertArithToRiscvSnitchPass(),
    convert_arith_to_riscv.ConvertArithToRiscvPass(),
    convert_func_to_riscv_func.ConvertFuncToRiscvFuncPass(),
    convert_memref_stream_to_snitch_stream.ConvertMemRefStreamToSnitchStreamPass(),
    reconcile_unrealized_casts.ReconcileUnrealizedCastsPass(),
    # CSE collapses the per-access address constants/arithmetic that
    # convert-memref-to-riscv materializes inline for every load/store. Without
    # it the GEMM inner loop spends ~73 scalar ops vs 13 FP ops (FPU util ~0.42);
    # with it the scalar address calc hides under the frep (~0.87 on RTL).
    common_subexpression_elimination.CommonSubexpressionElimination(),
)

LOWER_SNITCH_STREAM_TO_ASM_PASSES: tuple[ModulePass, ...] = (
    canonicalize.CanonicalizePass(),
    riscv_scf_for_infer_constant_step.RiscvScfForInferConstantStepPass(),
    convert_riscv_scf_for_to_frep.ConvertRiscvScfForToFrepPass(),
    snitch_allocate_registers.SnitchAllocateRegistersPass(),
    convert_snitch_stream_to_snitch.ConvertSnitchStreamToSnitch(),
    lower_snitch.LowerSnitchPass(),
    canonicalize.CanonicalizePass(),
    riscv_scf_loop_range_folding.RiscvScfLoopRangeFoldingPass(),
    canonicalize.CanonicalizePass(),
    common_subexpression_elimination.CommonSubexpressionElimination(),
    riscv_allocate_registers.RISCVAllocateRegistersPass(add_regalloc_stats=True),
    canonicalize.CanonicalizePass(),
    convert_riscv_scf_to_riscv_cf.ConvertRiscvScfToRiscvCfPass(),
    canonicalize.CanonicalizePass(),
    riscv_lower_parallel_mov.RISCVLowerParallelMovPass(),
    canonicalize.CanonicalizePass(),
)

TEST_LOWER_LINALG_TO_SNITCH_PASSES: tuple[ModulePass, ...] = (
    canonicalize.CanonicalizePass(),
    convert_linalg_to_memref_stream.ConvertLinalgToMemRefStreamPass(),
    memref_stream_legalize.MemRefStreamLegalizePass(),
    *OPTIMISE_MEMREF_STREAM_PASSES,
    *LOWER_MEMREF_STREAM_TO_SNITCH_STREAM_PASSES,
    *LOWER_SNITCH_STREAM_TO_ASM_PASSES,
)


@dataclass(frozen=True)
class TestLowerLinalgToSnitchPass(ModulePass):
    """
    A compiler pass used for testing lowering microkernels from linalg generic to snitch
    assembly.
    """

    name = "test-lower-linalg-to-snitch"

    # Cluster capability gates, cfg-derived (the Quidditch supports_ssr/supports_frep
    # target attrs). frep=False drops convert-riscv-scf-for-to-frep, leaving the loop
    # a scalar riscv_scf.for (the same body, just not run on the FREP sequencer).
    #
    # ssr=False is REJECTED, not silently lowered: the memref-stream interleaving
    # (memref_stream_interleave, tuned for the ft0-ft2 streaming registers) stays on
    # and, without streamify to consume it, overflows scalar FP register allocation
    # ("Error allocating op"). A no-SSR scalar pipeline would need de-interleaving +
    # validation, which is unbuilt -- so a cfg with xssr=false fails loud here rather
    # than crash cryptically in regalloc or, worse, ship SSR code to a cluster that
    # lacks SSR. TODO(cfg-target): a real no-SSR lowering path.
    ssr: bool = True
    frep: bool = True
    # FREP body-size bound = the sequencer ring depth (SNRT_NUM_SEQUENCER_INSNS,
    # = snitch_sequencer.sv BufferDepth). 32 is the canonical default; a smaller cfg
    # value makes convert-riscv-scf-for-to-frep leave larger loop bodies scalar.
    sequencer_insns: int = 32
    # The FPU has hardware float div/sqrt. False (Snitch Xdiv_sqrt=false) makes
    # convert-arith-to-riscv refuse arith.divf rather than emit a trapping fdiv.
    div_sqrt: bool = True

    def apply(self, ctx: Context, op: builtin.ModuleOp) -> None:
        if not self.ssr:
            raise NotImplementedError(
                "test-lower-linalg-to-snitch: ssr=false (cfg xssr=false) is not "
                "supported -- the SSR-tuned interleaving overflows scalar FP register "
                "allocation. A no-SSR scalar lowering path is unbuilt. (frep=false IS "
                "supported.)"
            )
        for p in self._selected_passes():
            p.apply(ctx, op)

    def _selected_passes(self) -> tuple[ModulePass, ...]:
        frep_t = convert_riscv_scf_for_to_frep.ConvertRiscvScfForToFrepPass
        arith_t = convert_arith_to_riscv.ConvertArithToRiscvPass
        # Fast path: the canonical config returns the unmodified tuple (byte-identical).
        if self.frep and self.sequencer_insns == 32 and self.div_sqrt:
            return TEST_LOWER_LINALG_TO_SNITCH_PASSES
        out: list[ModulePass] = []
        for p in TEST_LOWER_LINALG_TO_SNITCH_PASSES:
            if isinstance(p, frep_t):
                if not self.frep:
                    continue  # FREP unsupported on this cluster -> scalar loop
                out.append(frep_t(max_insns=self.sequencer_insns))
            elif isinstance(p, arith_t):
                out.append(arith_t(supports_div_sqrt=self.div_sqrt))
            else:
                out.append(p)
        return tuple(out)
