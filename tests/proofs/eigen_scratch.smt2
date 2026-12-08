; Metal threadgroup scratch & Householder workspace invariants (QF_LIA / QF_BV).
; Models numerics/eigen.py: _THREADGROUP_FLOATS = 8192 (32 KiB), _LOCAL_MATRIX_SIZE = 64,
; _PARALLEL_MAX_SIZE = 88, _largest_lanes, _largest_local, _largest_vectors_local, _largest_workspace.
(set-logic QF_LIA)

(define-fun THREADGROUP_FLOATS () Int 8192)
(define-fun LOCAL_MATRIX_SIZE () Int 64)
(define-fun PARALLEL_MAX_SIZE () Int 88)

(declare-const size Int)
(declare-const lanes Int)
(declare-const simd_groups Int)
(declare-const elements Int)

(assert (>= size 2))
(assert (>= elements 0))
; Valid lane counts from _largest_lanes(size): {32, 64, 128, 256}
(assert (or (= lanes 32) (= lanes 64) (= lanes 128) (= lanes 256)))
(assert (= (* 32 simd_groups) lanes))
; Bound elements = size * size linearly over the local regimes and symbolically past 64/88.
(assert (=> (<= size LOCAL_MATRIX_SIZE) (<= elements (* LOCAL_MATRIX_SIZE LOCAL_MATRIX_SIZE))))
(assert (=> (and (> size LOCAL_MATRIX_SIZE) (<= size PARALLEL_MAX_SIZE))
            (<= elements (* PARALLEL_MAX_SIZE PARALLEL_MAX_SIZE))))
(assert (=> (<= size 90) (<= elements 8100)))
(assert (=> (> size 90) (> elements 8100)))

; 1. Serial threadgroup Jacobi (size <= 64): work[size * size] fits in 8192 floats.
(push)
(assert (<= size LOCAL_MATRIX_SIZE))
(assert (> elements THREADGROUP_FLOATS))
(check-sat)
(pop)

; 2. Parallel Jacobi (64 < size <= 88): width <= 88, stride = width + 1 <= 89, pairs <= 44.
; Threadgroup usage: work[88 * 89] + axes[44*2] + rotation[44*2] + rotated[44] + done[1] <= 8053 <= 8192.
(push)
(declare-const width Int)
(declare-const pairs Int)
(assert (and (> size LOCAL_MATRIX_SIZE) (<= size PARALLEL_MAX_SIZE)))
(assert (or (= width size) (= width (+ size 1))))
(assert (<= width 88))
(assert (= (* 2 pairs) width))
(assert (> (+ (* 88 89) (* 4 pairs) pairs 1) THREADGROUP_FLOATS))
(check-sat)
(pop)

; 3. Largest-eigenvalue kernel:
; _largest_vectors_local(size, lanes) iff 2 * size + lanes + simd_groups + 4 <= 8192.
; Prove:
;   (a) When _largest_local holds (elements + 2*size + lanes + simd_groups + 4 <= 8192),
;       _largest_vectors_local must also hold, and total threadgroup floats <= 8192.
;   (b) For lanes = 256, size <= 3962 fits in threadgroup; size >= 3963 spills vectors
;       to device workspace, leaving only lanes + simd_groups + 4 <= 268 <= 8192 in threadgroup.
(define-fun vec_scratch () Int (+ (* 2 size) lanes simd_groups 4))
(define-fun full_scratch () Int (+ elements vec_scratch))
(define-fun vectors_local () Bool (<= vec_scratch THREADGROUP_FLOATS))
(define-fun all_local () Bool (<= full_scratch THREADGROUP_FLOATS))

(push)
(assert all_local)
(assert (not vectors_local))
(check-sat)
(pop)

(push)
(assert (= lanes 256))
(assert (or
  (and (<= size 3962) (not vectors_local))
  (and (>= size 3963) vectors_local)
  (and (not vectors_local) (> (+ lanes simd_groups 4) THREADGROUP_FLOATS))))
(check-sat)
(pop)
