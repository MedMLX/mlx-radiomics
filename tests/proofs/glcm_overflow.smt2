; GLCM, NGTDM, and ClusterShade int64 overflow invariants (QF_BV).
; Models:
; 1. Mutual information / MCC exact int64 numerator c * N - r * col for N < 2^31.
; 2. NGTDM int32 overflow boundary at Ng = 46342 vs int64 safety up to Ng < 2^31.
; 3. ClusterShade base-2^24 limb product and carry-sum bounds.
(set-logic QF_BV)

; 1. With 0 <= c, r, col <= N < 2^31 (31-bit unsigned values zero-extended to 64-bit),
; c * N and r * col lie in [0, 2^62), so c * N - r * col stays in (-2^62, 2^62)
; and never overflows signed int64 (whose range is [-2^63, 2^63 - 1]).
(declare-const c31 (_ BitVec 31))
(declare-const r31 (_ BitVec 31))
(declare-const col31 (_ BitVec 31))
(declare-const n31 (_ BitVec 31))

(define-fun zext64 ((x (_ BitVec 31))) (_ BitVec 64) ((_ zero_extend 33) x))
(define-fun c64 () (_ BitVec 64) (zext64 c31))
(define-fun r64 () (_ BitVec 64) (zext64 r31))
(define-fun col64 () (_ BitVec 64) (zext64 col31))
(define-fun n64 () (_ BitVec 64) (zext64 n31))

(define-fun prod1 () (_ BitVec 64) (bvmul c64 n64))
(define-fun prod2 () (_ BitVec 64) (bvmul r64 col64))
(define-fun diff64 () (_ BitVec 64) (bvsub prod1 prod2))
(define-fun bound62 () (_ BitVec 64) #x4000000000000000)
(define-fun neg_bound62 () (_ BitVec 64) #xc000000000000000) ; -2^62 in two's complement

(push)
(assert (bvule c31 n31))
(assert (bvule r31 n31))
(assert (bvule col31 n31))
(assert (or
  (bvuge prod1 bound62)
  (bvuge prod2 bound62)
  (bvsle diff64 neg_bound62)
  (bvsge diff64 bound62)))
(check-sat)
(pop)

; 2. NGTDM Ng * (Ng - 1): signed int32 overflows at Ng = 46342, whereas
; signed int64 stays strictly below 2^62 for every 1 <= Ng < 2^31.
(define-fun ng_46341 () (_ BitVec 64) (_ bv46341 64))
(define-fun ng_46342 () (_ BitVec 64) (_ bv46342 64))
(define-fun int32_max () (_ BitVec 64) #x000000007fffffff)
(push)
(assert (or
  (bvugt (bvmul ng_46341 (bvsub ng_46341 (_ bv1 64))) int32_max)
  (bvule (bvmul ng_46342 (bvsub ng_46342 (_ bv1 64))) int32_max)))
(check-sat)
(pop)

(declare-const ng31 (_ BitVec 31))
(define-fun ng64 () (_ BitVec 64) (zext64 ng31))
(define-fun ng_prod64 () (_ BitVec 64) (bvmul ng64 (bvsub ng64 (_ bv1 64))))
(push)
(assert (bvuge ng31 (_ bv1 31)))
(assert (bvuge ng_prod64 bound62))
(check-sat)
(pop)

; 3. ClusterShade limb product bound: two 24-bit limbs satisfy a * b < 2^48,
; and summing 9 limb products stays below 2^52 < 2^63 - 1.
(declare-const la (_ BitVec 24))
(declare-const lb (_ BitVec 24))
(define-fun la64 () (_ BitVec 64) ((_ zero_extend 40) la))
(define-fun lb64 () (_ BitVec 64) ((_ zero_extend 40) lb))
(define-fun limb_prod () (_ BitVec 64) (bvmul la64 lb64))
(define-fun nine_prods () (_ BitVec 64) (bvmul (_ bv9 64) limb_prod))
(push)
(assert (or
  (bvuge limb_prod #x0001000000000000)
  (bvuge nine_prods #x0010000000000000)))
(check-sat)
(pop)
