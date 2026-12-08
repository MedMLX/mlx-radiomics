; Discretization & IVH integer cross-product invariants (QF_LIA).
; Models fixed-width bin assignment in _integer_fixed_width_bins (preprocessing.py)
; and IVH volume-fraction cross-product threshold equivalence (ivh.py).
(set-logic QF_LIA)

(declare-const lower Int)
(declare-const upper Int)
(declare-const edge Int)
(declare-const x1 Int)
(declare-const x2 Int)
(declare-const q1 Int)
(declare-const r1 Int)
(declare-const q2 Int)
(declare-const r2 Int)
(declare-const last_q Int)
(declare-const last_r Int)

; Admitted width W = 25 (concrete positive integer step keeps arithmetic linear).
(define-fun W () Int 25)
(define-fun INT32_MAX () Int 2147483647)

(assert (<= lower x1))
(assert (<= x1 x2))
(assert (<= x2 upper))
(assert (<= 0 (- lower edge)))
(assert (<= (- upper edge) INT32_MAX))

; Euclidean division: x - edge = q * W + r with 0 <= r < W.
(assert (= (- x1 edge) (+ (* q1 W) r1)))
(assert (and (<= 0 r1) (< r1 W)))
(assert (= (- x2 edge) (+ (* q2 W) r2)))
(assert (and (<= 0 r2) (< r2 W)))
(assert (= (- upper edge) (+ (* last_q W) last_r)))
(assert (and (<= 0 last_r) (< last_r W)))

(define-fun levels () Int (+ last_q 1))
(define-fun b1 () Int (+ q1 1))
(define-fun b2 () Int (+ q2 1))

; Proof 1: Bins are 1-based, bounded by [1, levels], monotonic, and fit int32.
(push)
(assert (or
  (< b1 1)
  (> b2 levels)
  (> b1 b2)
  (> levels INT32_MAX)))
(check-sat)
(pop)

; Proof 2: IVH cross-product threshold equivalence (count * q // 100):
; For integer survival count s >= 0, total count N >= 1, fraction F in {10, 90},
; s <= floor(N * F / 100) iff 100 * s <= N * F.
(declare-const s Int)
(declare-const N Int)
(declare-const floor_10 Int)
(declare-const rem_10 Int)
(declare-const floor_90 Int)
(declare-const rem_90 Int)

(assert (>= s 0))
(assert (>= N 1))
(assert (= (* N 10) (+ (* 100 floor_10) rem_10)))
(assert (and (<= 0 rem_10) (< rem_10 100)))
(assert (= (* N 90) (+ (* 100 floor_90) rem_90)))
(assert (and (<= 0 rem_90) (< rem_90 100)))

(push)
(assert (or
  (xor (<= s floor_10) (<= (* 100 s) (* N 10)))
  (xor (<= s floor_90) (<= (* 100 s) (* N 90)))))
(check-sat)
(pop)
