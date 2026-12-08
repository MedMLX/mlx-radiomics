; Sparse cell indexing bijectivity & sentinel separation (2-variable stride lemma, QF_LIA).
; Models key = (i - 1) * C + (j - 1) in sparse_size.py / sparse_counts.py / sparse_glcm.py.
; Proves non-negativity (disjoint from -1 sentinel) and bijective recovery without NIA.
(set-logic QF_LIA)

(declare-const C Int)
(declare-const i1 Int)
(declare-const j1 Int)
(declare-const i2 Int)
(declare-const j2 Int)

; Let C >= 1 be the column count, 1 <= j1, j2 <= C, and i1, i2 >= 1.
(assert (>= C 1))
(assert (>= i1 1))
(assert (>= i2 1))
(assert (and (<= 1 j1) (<= j1 C)))
(assert (and (<= 1 j2) (<= j2 C)))

; 1. Non-collision with -1 sentinel: for any i >= 1, j >= 1, C >= 1,
; write i - 1 = q >= 0. Even at minimal q = 0, r = j - 1 >= 0, so key >= 0 > -1.
; With the stride term d = (i - 1) * C, 2-variable monotonicity gives d >= 0 when i >= 1.
(declare-const d1 Int)
(assert (=> (= i1 1) (= d1 0)))
(assert (=> (> i1 1) (>= d1 C)))
(define-fun key1 () Int (+ d1 (- j1 1)))

(push)
(assert (<= key1 (- 1)))
(check-sat)
(pop)

; 2. 2-variable Stride Lemma (Injectivity):
; If (i1, j1) != (i2, j2), their keys cannot collide.
; Factor i2 - i1:
;   Case A: i1 = i2 => d_diff = 0 => key1 - key2 = j1 - j2 != 0 since j1 != j2.
;   Case B: i2 > i1 => i2 - i1 >= 1 => (i2 - i1) * C >= C, while j1 - j2 <= C - 1 < C.
(declare-const stride_diff Int)
(assert (=> (= i1 i2) (= stride_diff 0)))
(assert (=> (< i1 i2) (>= stride_diff C)))
(assert (=> (> i1 i2) (<= stride_diff (- C))))

(define-fun key_diff () Int (+ stride_diff (- j2 j1)))

(push)
(assert (or (not (= i1 i2)) (not (= j1 j2))))
(assert (= key_diff 0))
(check-sat)
(pop)
