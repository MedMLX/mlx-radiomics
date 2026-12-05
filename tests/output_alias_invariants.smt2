; Run with z3. All input files have been admitted and path and file identities
; stay stable during preflight. File identity is the (device, inode) pair.
(set-logic ALL)

(declare-sort Source 0)
(declare-sort Path 0)
(declare-sort FileIdentity 0)
(declare-fun is-input (Source) Bool)
(declare-fun canonical-path (Source) Path)
(declare-fun file-identity (Source) FileIdentity)
(declare-const output-path Path)
(declare-const output-id FileIdentity)
(declare-const output-exists Bool)
(define-fun path-match ((source Source)) Bool (= (canonical-path source) output-path))
(define-fun file-match ((source Source)) Bool (= (file-identity source) output-id))

(define-fun pairwise () Bool
  (exists ((source Source))
    (and (is-input source) (or (path-match source) (and output-exists (file-match source))))))
(define-fun path-index () Bool
  (exists ((source Source)) (and (is-input source) (path-match source))))
(define-fun file-index () Bool
  (exists ((source Source)) (and (is-input source) (file-match source))))

(echo "Indexing canonical paths and live file identities is equivalent to pairwise checks")
(push)
(assert (xor pairwise (or path-index (and output-exists file-index))))
(check-sat)
(pop)

(echo "Counterexample to using canonical paths alone for existing files")
(push)
(assert (and output-exists file-index (not path-index)))
(check-sat)
(pop)
