# Affine homogeneous spaces: analytic aspects

This archive accompanies paper 082. It contains two
independent sets of checks. Both scripts use Python 3.10 or later and NumPy.
The second script also uses SciPy. Run from this directory with assertions
enabled, without Python's -O option. Both scripts use fixed seeds and need
no network connection or input files. Numerical results can vary slightly
across platforms.

## Finite calculations

    python3 checks.py

The output is in checks.txt.

- Sections 3 and 4. The script checks the spectral gap constants by rational
  arithmetic. For six pairs (N,n) it constructs the irreducible tensor spaces
  by singular value decomposition of the stacked contraction maps. It tests
  the row isometries, the mixed map and the loss at every proper projection
  rank. These matrix calculations use floating point arithmetic.
- Section 9. Theorem 9.3 gives a linear bound on the squared distance.
  The script checks the real and complex dimension bounds of Lemma 9.1
  and the median iteration of Lemma 9.2 for all sizes through 1000.
  It tests the independent and nested graph charts at 1040 parameter
  choices, including empty blocks. It checks orthogonality, containment
  for flags, the two corner norm inequalities and the polynomial degrees
  along affine lines. It also checks the scaling derivative and distance
  identities on 48 examples with a prescribed balanced family.
- Proposition 9.4. The script checks the sharp example at 25 rational
  choices of size and defect. It removes the square roots before computing
  both marginals and the scalar product. It also checks a certificate
  of optimality. With s = sqrt(1-epsilon/2) and b the displayed minimizer,
  the entries satisfy a_i = s(P b_i + b_i P). For any balanced family y,
  expanding squares gives

      |a-y|_2^2 - (2-2s) = s ( |P(y-b)|_2^2 + |(y-b)P|_2^2 ).

  The small cases are treated separately in Proposition 9.5.
- Section 11. The script enumerates parity words in the two Clifford
  algebras for each pair of sizes from 2 through 7. It finds centers and
  relative commutants by testing the commutation signs against generators.

## Independent checks by Claude

    python3 aspects_checks.py

Claude supplied this script with the referee report. We updated the result
numbers in the comments and output to match this version. All mathematical
checks are unchanged. The output is in extended.txt.

Parts A and B use an independent nullspace recursion for tensor spaces,
test further dimensions, optimize the loss numerically over traceless
Hermitian matrices and check constants. Parts C and D compare simulated
moments with the formulas for free Poisson variables, normalized Gaussian
rows and Haar frames. Numerical optimization and Monte Carlo calculations
provide consistency checks. The proofs in the paper do not rely on them.
