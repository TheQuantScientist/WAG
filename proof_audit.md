# Proof review and numerical soundness

This note records independent mathematical checks of the manuscript and derives the floating-point guards. The exact checks in final_verify.py use rational solves and direct monomial-to-Bernstein conversion. The final run of review_verification.py checks the binary64 kernels against separate rational solves. Inputs are the stored binary64 scores and transition probabilities defined by exact integer row degrees.

## Exact arithmetic

**Path theorem and oracle queries.** The map from source differences to the first $n$ endpoint walk moments is triangular with positive diagonal. In $p(t)=\det(I-tP)\sum_{k\ge0}(e_i^\top P^k d)t^k$, multiplication by the determinant is another triangular map on the first $n$ coefficients, with unit diagonal. Their composition is invertible. The numerator has at most $n-1$ distinct roots unless it vanishes identically. The determinant is continuous and never zero for $t<1$ by the Neumann series, so it stays positive from $t=0$.

For a transcript of $q<n$ distinct queries, the product of their linear factors has bounded coefficients uniformly on a fixed compact interval. Apply the inverse map and a common positive scale to fit all source perturbations in $[-1/2,1/2]$. Of $n$ disjoint neighborhoods, one is missed, providing a transcript-independent positive lower bound on the magnitude at its center. Choose the constant positive instance before the queries, below that bound. The perturbed instance agrees at every query and is negative at that center. Complementary binary scores make both returned scores agree. Interpolation after $n$ observations is exact. With labels alone, a randomized algorithm has at most $q/L$ probability of hitting a uniformly chosen one of $L$ disjoint reversal regions. Against equal prior mass on an invariant instance and that random alternative, its success probability is at most $1/2+q/(2L)$.

**Rebasing and cache width.** For generating-function variable $x$, the rebased walk of order $h$ has length generating function $x^h[(1-a)/(1-ax)]^{h+1}$. Mixing with $(1-z)z^h$ gives $(1-t)/(1-tx)$ for $t=a+(1-a)z$. This recovers the rebasing identity independently of matrix factorization. The Bernstein row has survival probabilities $s_{jh}\le r^h$, making its order stochastically below the geometric order with that tail. Walk lengths increase with order by using the same geometric failures. Setting $z=r$ above bounds the omitted cache mass by $b^K$. The continuation tail has coefficient $r^H$ only in the last row. Every walk or cache endpoint in that tail is in the hop-$H$ component range, giving the coefficient ordering and cache-width bound.

**Comparisons.** Cap the original sequence at $\ell_H$ to obtain the equal-degree direct polynomial. Rebasing this scalar sequence preserves its restricted polynomial by the generating-function identity. Its last rebased term remains $\ell_H$. Substituting actual walks up to hop $K-1$ and then $\ell_K$ increases the input coordinatewise. The order-zero weight in every row is at least $1-r>0$, and for $a>0$ it assigns positive mass to every original hop. This supplies strictness in every row under the stated conditions. For signed walks with opposing nonconstant terms, each half-interval forces the stated slack in one of the terms. The minimum of the two affine lifting maps is a contraction with constant $b<1$. At its fixed point the residual is zero at each state's minimizing endpoint. The two opposite slopes supply linear residuals, whose reachable contributions form a weighted average of the two positive constants after division by $b-a$. This proves the uniform lifting gap.

**Budget and termination.** Conditioning independent uniform draws on distinctness gives uniform sampling without replacement. The all-marked probability is the falling-factorial ratio and is no larger than its with-replacement counterpart. Their difference is bounded by the collision probability, at most $\binom h2/H$. The conditioning argument does not assume that markings and collisions are independent. Summing the resulting coefficient errors uses $\sum_{h\ge2}\binom h2(rq)^{h-2}=(1-rq)^{-3}$. The exact lower polynomial has continuation error at most $M(rq)^H$, and omitted cache mass contributes at most $M(bq)^K$.

The positive-gap case terminates once the uniform width of the boxes and the numeric errors are sufficiently small. Strict negativity persists on a neighborhood containing a subdivision probe. For rational inputs, clearing the positive determinant permits a separate exact tie test. The checker tests a zero polynomial directly and uses square-free factors for endpoint and interior roots, including even multiplicities. At a transverse endpoint the inward gap is linear in distance near the crossing, and a positive minimum holds on intervals farther inside. Degree-two cells have quadratic coefficient and continuation errors, and the remaining errors are $o(h)$. The inward cell at distance at least $h$ certifies and an outward probe at distance between $h$ and $2h$ witnesses, giving the stated $4h$ bracket. The two-state error is obtained by summing the geometric series for $m+v q^k$ and replacing its tail by $m-vq^K$. The quadratic coefficient gap follows by substituting $j=H/2$ in the coefficients for $x$ and $x^2$.

**Polynomial filters.** Conversion to a common Bernstein basis is linear, so the range of the coefficients encloses each finite polynomial margin with either sign of the learned weights. On a subinterval of $[0,1]$ the monomial Bernstein coefficients of $t^k$ lie in $[0,1]$. The positive affine change of variable gives the lower limit, and the coefficients are no greater than their sum-of-terms bound $b^k\le1$.

## Binary64 arithmetic

Let $u=2^{-53}$, $\eta=2^{-1074}$, and $\gamma_m=mu/(1-mu)$. The code assumes binary64 round-to-nearest, gradual underflow, and sums and matrix products computed without reduced precision. For an elementary finite result $x$, use the usual bound $u|x|+\eta$. A next-representable step after rounding encloses the exact result in the requested direction. A dot product of $m$ entries has absolute roundoff at most $\gamma_{2m}\sum_i |a_i b_i|+4m\eta$ for the magnitudes used here. This follows by allowing at most $2m$ roundings on each summand's path and summing the amplified additive underflow errors. A sum alone uses $\gamma_m\sum_i|a_i|+2m\eta$. Reordering the adds or fusing a multiply-add leaves these bounds valid. [Higham, *The Accuracy of Floating Point Summation*](https://doi.org/10.1137/0914050)

**Walks and extrema.** Each sparse row sums at most $\Delta$ nonnegative scores in $[0,1]$. Its degree is exactly representable since $(\Delta+2)u<.01$. Dividing the sum error by the degree and rounding the quotient gives at most $\gamma_{\Delta+1}+4(\Delta+2)\eta<8(\Delta+2)u$. Exact stochastic averaging is nonexpansive, as is clipping to $[0,1]$ against an exact average. Induction bounds every walk error by $e=8K(\Delta+2)u$. Component minima and maxima preserve this absolute error. The rounded difference of two walks, and hence its component minimum, has error at most $2e+2u$.

**Positive coefficient transforms.** Bound $r$ using directed numerator and positive denominator intervals. Compute lower and upper $s_{jh}$ by directed products and ratios. The lower coefficient subtracts the upper $s_{j,h+1}$ from the lower $s_{jh}$ and rounds down. Clipping at zero is safe because the exact coefficients are nonnegative. The adaptive-degree direct baseline restricts rows by the de Casteljau recursion with downward bounds on its two complementary weights. For the degree-$K$ variant, perform $K$ independent Bernoulli trials, using $b$ with probability $x$ and $a$ otherwise for each trial. Conditional on $j$ choices of $b$, the count distribution is the convolution of the two binomial rows. Unconditionally it is binomial at $t=a+(b-a)x$. Conditioning on $j$ gives exactly the coefficient restriction for every original Bernstein basis polynomial. Directed probability recurrences give lower binomial rows. For the convolution and subsequent matrix product each exact dot of stored lower inputs has summand total at most one. The pad $8(m+1)u$ exceeds its dot error for $m\le1025$, as it does in the positive rebased transform.

**Negative-binomial prefix.** At order $h$, the sequence starts at $(1-a)^{h+1}$ and multiplies by $a k/(k-h)$ for $h<k<K$. The first term and recurrence multipliers are bracketed by directed operations before forming the running products. Put $c_k=k/(k-h)$. Products of suffix growth factors are at most $\binom K h<2^{512}$ for $K\le1024$, $h\le64$. The bound follows from $\binom K h\le(eK/h)^h$ when $h>0$, and is immediate for $h=0$.

Applying the elementary rounding model and a next-representable step to the multiplication and division bounds a stored upper multiplier by $(1+8u)a c_k+8\eta\le(1+9u)c_k$. Also $1-a\ge2^{-53}$, so its upward bound has relative excess at most $5u$. Each directed multiplication in the starting term adds at most $4\eta$ besides its relative rounding. To bound the exact product of stored upper inputs, propagate normal relative enlargements by a factor at most $(1+12u)^{2K}$. For an additive perturbation, expand at its insertion point with the ideal preceding probability and the enlarged suffix product. The ideal preceding probability is at most one and the suffix is bounded by $2^{512}(1+12u)^{2K}$. Summing the at most $2K$ additive sources gives at most $32K\,2^{512}\eta(1+12u)^{2K}$. Consequently the exact prefix product of upper inputs is less than two, and exceeds the true probability by at most $32(K+1)u$. Lower inputs multiply to at most the true probability.

The ordinary cumulative product now incurs at most $2\gamma_K$ relative-derived absolute error plus at most $2K\,2^{512}\eta$ from additive underflow, using the same suffix bound. The implemented $8(K+1)u$ pad is larger, and its application is rounded outward. The upper prefixes after padding exceed the true masses by at most $48(K+1)u$ each, so their exact sum over at most $K$ terms stays below two. The separate $8(K+1)u$ sum pad exceeds the possible sum error. Directed subtraction from one and clipping at zero therefore give a lower bound on the missing probability. At $a=0$ the kernel returns exact coefficients.

**Margin and verdict.** Index the original walks and the tail terms by $l$, let $w_l$ be their exact weights summing to one, and let $\hat w_l$ be the lower weights. Use exact lower tail values and walk differences $d_l$ in $[-1,1]$. Since $1+d_l\ge0$, $\sum_l\hat w_l(1+d_l)-1\le\sum_l w_l d_l$. Replacing the retained terms by stored values costs at most $2e+2u$ since the sum of the lower weights is at most one. The code evaluates the shifted expression via two nonnegative prefix dot products, one prefix weight sum, subtractions, and up to two shifted tail products. The exact absolute summand totals in the dots and sum are at most one, so these operations contribute at most $2\gamma_{2K}+\gamma_K+10K\eta$. Exact intermediate magnitudes of the remaining constant number of scalar operations are at most three, and their total additional error is below $20u$, including the guard arithmetic. The final guard $2e+32(K+4)u$ exceeds the combined error. Its last subtraction is rounded downward. The point upper bound uses the same argument for the reversed margin with sign reversed. Strict signs on the rounded bounds certify verdicts; an approximate reference argmax is checked with the point lower bound.

**Signed walk and interval Horner.** The signed kernel minimizes each power term and uses the nonpositive part of the last tail correction times $b^{K-1}$. The Horner kernel uses the polynomial capped at $\ell_{K-1}$, with the lower recurrence $z\mapsto\min(az,bz)$, which is monotone and $b$-Lipschitz. An original margin has error at most $2e+2u$, and each consecutive difference or tail correction has error at most $4e+4u$. Summing walk-error contributions with the geometric weights bounds them by $8e/(1-b)$. Forming differences contributes at most $8(K+1)u$ beyond that walk term. A rounded power of $a$ or $b$ has absolute error at most $\gamma_K+K\eta$, and its multiplier has magnitude at most $2+4u$. The other products and the sum have at most $K+1$ such terms. Combining these bounds costs less than $48(K+1)^2u$ for the signed kernel. Horner intermediate magnitudes are below $3(K+1)$; at most two products and two additions per step after the coefficients are formed cost less than $32(K+1)^2u$ in total because the lower recurrence is nonexpansive. The implemented signed and Horner guards add $64(K+1)^2u$ and $256(K+1)^2u$, respectively, leaving slack for the final guard arithmetic and outward step.

**Damped polynomial head.** The rational transform is computed exactly from stored weights and endpoints, then rounded once. The experiment checks computed $\sum|\gamma_k|<1.01$, making the exact value less than two by the sum bound. Each transform row has one-norm at most this value, so the walk error contributes at most $4e$ in margin units. The stored margin subtraction, the rounded transform, and the final dot product together incur less than the implemented $128(H+1)u$ pad. This follows from summand absolute totals below $2+8u$ and the binary64 dot bound above. Child boxes certify a parent only when both pass.

The symmetric-normalization transfer experiments use a numerical guard on transformed scores. The binary64 verdict proof above concerns the unweighted row-normalized kernels and the stored inputs.

## Finite APPNP and sampled interpolation

For \(m\) APPNP steps and initial output \(X\), unfold the recurrence
\(Z_{k+1}=(1-t)X+tPZ_k,\ Z_0=X\). This yields
\(Z_m=(1-t)\sum_{k<m}t^kP^kX+t^mP^mX\). The weight \(t^k(1-t)\) is
\(1/(k+1)\) times the degree-\((k+1)\) Bernstein basis function of
index \(k\). Degree elevation and de Casteljau restriction are convex
combinations. Each restricted weight row is therefore nonnegative and
sums to one, since the weights sum to one as a polynomial. This also
holds for a degenerate point interval. The code computes the weight
rows over exact rationals using the local monomial expansion and then
rounds once to binary64.

Here is the error budget for the ten-step implementation. Scale finite
raw logits by a common power of two of magnitude at most \(1/2\) divided
by the maximum absolute raw logit. The scaled logits lie in
\([-1/2,1/2]\). Shifting by \(1/2\) changes no exact margin. The
scaling and shift together incur at most \(2u\) input error per score,
including subnormals. Row-stochastic propagation preserves this
uniform input-error bound. The stored walk error contributes at most
\(2e\) per margin. Each exact weight is in \([0,1]\); absolute
conversion error per weight is at most \(u+\eta\), where \(\eta\)
is the smallest positive subnormal. A dot product of eleven
nonnegative terms with exact sum at most one, followed by one
subtraction of two such products, adds at most
\(2(11(u+\eta)+\gamma_{22}+22\eta)+2u\).
The code uses \(2e+128(11)u\) and a final outward step for both
the lower Bernstein bound and the upper point-witness bound.
The bound applies to the mathematical finite recurrence on the stored
logits. The separately evaluated numerical recurrence is checked at
every test reference point.

For the guarantee-bearing sampled-grid comparator, represent a single
pair margin as \(f(t)=(1-t)(I-tP)^{-1}x\), with initial pair
margin vector \(x\). Row stochasticity implies that \(Pf(t)\) lies
between the minimum and maximum of \(x\). Differentiating
\((I-tP)f=(1-t)x\) gives
\(f'=(I-tP)^{-1}(Pf-x)\) and \(f''=2(I-tP)^{-1}Pf'\).
Thus \(\|f''(t)\|_\infty\le 2\operatorname{range}(x)/(1-t)^2\).
On a grid cell \([a,b]\) the deviation from linear interpolation is
at most \(\operatorname{range}(x)(b-a)^2/[4(1-b)^2]\), by the
two-point interpolation remainder. The implementation takes the
largest initial span over competing classes and uses outward point
lower bounds at both ends. Extra \(8u\) in the span and \(32u\) in
the remainder cover the operations on the dyadic replay grid.
