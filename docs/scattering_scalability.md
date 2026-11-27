# Scattering convergence and geometry storage

The slab and Cartesian scattering solvers solve a linear moment equation with an implicit derivative. Each primal, tangent and transpose callback recomputes the unpreconditioned relative equation residual before returning a result. A failed solve returns NaNs in its physical output. The primal residual remains available, and the two-field result tuple retains its existing layout. Its `converged` property reports whether the physical values are finite. Cartesian camera images also reject invalid moments.

The tangent equation is $A\,\delta x=\delta b-\delta A\,x$. The adjoint equation is $A^T\lambda=\bar x$. The regression exercises both equations independently, including a case with an easy, converged primal right-hand side and difficult tangent and adjoint right-hand sides that exhaust the iteration limit. It also checks that an invalid primal cannot produce a finite derivative through an easier tangent solve. [Residual and physical-limit regression](../tests/test_scattering_integrity.py)

## Accuracy beyond equation convergence

An accepted equation residual measures the accuracy of the assembled linear problem. The accuracy of a small physical derivative also depends on cancellation when assembling $\delta b-\delta A\,x$ and on the conditioning of the operator. In a nine-layer slab with total optical depth $10^5$ and scattering albedo $1-10^{-10}$, the moment operator has condition number about $1.58\times10^5$. A 76-digit calculation of the same discrete moment equations gives an additive single-cell scattering response with norm $4.95\times10^{-13}$. FP64 returns a JVP with norm $3.42\times10^{-12}$ and absolute error $2.92\times10^{-12}$, although its primal equation residual is $3.12\times10^{-12}$ and its emergent primal relative error is $2.93\times10^{-12}$. The projected adjoint is $4.20\times10^{-12}$ versus the high-precision value $4.95\times10^{-13}$.

This extreme derivative accuracy case remains unresolved. The regression stress report preserves it as a failure. No optical-depth or albedo threshold is used to declare such a case accurate. A prototype that separated the same-cell loss from the remote scattering response reduced some cancellation but did not establish the required derivative accuracy and was discarded. A production repair requires treating both the loss and the differentiated source carefully, then validating against the high-precision equations.

The current whole-workflow regression includes thermal equilibrium at optical depth 180 and albedo 0.999, its temperature response, and additive single-cell scattering. The existing independent slab and Cartesian cylinder comparisons cover their recorded optical depths and discretizations. Spatial and angular refinement remain necessary even when all linear solves converge. [Original scattering benchmarks](milestones.md#self-consistent-rayleigh-slab)

## Padded Cartesian path storage

For $A$ directions on an $N^3$ uniform grid, each cell-centre characteristic crosses up to $3N-2$ voxels. The stored index and FP64 path-length arrays therefore require at most

$$
12\,A\,N^3(3N-2)\quad\mathrm{bytes}
$$

with 32-bit cell indices. The geometry storage is $O(AN^4)$, before material gathers, Krylov vectors, compiled intermediates or reverse-mode buffers. The stored maximum crossing count determines the actual padded array length and can be smaller than the bound.

| Grid side | Directions | Upper bound for indices and lengths |
| --- | --- | --- |
| 16 | 128 | 0.289 GB |
| 32 | 128 | 4.73 GB |
| 64 | 128 | 76.5 GB |
| 128 | 128 | 1.23 TB |

The existing $12\times18\times12$ cylinder at 128 directions stores 147,308,544 bytes of paths. These figures describe explicit geometry arrays and do not estimate measured accelerator memory.

## Lower-memory investigation

An exact transport alternative computes a direction and a block of target cells at a time, consumes those paths immediately and discards them before the next block. Its resident path storage scales with the target block size times the maximum path length. This permits the same piecewise-constant characteristics without storing all paths simultaneously. A complete production implementation must also define an efficient transpose and avoid retaining all block intermediates during AD.

A scalar formal-transport experiment on a $24^3$ grid, 24 directions and blocks of 2,048 target cells compares streamed geometry with the padded paths using the same material fields. Padded paths occupy 191,102,976 bytes. The largest streamed block occupies 1,179,648 bytes, and the maximum absolute difference in transported intensity is $2.22\times10^{-16}$ in the experiment's intensity units. These measurements cover geometry arrays and scalar formal integration. The moment solve and its adjoint still use the padded implementation.

```sh
python benchmarks/scattering_storage.py --report /tmp/scattering-storage.json
```
