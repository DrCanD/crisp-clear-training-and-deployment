# D47. Parallel prefix evaluation of the same filter derivatives

Locally fixed at 2026-12-20 11:35:08 UTC before evaluating gradients or storage. The preliminary software probe found PyTorch 2.7.1 with its generic associative scan for CPU tensors. The test addresses numerical equivalence, allocation and parallel dependence, with no claim about execution time. No training, GPU, installed packages or external data are required.

## Paired calculation

Use a single bank, 64 channels, four independent filters per channel, binary64, batch one. Time lengths are 100, 400 and 1,600. For random seeds 4701, 4702 and 4703 draw common nonzero initial states and terminal derivatives, inputs, output derivatives, log rates near log(1/64, 1/16, 1/4, 1) with jitter, and signed mixtures including exact zeros. Reuse the same arrays for each clock and schedule. Compare unit spacing with a fixed 13-position cycle (2,0,3,2,1,1,3,0,2,3,1,2,0) into (0.25, 0.50, 1.00, 1.75). Only the shared rates and mixtures are filter parameters. Intervals and the supplied output derivatives are exogenous.

Compute derivatives of sum_t g_t y_t + q h_T with respect to every input, log rate, mixture and entering state. Use independent native reverse-mode differentiation through the unrolled forward calculation as reference. Require joint relative L2 error below 1e-10 and report the largest component error for each group. Test the association algebra separately, including cycles with repeated intervals and zero mixtures.

1. Serial reverse. Carry the reverse coefficient and its two derivatives and accumulate parameter increments without a forward history.
2. Conventional affine trees. A forward inclusive affine scan gives all h_t and a reverse inclusive affine scan gives all z_t. Pair them using the usual stored-state derivative formula. Use the installed PyTorch generic associative scan for both.
3. Augmented reverse tree. One reverse inclusive scan carries each segment's map Q -> A Q + m b together with the log-rate derivatives of A and b. At each prefix apply the map and derivatives to the terminal q and contract with x. Use the same generic scan. This is a separate evaluation order for the same formula.

## Accounting

Use a single CPU thread in eager PyTorch. Share a chronologically ordered input and output-derivative tape, scalar-step indices, a compact coefficient lookup table, mixtures, entering states and terminal derivatives. All three schedules must return the same four dense outputs. Record input storage separately, also report output bytes, and count live explicit tensor storage allocated within the operation, including outputs. Count unique untyped storages behind aliases only once. Exclude common external input arrays, the autograd oracle, library-internal scratch, allocator overhead and Python objects. Validate the memory tracker with views, reallocation after deletion and known peaks. Report each tree's nonempty combine levels and scalar-map combinations separately from the serial time steps and elementwise reductions. Do not equate dependency depth to elapsed speed. Report only these implementations. No claim of necessary storage for all trees or optimized parallel kernels.
