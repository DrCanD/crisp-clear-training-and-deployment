# D47 | Serial and tree evaluation of the same derivatives

The serial reverse calculation updates its coefficient and parameter sensitivities at each time step. Associative composition also permits a tree evaluation. In PyTorch's generic CPU implementation, exposing that parallelism materialized arrays of prefixes. We compared the resulting storage and checked the derivatives against ordinary differentiation through a stored forward recurrence.

| Schedule, 1,600 steps | Peak MiB, unit | Peak MiB, irregular | Prefix trees | Combine levels per tree |
| --- | ---: | ---: | ---: | ---: |
| Serial reverse | 0.795 | 0.795 | 0 | n/a |
| Conventional affine trees | 21.887 | 25.012 | 2 | 20 |
| Augmented reverse tree | 38.293 | 44.543 | 1 | 20 |

All peaks include dense returned gradients of 825,344 bytes (806 KiB). The common input arrays of 1,665,536 and 1,690,112 bytes respectively are separate. Every derivative of x, r, m and the entering state was checked. The largest joint relative L2 error was 1.96e-15 or less across 54 calls. There are 18 matched inputs across three lengths, three seeds and two clocks. No timing or whole-model memory measurement was made.

## Algorithms

Both trees call the installed PyTorch 2.7.1 internal routine `torch._higher_order_ops.associative_scan.generic_associative_scan` in eager mode on one CPU thread. The function groups adjacent maps recursively and interleaves their prefixes. Its input is a list of tensors and the operator acts on whole groups of equal-sized independent segments. Only the temporal grouping is parallelizable here. This test does not use a fused GPU implementation.

For the conventional calculation the first tree composes the forward maps h -> a h + d x. The second tree composes the backward maps z_t = m g_t + a_{t+1} z_{t+1}, starting at z_T = m g_T + q. The boundary contributions are folded into the starting shifts. The usual direct formulas then combine z and h. With all g available these two scans need not depend on one another.

The augmented tree works in descending time. A segment represents Q -> A Q + m b and carries the log-rate derivatives Ar and br. A single step contributes (a, a g, ar, ar g). To append (C, d, Cr, dr) to (A, b, Ar, br), return

    (C A, C b + d, Cr A + C Ar, Cr b + C br + dr).

Associativity follows from affine composition and the product rule. Apply the resulting prefix to q. The adjoint and its two derivatives are A q + m b, Ar q + m br and b. Each local input uses the prefix for the preceding steps in the reverse order. The terminal q is fixed. The two entering-state corrections are included. No division by a mixing coefficient is needed. Ten coefficients per draw were set to zero.

At 100, 400 and 1,600 steps each tree executed 12, 16 and 20 nonempty combine levels, with 190, 788 and 3,186 segment-pair combinations per channel-filter stream. Each combination acts on either two or four scalar components. The count omits elementwise operations and final reductions. It is a grouping count, not elapsed time or a claim that an augmented tree halves parallel depth. The single reverse tree uses a larger payload and in these runs allocated more live storage than the two conventional scans.

## Memory accounting

All implementations receive the same chronological x and g, common mixture, h0 and q, a time-index vector and a lookup table of (a,d,ar,dr) for one or four distinct intervals. The lookup replaces the raw rates and clock during evaluation. All implementations return dense gradients for x, r, m and h0. No forward h trajectory is supplied. The external inputs and native autograd reference are excluded from the measured operation. In contrast to D45, even the serial scan returns the full input-gradient sequence here.

The recorder observes returned operator tensors with TorchDispatchMode. It counts bytes of each live, non-input, untyped storage once, including aliased views, and releases the count via a weak reference. A calibration checks slicing and deletion. On return, exactly the independent storage of the four outputs remains. This measure excludes internal operator work areas, library caches, allocator overhead, Python memory and the test oracle. It describes these schedules and the installed software. It gives no general lower bound for a tree.

An independent byte check reconstructs the peaks from array dimensions. Write F = 64 x 4 x 8 bytes, V = 64 x 8 bytes and T for time. Serial execution keeps the T input-gradient rows and 7 arrays of F bytes. For each tree the high-water mark occurs at the outermost interleave. For p components, the reduced, odd and even lists each hold p T/2 arrays of F bytes and the outputs hold p T. The leaves add p T/2 under a unit clock and p T under the irregular clock. A unit transition broadcasts by a zero-stride view. The conventional reverse scan keeps the forward history (T F) and reversed time indices (8 T). The augmented scan keeps the reversed output derivatives (T V) and indices (8 T).

## Reproduction

Run `python -B check.py` for the standard-library audit of the supplied CSV records. To replay with PyTorch 2.7.1 and Python 3.12 on CPU, run

    python -B scans.py rerun.csv
    python -B check.py rerun.csv

The internal generic scan API depends on the PyTorch version. No installation or model download is performed. The recorded CPU runs used the 2.7.1+cu118 build with CUDA disabled. Two full reruns produced byte-identical records. The local specification is in protocol.md, individual calls in paired.csv and grouped values in summary.csv.
