# D45c. Optimizing the blocked forward-sensitivity comparator

Planned locally on 2026-12-20 11:01:16 UTC after the initial block comparisons. This follow-up applies only to the two-bank implementation in D45b. The selected block lengths follow analytically from its workspace equation, independent of measured errors. It is not a universal lower bound.

At length T there are two buffers of C binary64 rows of width 64 and two sets of ceil(T/C) minus one checkpoints of width 64 times 4. The sum in KiB equals C + 4(ceil(T/C)-1). It is at least C+4T/C-4, which is at least 4 sqrt(T)-4. Equality requires C=2 sqrt(T) and integer T/C. These conditions hold at T=100, 1600, 25600 for C=20, 80, 320. For each T, independently enumerate every integer C from 1 through T, require a unique minimizer and execute that schedule for both clocks. Compare its measured array sizes with the analytical count and its gradients with the D45b stored-state oracle. Retain the original tolerances.
