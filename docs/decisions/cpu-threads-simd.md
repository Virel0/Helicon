Decision: Burn's CPU backend, Flex, is built with Burn's `rayon` and `simd` features, so a model uses every core and the CPU's vector instructions. Helicon turns off Burn's default features to choose its own, which had turned these off too. Burn's `ndarray` backend is not used: Burn has deprecated it, and it can't hold a 16-bit token table.

Why: Without them a text encoder ran on one core with plain scalar arithmetic. With them Granite encodes 11.9 titles a second instead of 4.0 on a low-power 4-core x86 CPU without AVX, faster than the same machine's integrated graphics (6.2), and twice as fast on a desktop CPU, with the same vectors.

Date: 2026-12-07
