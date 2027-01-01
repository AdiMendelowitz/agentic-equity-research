# Deviations from the panel bench design

The [design](design.md) was frozen when its digest was posted on [issue 57](https://github.com/AdiMendelowitz/agentic-equity-research/issues/57) at 18:07 UTC on 29 December 2026, before any registered universe was generated and before the prices from 2023 to April 2026 were opened. This file records every departure from it.

No deviation from the design as hashed.

These facts are recorded so that no reader takes them for deviations:

- The issue adds one clarification to section 6, posted with the digest. S2 is measured against its limit, so it can succeed when `panel-v1` is slightly worse than the up-rate. The hashed code does this.
- The full run wrote all 140 universes in one go and finished at 04:34 UTC on 30 December, about 10 hours after the digest was posted. The pilot had projected 8.3 hours.
- The real-price step opened the closed file once, at 04:34 UTC on 30 December, after the synthetic answers were written, and finished at 04:50 UTC.
- 44 names passed the data check. AUR, MICC, PLUG, SOFI, USAR and WAY were refused by it. HTZ, MARA and VISN left at the first day that the live check refuses. 43 names had predictions to score.
- With no signal planted, one universe, 7017, lost 0.028 and pulled the guard's interval down. It was looked at after the result. Nothing was removed, and the verdict stands.
- The design, and a comment in `src/aer/ml/panel.py`, say that the released column `CCI_20_0.015` moves with the price level. That explanation is imprecise, as found on 30 December. The column mostly follows recent relative volatility, and the price enters as an added term. No result changes, because every model used the columns that the design names.
- Section 6 says that the live pipeline keeps `blend-v1`. That holds for the pipeline code in this repository. The private pipeline that records the maintainer's calls does not use `blend-v1`, as found on 30 December, so the reason given there does not apply to it. No result changes.
