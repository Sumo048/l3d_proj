## C3 attribution: VLM-plan episodes by executor and arm (L0, screening)

| executor / arm | episodes | success | spec failure | execution failure | target not visible | unpaired |
|---|---|---|---|---|---|---|
| H/full | 140 | 47 (34%) | 14 | 53 | 14 | 12 |
| P/2d | 160 | 42 (26%) | 42 | 47 | 15 | 14 |
| P/full | 160 | 53 (33%) | 33 | 46 | 14 | 14 |
| P/nolift | 160 | 0 (0%) | 82 | 47 | 17 | 14 |

Paired success difference (full minus other arm), 95% bootstrap CI over episodes:

| comparison | n | diff (pts) | CI |
|---|---|---|---|
| P: full - nolift | 160 | +33.1 | [+26.2, +40.6] |
| P: full - 2d | 160 | +6.9 | [+2.5, +11.9] |
