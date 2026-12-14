### Caps and skipped settings

| experiment | setting | n | kind | seconds | note |
|---|---|---:|---|---:|---|
| E1 | brute | 10,000 | predicted | 164 | quadratic extrapolation from n=5000 (40.9 s) predicts 164 s > 60 s; brute force not run at this size or larger |
| E3 | char k=5 | 10,000 | predicted | 996 | the exact join for character 5-shingles took 39.8 s at n=2000 (1486414 candidates, 74% of all pairs, so the work grows with n^2); that predicts 996 s at n=10000 > 60 s, so character shingles run at n=2000 |
| E4 |  |  | none |  | no cap needed |
| E5 |  |  | none |  | no cap needed |
| E6 |  |  | none |  | no cap needed |
| E2 |  |  | none |  | no cap needed |
| E7 |  |  | none |  | no cap needed |
| E8 |  |  | none |  | no cap needed |
