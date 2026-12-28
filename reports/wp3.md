# WP3: Transactional fallback and loop re-lowering

Started from `16242854f`. Work in progress; the verification section says what has been run.

## Target design

| Rule | State |
| --- | --- |
| 1 One transaction object | done |
| 2 Blanket catch, `frontend.strict_fallback` | done |
| 3 Frame-local statement state | done |
| 4 Rules do not change canonical statements | done |
| 5 Queries do not emit | not started |
| 6 Exits in fallbacks | done |
| 7 Loops lowered once in the common case | partial: linear per retry, quadratic in depth |
| 8 Late failures | done, except C++ compiler errors that cannot be located, and separate SDFGs |
