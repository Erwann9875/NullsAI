# Beatdown defense results

Each runner played the same 24 games per deck in the level-11 CRForge simulator. Each of 12 shuffled hands was played from both seats. The final seeds were held out from training and planner selection.

| Opponent deck | Original wins | Before fix | After fix |
|---|---:|---:|---:|
| barrel-bait | 18 | 22 | 22 |
| buried-pressure | 14 | 22 | 22 |
| graveyard-control | 19 | 24 | 24 |
| ground-beatdown | 9 | 0 | 7 |
| air-beatdown | 16 | 2 | 18 |
| split-lane | 0 | 0 | 0 |
| bridge-pressure | 1 | 4 | 4 |
| siege | 12 | 16 | 16 |
| golem-support | 3 | 5 | 5 |
| miner-mortar | 0 | 2 | 2 |
| hog-cycle | 17 | 24 | 24 |
| royal-giant | 6 | 11 | 11 |
| bait-mirror | 17 | 21 | 21 |
| electro-giant | 8 | 10 | 10 |
| ram-control | 1 | 2 | 2 |
| spawner-control | 0 | 8 | 8 |
| **All decks** | **141** | **173** | **196** |

The other 14 decks produced identical card counts, play-reason counts, tower HP, end ticks and results in 336 games. The specialist activated in 0 of those games.

| Median game p95 planning time | Before fix | After fix |
|---|---:|---:|
| Giant beatdown | 0.32 ms | 26.69 ms |
| Air beatdown | 0.31 ms | 43.93 ms |
| Other 14 decks | 0.28 ms | 0.25 ms |

Timing covers the decision planner. The benchmark used one simulator worker with single-threaded CPU inference.
