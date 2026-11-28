"""Select the trained rollout planner from public enemy card reveals."""
from dataclasses import dataclass


@dataclass(frozen=True)
class BeatdownExpert:
    cards: frozenset[str]
    width: int
    horizon: int
    interval: int

    def __post_init__(self):
        cards = tuple(self.cards)
        if not cards or not all(isinstance(c, str) and c for c in cards) or len(set(cards)) != len(cards):
            raise ValueError('Expected distinct public card names for the beatdown expert')
        if self.width not in (0, 3, 5, 7) or not 20 <= self.horizon <= 150 or not 10 <= self.interval <= 50:
            raise ValueError('Invalid beatdown preview budget')
        object.__setattr__(self, 'cards', frozenset(cards))

    def recognizes(self, seen, units):
        return not self.cards.isdisjoint(seen) or any(u.name in self.cards for u in units)
