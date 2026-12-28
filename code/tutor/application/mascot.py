"""Account-wide wardrobe. Only the server knows the reward schedule."""

from __future__ import annotations

from dataclasses import dataclass

from application.auth.dto import AuthenticatedMutationCommand
from application.tutor.mutation import TutorMutation
from domain.tutor import TutorInvalid, TutorNotFound

LEVELS = (0, 25, 55, 95, 150, 215, 290, 380, 480, 600)
# Slot, minimum level, minimum lifetime streak.
ITEMS = {
    "cap": ("hat", 1, 0),
    "beanie": ("hat", 1, 0),
    "tee": ("top", 1, 0),
    "stripes": ("top", 1, 0),
    "round": ("eyes", 1, 0),
    "scarf": ("extra", 1, 0),
    "bucket": ("hat", 2, 0),
    "square": ("eyes", 2, 0),
    "polo": ("top", 1, 0),
    "hoodie": ("top", 3, 0),
    "bottle": ("extra", 2, 0),
    "bow": ("extra", 3, 0),
    "helmet": ("hat", 3, 0),
    "beret": ("hat", 4, 0),
    "denim": ("top", 4, 0),
    "phones": ("extra", 5, 0),
    "shades": ("eyes", 5, 0),
    "sailor": ("hat", 6, 0),
    "jacket": ("top", 6, 0),
    "pin": ("extra", 7, 0),
    "vest": ("top", 7, 0),
    "visor": ("hat", 8, 0),
    "aviator": ("eyes", 8, 0),
    "rain": ("top", 9, 0),
    "explorer": ("set", 9, 0),
    "graduate": ("set", 10, 0),
    "space": ("set", 10, 0),
    "medal": ("extra", 10, 0),
    "bandana": ("extra", 1, 3),
    "flowers": ("hat", 1, 5),
    "heart": ("eyes", 1, 7),
    "star": ("top", 1, 14),
    "crown": ("hat", 1, 21),
}


def requirements(outfit: list[str]) -> tuple[int, int]:
    if any(key not in ITEMS for key in outfit):
        raise TutorInvalid()
    slots = {ITEMS[key][0] for key in outfit}
    if len(slots) != len(outfit) or ("set" in slots and len(slots) > 1):
        raise TutorInvalid()
    return (
        max((LEVELS[ITEMS[key][1] - 1] for key in outfit), default=0),
        max((ITEMS[key][2] for key in outfit), default=0),
    )


@dataclass(frozen=True, slots=True)
class Mascot:
    level: int
    progress: int
    streak: int
    best: int
    outfit: list[str]

    @classmethod
    def from_totals(cls, xp: int, streak: int, best: int, outfit: list[str]) -> Mascot:
        level = sum(xp >= value for value in LEVELS)
        start = LEVELS[level - 1]
        progress = 100 if level == len(LEVELS) else 100 * (xp - start) // (LEVELS[level] - start)
        return cls(level, progress, streak, best, outfit)


class UpdateMascot(TutorMutation):
    async def execute(
        self,
        command: AuthenticatedMutationCommand,
        rules: dict[str, int],
        activity: dict[str, str],
        outfit: list[str] | None,
    ) -> Mascot:
        await self._authorize(command)
        if command.actor.impersonation:
            raise TutorNotFound()
        required_xp, required_streak = requirements(outfit or [])
        xp, streak, best, worn = await self._repository.update_mascot(
            command.actor, rules, activity, outfit, required_xp, required_streak
        )
        if outfit is not None and worn != outfit:
            raise TutorInvalid()
        return Mascot.from_totals(xp, streak, best, worn)
