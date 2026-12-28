"""The models the Tutor may run on, their prices and limits, and price-weighted token counting."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

from domain.ai_cost.pricing import OPENAI_PRICES, TokenPrices

_MILLION = Decimal(1_000_000)


@dataclass(frozen=True, slots=True)
class PriceTier:
    """US dollars per million tokens."""

    input: Decimal
    cached_input: Decimal
    cache_write: Decimal
    output: Decimal


@dataclass(frozen=True, slots=True)
class LongContextPricing:
    """A request whose input passes the threshold is priced entirely at this tier."""

    threshold: int
    prices: PriceTier


@dataclass(frozen=True, slots=True)
class TutorModel:
    name: str
    prices: PriceTier
    context_window: int
    max_input_tokens: int
    max_output_tokens: int
    long_context: LongContextPricing | None = None

    def tier(self, input_tokens: int) -> PriceTier:
        if self.long_context is not None and input_tokens > self.long_context.threshold:
            return self.long_context.prices
        return self.prices

    @property
    def input_ceiling(self) -> int:
        """The most input one request may carry: below the long-context step when there is one."""

        ceiling = self.max_input_tokens
        if self.long_context is not None:
            ceiling = min(ceiling, self.long_context.threshold)
        return ceiling


def _tier(prices: TokenPrices) -> PriceTier:
    return PriceTier(
        input=prices.input,
        cached_input=prices.cached_input,
        cache_write=prices.cache_write if prices.cache_write is not None else prices.input,
        output=prices.output,
    )


def _tutor_model(name: str, *, context_window: int, max_input_tokens: int, max_output_tokens: int) -> TutorModel:
    """A tutor model priced from the shared OpenAI price table (`domain.ai_cost.pricing`)."""

    prices = OPENAI_PRICES[name]
    long_context = None
    if prices.long_context_threshold is not None and prices.long_context is not None:
        long_context = LongContextPricing(threshold=prices.long_context_threshold, prices=_tier(prices.long_context))
    return TutorModel(
        name=name,
        prices=_tier(prices.standard),
        context_window=context_window,
        max_input_tokens=max_input_tokens,
        max_output_tokens=max_output_tokens,
        long_context=long_context,
    )


# The models a class may pick, priced from the shared table.
TUTOR_MODELS: tuple[TutorModel, ...] = (
    _tutor_model("gpt-6-luna", context_window=1_050_000, max_input_tokens=922_000, max_output_tokens=128_000),
    _tutor_model("gpt-5.6-luna", context_window=1_050_000, max_input_tokens=922_000, max_output_tokens=128_000),
)


def call_cost_usd(
    model: TutorModel,
    *,
    input_tokens: int,
    output_tokens: int,
    cached_tokens: int = 0,
    cache_write_tokens: int = 0,
) -> Decimal:
    """One call's price. Logged input includes cached and cache-write input.

    Cache writes are priced at the 30-minute rate; the runtime pins that lifetime.
    """

    input_value = max(0, input_tokens)
    cached = min(max(0, cached_tokens), input_value)
    written = min(max(0, cache_write_tokens), input_value - cached)
    tier = model.tier(input_value)
    return (
        (input_value - cached - written) * tier.input
        + cached * tier.cached_input
        + written * tier.cache_write
        + max(0, output_tokens) * tier.output
    ) / _MILLION


def usd_to_tokens(cost: Decimal, model: TutorModel) -> Decimal:
    """Express a price in the uncached input tokens of a model, the unit Tutor limits count in."""

    return cost * _MILLION / model.prices.input


def tokens_to_usd(tokens: int, model: TutorModel) -> Decimal:
    return Decimal(tokens) * model.prices.input / _MILLION


__all__ = [
    "LongContextPricing",
    "PriceTier",
    "TUTOR_MODELS",
    "TutorModel",
    "call_cost_usd",
    "tokens_to_usd",
    "usd_to_tokens",
]
