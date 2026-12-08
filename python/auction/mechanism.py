from dataclasses import dataclass, field
from typing import Any

from auction.bidders import SYNTHETIC_BIDDERS
from auction.bitmask import build_mask
from auction.proxy import (
    retrieve_items_by_profile,
    proxy_best_bid,
    full_catalogue_proxy_bid,
)
from auction.oracle import check_denominator_applies, solve_oracle_allocation
from auction.retrieval import list_items
from auction.validation import validate_bid, violation_codes
from auction.wdp import solve


@dataclass
class RoundBid:
    bid_id: int
    round_id: int
    bidder_id: int
    bidder_name: str
    item_ids: list[int]
    item_names: list[str]
    price_cents: int
    item_mask: int
    retrieved_item_ids: list[int]
    retrieved_item_names: list[str]
    action: str = "TARGET_BUNDLE"


@dataclass
class RejectedBid:
    round_id: int
    bidder_id: int
    bidder_name: str
    action: dict[str, Any]
    retrieved_item_ids: list[int]
    retrieved_item_names: list[str]
    reason_codes: list[str]


@dataclass
class MechanismResult:
    auction_id: int
    item_count: int
    full_proxy_value_cents: int
    full_allocation_value_cents: int
    full_winning_bids: list[dict[str, Any]]
    oracle_allocation_value_cents: int
    oracle_allocation: list[dict[str, Any]]
    rounds: list[dict[str, Any]] = field(default_factory=list)
    accepted_bids: list[dict[str, Any]] = field(default_factory=list)
    rejected_bids: list[RejectedBid] = field(default_factory=list)


def money(cents: int) -> str:
    return f"£{cents / 100:.2f}"


def _items_by_id(items: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    return {item["item_id"]: item for item in items}


def _mask_for_item_ids(items: list[dict[str, Any]], item_ids: list[int]) -> int:
    lookup = _items_by_id(items)
    bit_indexes = [lookup[item_id]["bit_index"] for item_id in item_ids]
    return build_mask(bit_indexes)


def _bidder_name_by_id() -> dict[int, str]:
    return {
        bidder["bidder_id"]: bidder["name"]
        for bidder in SYNTHETIC_BIDDERS
    }


def _make_solver_bid(record: RoundBid) -> dict[str, Any]:
    return {
        "bid_id": record.bid_id,
        "bidder_id": record.bidder_id,
        "price_cents": record.price_cents,
        "item_mask": record.item_mask,
        "round_id": record.round_id,
        "item_ids": record.item_ids,
        "item_names": record.item_names,
        "bidder_name": record.bidder_name,
    }


def _compute_full_catalogue_reference(
    items: list[dict[str, Any]],
    max_bundle_size: int,
) -> tuple[int, int, list[dict[str, Any]]]:
    """
    Full-catalogue deterministic proxy reference.

    This is not the proposed RAG system. It is the reference case where
    every synthetic proxy can inspect the full catalogue.
    """
    full_bids = []
    bid_id = 1

    for bidder in SYNTHETIC_BIDDERS:
        action = full_catalogue_proxy_bid(
            bidder=bidder,
            all_items=items,
            max_bundle_size=max_bundle_size,
        )

        if action["action"] != "TARGET_BUNDLE":
            continue

        item_ids = action["item_ids"]
        full_bids.append({
            "bid_id": bid_id,
            "bidder_id": bidder["bidder_id"],
            "bidder_name": bidder["name"],
            "price_cents": action["valuation_cents"],
            "item_mask": _mask_for_item_ids(items, item_ids),
            "item_ids": item_ids,
            "item_names": action["item_names"],
        })
        bid_id += 1

    full_proxy_value = sum(bid["price_cents"] for bid in full_bids)
    full_allocation = solve(
        full_bids,
        enforce_one_bundle_per_bidder=True,
        prefer_cpp=True,
    )

    return (
        full_proxy_value,
        full_allocation["total_value_cents"],
        full_allocation["winning_bids"],
    )


def _round_retrieval(
    items: list[dict[str, Any]],
    bidder: dict[str, Any],
    top_k: int,
    retrieval_mode: str,
    semantic_ranker=None,
) -> list[dict[str, Any]]:
    """
    retrieval_mode:
      - "rag":      bidder-specific top-k lexical retrieval
      - "semantic": bidder-specific top-k embedding retrieval (BGE)
      - "full":     full-catalogue baseline mode
    """
    if retrieval_mode == "full":
        return items

    if retrieval_mode == "rag":
        return retrieve_items_by_profile(
            items=items,
            bidder=bidder,
            limit=top_k,
        )

    if retrieval_mode == "semantic":
        if semantic_ranker is None:
            raise ValueError("semantic retrieval requires a prebuilt ranker")
        return semantic_ranker(items, bidder)[:top_k]

    raise ValueError(f"Unknown retrieval_mode: {retrieval_mode}")


def run_retrieval_augmented_mechanism(
    conn,
    auction_id: int = 1,
    top_k_by_round: list[int] | tuple[int, ...] = (3, 5, 8),
    max_bundle_size: int = 3,
    retrieval_mode: str = "rag",
    keep_bid_history: bool = True,
    enforce_reserve: bool = True,
    proxy_fn=None,
) -> MechanismResult:
    """
    Runs a simplified retrieval-augmented iterative proxy auction.

    Each round:
      1. each bidder receives a retrieval-limited catalogue context
      2. the proxy emits a structured action
      3. the bid verifier accepts/rejects the action
      4. accepted bids enter the active bid set
      5. the winner-determination solver computes provisional allocation
      6. round metrics are recorded

    proxy_fn:
      The bidding agent, called as proxy_fn(bidder, candidate_items,
      max_bundle_size) -> action dict. Defaults to the deterministic
      proxy_best_bid; pass auction.llm_proxy.llm_proxy_bid to run Qwen
      through the same mechanism. The full-catalogue reference stays
      deterministic either way, since it is the upper-bound baseline.

    keep_bid_history:
      True  -> accepted bids from previous rounds remain available to solver.
               Solver still enforces at most one winning bundle per bidder.
      False -> each bidder's newest accepted bid replaces their previous bids.
    """
    items = list_items(conn, auction_id)
    item_count = len(items)

    if item_count == 0:
        raise ValueError(f"No active items found for auction_id={auction_id}")

    if proxy_fn is None:
        proxy_fn = proxy_best_bid

    # Built once (embedding every item is expensive); only when needed.
    semantic_ranker = None
    if retrieval_mode == "semantic":
        from auction.embeddings import make_inmemory_semantic_ranker
        semantic_ranker = make_inmemory_semantic_ranker(items)

    (
        full_proxy_value,
        full_allocation_value,
        full_winning_bids,
    ) = _compute_full_catalogue_reference(
        items=items,
        max_bundle_size=max_bundle_size,
    )

    # True allocative optimum over every possible bundle per bidder.
    # This is the efficiency denominator: no run can exceed it, so
    # allocation efficiency is guaranteed <= 100%.
    oracle = solve_oracle_allocation(
        items=items,
        bidders=SYNTHETIC_BIDDERS,
        max_bundle_size=max_bundle_size,
    )

    result = MechanismResult(
        auction_id=auction_id,
        item_count=item_count,
        full_proxy_value_cents=full_proxy_value,
        full_allocation_value_cents=full_allocation_value,
        full_winning_bids=full_winning_bids,
        oracle_allocation_value_cents=oracle["total_value_cents"],
        oracle_allocation=oracle["allocation"],
    )

    accepted_records: list[RoundBid] = []
    next_bid_id = 1

    for round_id, top_k in enumerate(top_k_by_round, start=1):
        round_accepted: list[RoundBid] = []
        round_rejected: list[RejectedBid] = []
        round_proxy_value = 0

        for bidder in SYNTHETIC_BIDDERS:
            retrieved_items = _round_retrieval(
                items=items,
                bidder=bidder,
                top_k=top_k,
                retrieval_mode=retrieval_mode,
                semantic_ranker=semantic_ranker,
            )

            retrieved_item_ids = [item["item_id"] for item in retrieved_items]
            retrieved_item_names = [item["name"] for item in retrieved_items]

            action = proxy_fn(bidder, retrieved_items, max_bundle_size)

            if action["action"] != "TARGET_BUNDLE":
                rejected = RejectedBid(
                    round_id=round_id,
                    bidder_id=bidder["bidder_id"],
                    bidder_name=bidder["name"],
                    action=action,
                    retrieved_item_ids=retrieved_item_ids,
                    retrieved_item_names=retrieved_item_names,
                    reason_codes=["CHECK_NO_TARGET_BUNDLE"],
                )
                round_rejected.append(rejected)
                result.rejected_bids.append(rejected)
                continue

            item_ids = action["item_ids"]
            price_cents = action["valuation_cents"]

            shown_item_ids = None if retrieval_mode == "full" else retrieved_item_ids

            verification = validate_bid(
                item_ids=item_ids,
                price_cents=price_cents,
                bidder=bidder,
                catalogue_items=items,
                shown_item_ids=shown_item_ids,
                committed_cents=0,
                max_bundle_size=max_bundle_size,
                enforce_reserve=enforce_reserve,
            )

            if not verification["valid"]:
                rejected = RejectedBid(
                    round_id=round_id,
                    bidder_id=bidder["bidder_id"],
                    bidder_name=bidder["name"],
                    action=action,
                    retrieved_item_ids=retrieved_item_ids,
                    retrieved_item_names=retrieved_item_names,
                    reason_codes=violation_codes(verification),
                )
                round_rejected.append(rejected)
                result.rejected_bids.append(rejected)
                continue

            record = RoundBid(
                bid_id=next_bid_id,
                round_id=round_id,
                bidder_id=bidder["bidder_id"],
                bidder_name=bidder["name"],
                item_ids=item_ids,
                item_names=action["item_names"],
                price_cents=price_cents,
                item_mask=_mask_for_item_ids(items, item_ids),
                retrieved_item_ids=retrieved_item_ids,
                retrieved_item_names=retrieved_item_names,
            )
            next_bid_id += 1

            if not keep_bid_history:
                accepted_records = [
                    bid for bid in accepted_records
                    if bid.bidder_id != bidder["bidder_id"]
                ]

            accepted_records.append(record)
            round_accepted.append(record)
            round_proxy_value += price_cents

        solver_bids = [_make_solver_bid(bid) for bid in accepted_records]
        allocation = solve(
            solver_bids,
            enforce_one_bundle_per_bidder=True,
            prefer_cpp=True,
        )

        accepted_count = len(round_accepted)
        rejected_count = len(round_rejected)
        total_round_actions = accepted_count + rejected_count

        hallucinated_rejections = sum(
            1
            for rejected in round_rejected
            if "HALLUCINATED_ITEM" in rejected.reason_codes
        )

        context_fraction = (
            1.0
            if retrieval_mode == "full"
            else min(top_k, item_count) / item_count
        )

        # The denominator allows one bundle per bidder. Verify the allocation
        # does too, before dividing by it.
        check_denominator_applies(allocation["winning_bids"])

        round_metrics = {
            "round_id": round_id,
            "top_k": item_count if retrieval_mode == "full" else top_k,
            "context_fraction": context_fraction,
            "accepted_count": accepted_count,
            "rejected_count": rejected_count,
            "rejection_rate": (
                rejected_count / total_round_actions
                if total_round_actions else 0.0
            ),
            "hallucinated_rejections": hallucinated_rejections,
            "round_proxy_value_cents": round_proxy_value,
            "round_proxy_value_efficiency": (
                round_proxy_value / full_proxy_value
                if full_proxy_value else 0.0
            ),
            "cumulative_accepted_bids": len(accepted_records),
            "allocation_value_cents": allocation["total_value_cents"],
            "allocation_efficiency": (
                allocation["total_value_cents"] / oracle["total_value_cents"]
                if oracle["total_value_cents"] else 0.0
            ),
            "allocation_vs_single_bid_reference": (
                allocation["total_value_cents"] / full_allocation_value
                if full_allocation_value else 0.0
            ),
            "solver_engine": allocation.get("engine", "unknown"),
            "winning_bids": allocation["winning_bids"],
            "accepted_bids": [_make_solver_bid(bid) for bid in round_accepted],
            "rejected_bids": round_rejected,
        }

        result.rounds.append(round_metrics)

    result.accepted_bids = [_make_solver_bid(bid) for bid in accepted_records]

    return result