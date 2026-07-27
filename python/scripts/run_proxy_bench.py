from auction.db import get_conn
from auction.bidders import SYNTHETIC_BIDDERS
from auction.retrieval import list_items
from auction.proxy import full_catalogue_proxy_bid, rag_proxy_bid


def format_money(cents):
    return f"£{cents / 100:.2f}"


def bundle_overlap(full_action, rag_action):
    full_ids = set(full_action.get("item_ids", []))
    rag_ids = set(rag_action.get("item_ids", []))

    if not full_ids:
        return 0.0

    return len(full_ids & rag_ids) / len(full_ids)


def retrieval_recall(full_action, rag_action):
    full_ids = set(full_action.get("item_ids", []))
    retrieved_ids = set(rag_action.get("retrieved_item_ids", []))

    if not full_ids:
        return 0.0

    return len(full_ids & retrieved_ids) / len(full_ids)


def evaluate_top_k(items, top_k):
    total_full = 0
    total_rag = 0
    total_bundle_overlap = 0
    total_retrieval_recall = 0

    rows = []

    for bidder in SYNTHETIC_BIDDERS:
        full_action = full_catalogue_proxy_bid(
            bidder=bidder,
            all_items=items,
            max_bundle_size=3,
        )

        rag_action = rag_proxy_bid(
            bidder=bidder,
            all_items=items,
            top_k=top_k,
            max_bundle_size=3,
        )

        full_value = full_action.get("valuation_cents", 0)
        rag_value = rag_action.get("valuation_cents", 0)

        value_efficiency = rag_value / full_value if full_value else 0.0
        overlap = bundle_overlap(full_action, rag_action)
        recall = retrieval_recall(full_action, rag_action)

        total_full += full_value
        total_rag += rag_value
        total_bundle_overlap += overlap
        total_retrieval_recall += recall

        rows.append({
            "bidder": bidder["name"],
            "full_bundle": full_action.get("item_names", []),
            "rag_bundle": rag_action.get("item_names", []),
            "full_value": full_value,
            "rag_value": rag_value,
            "value_efficiency": value_efficiency,
            "bundle_overlap": overlap,
            "retrieval_recall": recall,
            "retrieved_count": rag_action.get("retrieved_count", 0),
        })

    n = len(SYNTHETIC_BIDDERS)

    return {
        "top_k": top_k,
        "total_full": total_full,
        "total_rag": total_rag,
        "overall_efficiency": total_rag / total_full if total_full else 0.0,
        "avg_bundle_overlap": total_bundle_overlap / n if n else 0.0,
        "avg_retrieval_recall": total_retrieval_recall / n if n else 0.0,
        "rows": rows,
    }


def main():
    auction_id = 1
    top_k_values = [2, 3, 4, 5, 6, 8, 12]

    with get_conn() as conn:
        items = list_items(conn, auction_id)

    print(f"Loaded {len(items)} items from auction_id={auction_id}")
    print()

    print("Proxy retrieval-budget benchmark")
    print("================================")
    print()

    print(
        f"{'top_k':>5} | "
        f"{'context %':>9} | "
        f"{'value eff.':>10} | "
        f"{'retrieval recall':>16} | "
        f"{'bundle overlap':>14} | "
        f"{'rag value':>12} | "
        f"{'full value':>12}"
    )

    print("-" * 95)

    all_results = []

    for top_k in top_k_values:
        result = evaluate_top_k(items, top_k)
        all_results.append(result)

        context_fraction = top_k / len(items)

        print(
            f"{top_k:>5} | "
            f"{context_fraction:>8.2%} | "
            f"{result['overall_efficiency']:>9.2%} | "
            f"{result['avg_retrieval_recall']:>15.2%} | "
            f"{result['avg_bundle_overlap']:>13.2%} | "
            f"{format_money(result['total_rag']):>12} | "
            f"{format_money(result['total_full']):>12}"
        )

    print()
    print("Detailed view for smallest and largest retrieval budgets")
    print("=======================================================")

    for result in [all_results[0], all_results[-1]]:
        print()
        print(f"top_k={result['top_k']}")
        print("-" * 80)

        for row in result["rows"]:
            print(f"Bidder: {row['bidder']}")
            print(f"  Full bundle: {row['full_bundle']}")
            print(f"  RAG bundle:  {row['rag_bundle']}")
            print(f"  Value efficiency: {row['value_efficiency']:.2%}")
            print(f"  Retrieval recall: {row['retrieval_recall']:.2%}")
            print(f"  Bundle overlap:   {row['bundle_overlap']:.2%}")
            print()


if __name__ == "__main__":
    main()