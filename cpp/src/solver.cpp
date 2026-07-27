#include "auction/solver.hpp"

#include <algorithm>
#include <unordered_map>

namespace auction {

namespace {

struct SearchState {
    const std::vector<Bid>* bids;
    const std::vector<std::int64_t>* suffix_value;  // sum of prices from index i onward
    const std::vector<int>* bidder_index;           // dense bidder index per bid
    bool enforce_one_bundle_per_bidder;

    std::int64_t best_value = 0;
    std::vector<std::size_t> best_chosen;

    Mask256 used_mask;
    std::vector<std::uint8_t> bidder_used;
    std::vector<std::size_t> chosen;

    void dfs(std::size_t index, std::int64_t current_value) {
        // Bound: even taking every remaining bid cannot beat the incumbent.
        if (current_value + (*suffix_value)[index] <= best_value) {
            return;
        }

        if (index == bids->size()) {
            // current_value > best_value is implied by the bound above
            best_value = current_value;
            best_chosen = chosen;
            return;
        }

        const Bid& bid = (*bids)[index];
        const int b_idx = (*bidder_index)[index];

        const bool bidder_conflict =
            enforce_one_bundle_per_bidder && bidder_used[static_cast<std::size_t>(b_idx)];

        // Take the bid first: with bids sorted by price descending this finds
        // strong incumbents early, which tightens the bound.
        if (!bidder_conflict && !used_mask.intersects(bid.item_mask)) {
            used_mask.set_union(bid.item_mask);
            bidder_used[static_cast<std::size_t>(b_idx)] = 1;
            chosen.push_back(index);

            dfs(index + 1, current_value + bid.price_cents);

            chosen.pop_back();
            bidder_used[static_cast<std::size_t>(b_idx)] = 0;
            used_mask.clear_bits_of(bid.item_mask);
        }

        // clear_bits_of is only a valid undo because a bid's items were
        // disjoint from used_mask when taken (intersects() was false).

        dfs(index + 1, current_value);
    }
};

}  // namespace

Solution solve_winner_determination(std::vector<Bid> bids,
                                    bool enforce_one_bundle_per_bidder) {
    std::sort(bids.begin(), bids.end(), [](const Bid& a, const Bid& b) {
        return a.price_cents > b.price_cents;
    });

    const std::size_t n = bids.size();

    std::vector<std::int64_t> suffix_value(n + 1, 0);
    for (std::size_t i = n; i-- > 0;) {
        suffix_value[i] = suffix_value[i + 1] + bids[i].price_cents;
    }

    std::unordered_map<std::int64_t, int> bidder_to_index;
    std::vector<int> bidder_index(n);
    for (std::size_t i = 0; i < n; ++i) {
        auto [it, inserted] = bidder_to_index.try_emplace(
            bids[i].bidder_id, static_cast<int>(bidder_to_index.size()));
        bidder_index[i] = it->second;
    }

    SearchState state;
    state.bids = &bids;
    state.suffix_value = &suffix_value;
    state.bidder_index = &bidder_index;
    state.enforce_one_bundle_per_bidder = enforce_one_bundle_per_bidder;
    state.bidder_used.assign(bidder_to_index.size(), 0);

    state.dfs(0, 0);

    Solution solution;
    solution.total_value_cents = state.best_value;
    solution.winning_bid_ids.reserve(state.best_chosen.size());
    for (std::size_t idx : state.best_chosen) {
        solution.winning_bid_ids.push_back(bids[idx].bid_id);
    }

    return solution;
}

}  // namespace auction
