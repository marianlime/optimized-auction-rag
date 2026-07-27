#pragma once

#include <cstdint>
#include <vector>

#include "auction/mask256.hpp"

namespace auction {

struct Bid {
    std::int64_t bid_id;
    std::int64_t bidder_id;
    std::int64_t price_cents;
    Mask256 item_mask;
};

struct Solution {
    std::int64_t total_value_cents = 0;
    std::vector<std::int64_t> winning_bid_ids;
};

// Exact winner determination via depth-first branch and bound.
// Equivalent to the Python reference solver in python/auction/solver.py,
// with suffix-sum pruning on remaining bid value.
Solution solve_winner_determination(std::vector<Bid> bids,
                                    bool enforce_one_bundle_per_bidder = true);

}  // namespace auction
