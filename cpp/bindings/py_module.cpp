#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "auction/solver.hpp"

namespace py = pybind11;

// (bid_id, bidder_id, price_cents, mask_hex)
using RawBid = std::tuple<std::int64_t, std::int64_t, std::int64_t, std::string>;

static std::pair<std::int64_t, std::vector<std::int64_t>> solve_py(
    const std::vector<RawBid>& raw_bids, bool enforce_one_bundle_per_bidder) {
    std::vector<auction::Bid> bids;
    bids.reserve(raw_bids.size());

    for (const auto& [bid_id, bidder_id, price_cents, mask_hex] : raw_bids) {
        bids.push_back(auction::Bid{
            bid_id, bidder_id, price_cents, auction::Mask256::from_hex(mask_hex)});
    }

    auction::Solution solution;
    {
        py::gil_scoped_release release;
        solution = auction::solve_winner_determination(
            std::move(bids), enforce_one_bundle_per_bidder);
    }

    return {solution.total_value_cents, std::move(solution.winning_bid_ids)};
}

PYBIND11_MODULE(auction_core, m) {
    m.doc() = "C++ winner determination core for the combinatorial auction testbed";

    m.def("solve_winner_determination", &solve_py,
          py::arg("bids"), py::arg("enforce_one_bundle_per_bidder") = true,
          "Exact branch-and-bound WDP. bids: list of "
          "(bid_id, bidder_id, price_cents, mask_hex_64char). "
          "Returns (total_value_cents, winning_bid_ids).");
}
