// wdp_cli: winner determination CLI.
//
// Solve mode (default), line protocol on stdin:
//   line 1:      <n_bids> <enforce_one_bundle_per_bidder: 0|1>
//   next n:      <bid_id> <bidder_id> <price_cents> <mask_hex_64_chars>
// stdout:
//   line 1:      <total_value_cents>
//   line 2:      <winning bid ids, space separated>
//
// Bench mode:
//   wdp_cli --bench <n_bids> <n_items> <seed>
// Generates a random instance and prints solve time.

#include <chrono>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "auction/solver.hpp"

namespace {

int run_solve() {
    std::size_t n = 0;
    int enforce = 1;

    if (!(std::cin >> n >> enforce)) {
        std::cerr << "bad header line\n";
        return 1;
    }

    std::vector<auction::Bid> bids;
    bids.reserve(n);

    for (std::size_t i = 0; i < n; ++i) {
        auction::Bid bid{};
        std::string hex;

        if (!(std::cin >> bid.bid_id >> bid.bidder_id >> bid.price_cents >> hex)) {
            std::cerr << "bad bid line " << i << "\n";
            return 1;
        }

        bid.item_mask = auction::Mask256::from_hex(hex);
        bids.push_back(bid);
    }

    const auto solution = auction::solve_winner_determination(std::move(bids), enforce != 0);

    std::cout << solution.total_value_cents << "\n";
    for (std::size_t i = 0; i < solution.winning_bid_ids.size(); ++i) {
        if (i) std::cout << ' ';
        std::cout << solution.winning_bid_ids[i];
    }
    std::cout << "\n";

    return 0;
}

int run_bench(int n_bids, int n_items, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> bundle_size(1, 4);
    std::uniform_int_distribution<int> item(0, n_items - 1);
    std::uniform_int_distribution<std::int64_t> price(1000, 250000);
    std::uniform_int_distribution<std::int64_t> bidder(1, 12);

    std::vector<auction::Bid> bids;
    bids.reserve(static_cast<std::size_t>(n_bids));

    for (int i = 0; i < n_bids; ++i) {
        auction::Bid bid{};
        bid.bid_id = i + 1;
        bid.bidder_id = bidder(rng);
        bid.price_cents = price(rng);

        const int size = bundle_size(rng);
        for (int j = 0; j < size; ++j) {
            const int b = item(rng);
            bid.item_mask.w[b / 64] |= (std::uint64_t{1} << (b % 64));
        }

        bids.push_back(bid);
    }

    const auto start = std::chrono::steady_clock::now();
    const auto solution = auction::solve_winner_determination(std::move(bids), true);
    const auto elapsed = std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - start)
                             .count();

    std::cout << "n_bids=" << n_bids << " n_items=" << n_items << " seed=" << seed
              << " total=" << solution.total_value_cents
              << " winners=" << solution.winning_bid_ids.size()
              << " time_ms=" << elapsed << "\n";

    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc >= 2 && std::string(argv[1]) == "--bench") {
        if (argc != 5) {
            std::cerr << "usage: wdp_cli --bench <n_bids> <n_items> <seed>\n";
            return 1;
        }
        return run_bench(std::stoi(argv[2]), std::stoi(argv[3]),
                         static_cast<unsigned>(std::stoul(argv[4])));
    }

    return run_solve();
}
