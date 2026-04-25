#ifndef BRANCH_GSHARE_H2P_H
#define BRANCH_GSHARE_H2P_H

#include <array>
#include <bitset>
#include <cstdint>
#include <deque>

#include "address.h"
#include "modules.h"
#include "msl/fwcounter.h"

/**
 * GShare+H2P (Hard-to-Predict) Hybrid Branch Predictor
 * 
 * Architecture:
 * 1. GShare: A standard global history predictor for "easy" branches.
 * 2. Perceptron: A more complex neural-based predictor for "hard" branches.
 * 3. H2P Meta-predictor: A table of counters that tracks which branches are 
 *    frequently mispredicted by GShare and "promotes" them to Perceptron.
 */
class gshare_h2p : public champsim::modules::branch_predictor {
public:
  // Predictor Configuration
  static constexpr std::size_t GS_SIZE = 16384;      // GShare Pattern History Table size
  static constexpr std::size_t GH_BITS = 14;         // GShare Global History bits
  static constexpr std::size_t H2P_SIZE = 1024;      // Hardness-to-Predict table entries
  static constexpr std::size_t PERC_HISTORY_BITS = 16; // Perceptron history length
  static constexpr std::size_t H2P_THRESH = 5;       // Threshold to use Perceptron
  static constexpr std::size_t MAX_STATE_ENTRIES = 128; // Max pending branches tracked
  static constexpr std::size_t DECAY_PERIOD = 32768; // IP-based decay for hardness
  static constexpr int PERC_WEIGHT_MIN = -127;       // Perceptron weight floor
  static constexpr int PERC_WEIGHT_MAX = 127;        // Perceptron weight ceiling
  static constexpr int LOW_CONFIDENCE_THRESHOLD = 24; // Training threshold for Perceptron

  /**
   * Tracks the state of a branch from prediction to resolution.
   */
  struct branch_state {
    champsim::address ip{};
    std::bitset<GH_BITS> gshare_history_at_predict{};
    std::bitset<PERC_HISTORY_BITS> perceptron_history_at_predict{};
    bool prediction = false;
    bool used_perceptron = false;
    std::size_t h2p_index = 0;
    int perceptron_score = 0;
  };

  // Predictor Structures
  std::array<champsim::msl::fwcounter<2>, GS_SIZE> pht{}; // Pattern History Table (GShare)
  std::array<uint8_t, H2P_SIZE> h2p_ctr{};                 // Hardness counters
  std::array<int16_t, H2P_SIZE> perc_bias{};               // Perceptron bias weights
  std::array<std::array<int16_t, PERC_HISTORY_BITS>, H2P_SIZE> perc_w{}; // Perceptron feature weights
  
  std::bitset<GH_BITS> ghr{};                         // Global History Register (GShare)
  std::bitset<PERC_HISTORY_BITS> perceptron_history{}; // Global History Register (Perceptron)
  std::deque<branch_state> state_buf{};               // Queue for speculative branch state

  // Instrumentation Counters
  std::uint64_t total_predictions = 0;
  std::uint64_t gshare_predictions = 0;
  std::uint64_t perceptron_predictions = 0;
  std::uint64_t hard_predictions = 0;
  std::uint64_t perceptron_trains = 0;
  std::uint64_t perceptron_train_mispred = 0;
  std::uint64_t perceptron_train_low_conf = 0;
  std::uint64_t h2p_promotions = 0;
  std::uint64_t h2p_decay_passes = 0;
  std::uint64_t h2p_decay_cells = 0;

  using branch_predictor::branch_predictor;
  ~gshare_h2p();

  // Internal Logic
  [[nodiscard]] static std::size_t gshare_index(champsim::address ip, std::bitset<GH_BITS> history);
  [[nodiscard]] static std::size_t h2p_index(champsim::address ip);
  [[nodiscard]] static int perceptron_score(int16_t bias, const std::array<int16_t, PERC_HISTORY_BITS>& weights, std::bitset<PERC_HISTORY_BITS> history);
  static void train_perceptron(int16_t& bias, std::array<int16_t, PERC_HISTORY_BITS>& weights, std::bitset<PERC_HISTORY_BITS> history, bool taken);
  void decay_hardness_table();

  // Interface Methods
  bool predict_branch(champsim::address ip);
  void last_branch_result(champsim::address ip, champsim::address branch_target, bool taken, uint8_t branch_type);
};

#endif
