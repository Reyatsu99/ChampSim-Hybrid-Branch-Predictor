#include "gshare_h2p.h"

#include <algorithm>
#include <cstdlib>
#include <iomanip>
#include <iostream>

/**
 * Generates an index for the GShare pattern history table.
 * Uses a combination of the instruction pointer (IP) and global history bits.
 * Multiple slices of the IP are XORed with the history to improve hashing distribution.
 */
std::size_t gshare_h2p::gshare_index(champsim::address ip, std::bitset<GH_BITS> history)
{
  constexpr champsim::data::bits LOG2_PHT_SIZE{champsim::lg2(GS_SIZE)};
  constexpr champsim::data::bits LENGTH{GH_BITS};

  std::size_t hash = history.to_ullong();
  // XOR multiple IP chunks to better distribute the index across the PHT
  hash ^= ip.slice<LOG2_PHT_SIZE, champsim::data::bits{}>().to<std::size_t>();
  hash ^= ip.slice<LOG2_PHT_SIZE + LENGTH, LENGTH>().to<std::size_t>();
  hash ^= ip.slice<LOG2_PHT_SIZE + 2 * LENGTH, 2 * LENGTH>().to<std::size_t>();
  
  return hash % GS_SIZE;
}

/**
 * Maps a branch address (IP) to an index in the Hardness-to-Predict (H2P) table.
 */
std::size_t gshare_h2p::h2p_index(champsim::address ip)
{
  return ip.to<uint64_t>() & (H2P_SIZE - 1);
}

/**
 * Calculates the perceptron output score.
 * A positive score predicts 'taken', negative predicts 'not taken'.
 * The magnitude indicates the predictor's confidence.
 */
int gshare_h2p::perceptron_score(int16_t bias, const std::array<int16_t, PERC_HISTORY_BITS>& weights, std::bitset<PERC_HISTORY_BITS> history)
{
  int score = bias;
  for (std::size_t i = 0; i < PERC_HISTORY_BITS; ++i) {
    // Treat bit as +1 for taken, -1 for not taken
    score += (history[i] ? weights[i] : -weights[i]);
  }
  return score;
}

/**
 * Updates perceptron weights based on the actual branch outcome.
 * Uses the Least Mean Squares (LMS) rule for training.
 */
void gshare_h2p::train_perceptron(int16_t& bias, std::array<int16_t, PERC_HISTORY_BITS>& weights, std::bitset<PERC_HISTORY_BITS> history, bool taken)
{
  const int outcome = taken ? 1 : -1;
  
  // Update bias and clamp to prevent overflow/saturation
  bias = static_cast<int16_t>(std::clamp(static_cast<int>(bias) + outcome, PERC_WEIGHT_MIN, PERC_WEIGHT_MAX));
  
  // Update historical weights: if prediction bit matched outcome, increase weight; else decrease
  for (std::size_t i = 0; i < PERC_HISTORY_BITS; ++i) {
    const int correlation = (history[i] == taken) ? 1 : -1;
    const int updated = static_cast<int>(weights[i]) + correlation;
    weights[i] = static_cast<int16_t>(std::clamp(updated, PERC_WEIGHT_MIN, PERC_WEIGHT_MAX));
  }
}

/**
 * Periodic decay of the hardness table to allow the predictor to "forget" 
 * branches that are no longer difficult to predict, giving GShare another chance.
 */
void gshare_h2p::decay_hardness_table()
{
  ++h2p_decay_passes;
  for (auto& counter : h2p_ctr) {
    if (counter > 0) {
      --counter;
      ++h2p_decay_cells;
    }
  }
}

/**
 * Main prediction logic:
 * 1. Check if the branch is "hard-to-predict" based on H2P counters.
 * 2. If hard, use Perceptron; otherwise, use GShare.
 */
bool gshare_h2p::predict_branch(champsim::address ip)
{
  ++total_predictions;
  
  const auto h_idx = h2p_index(ip);
  const bool is_hard_to_predict = (h2p_ctr[h_idx] >= H2P_THRESH);

  int score = 0;
  bool prediction = false;

  if (is_hard_to_predict) {
    // Hard branch: use the more complex but powerful Perceptron predictor
    ++perceptron_predictions;
    ++hard_predictions;
    score = perceptron_score(perc_bias[h_idx], perc_w[h_idx], perceptron_history);
    prediction = (score >= 0);
  } else {
    // Easy branch: use the simpler GShare predictor
    ++gshare_predictions;
    const auto pht_idx = gshare_index(ip, ghr);
    prediction = pht[pht_idx].value() >= (pht[pht_idx].maximum / 2);
  }

  // Store state for training when the actual result arrives later
  state_buf.push_back({ip, ghr, perceptron_history, prediction, is_hard_to_predict, h_idx, score});
  if (state_buf.size() > MAX_STATE_ENTRIES)
    state_buf.pop_front();

  return prediction;
}

/**
 * Training logic called when the branch outcome is resolved.
 */
void gshare_h2p::last_branch_result(champsim::address ip, champsim::address branch_target, bool taken, uint8_t branch_type)
{
  // Locate the speculative state for this branch
  auto state_it = std::find_if(state_buf.begin(), state_buf.end(), [ip](const auto& s) { return s.ip == ip; });
  if (state_it == state_buf.end())
    return;

  const auto state = *state_it;
  state_buf.erase(state_it);

  // 1. Update GShare PHT regardless (it's always trained in this hybrid model)
  const auto gs_idx = gshare_index(state.ip, state.gshare_history_at_predict);
  pht[gs_idx] += taken ? 1 : -1;

  // 2. Manage Hardness (H2P) table
  const bool mispredicted = (state.prediction != taken);
  if (mispredicted) {
    const bool was_easy = (h2p_ctr[state.h2p_index] < H2P_THRESH);
    h2p_ctr[state.h2p_index] = static_cast<uint8_t>(std::min(255, static_cast<int>(h2p_ctr[state.h2p_index]) + 1));
    
    // If it crossed the threshold, it's now considered "hard"
    if (was_easy && h2p_ctr[state.h2p_index] >= H2P_THRESH)
      ++h2p_promotions;
  }

  // 3. Periodic decay of hardness counters
  if ((total_predictions % DECAY_PERIOD) == 0)
    decay_hardness_table();

  // 4. Update Perceptron if mispredicted or confidence was low
  const bool low_confidence = state.used_perceptron && (std::abs(state.perceptron_score) <= LOW_CONFIDENCE_THRESHOLD);
  if (mispredicted || low_confidence) {
    ++perceptron_trains;
    if (mispredicted) ++perceptron_train_mispred;
    if (low_confidence) ++perceptron_train_low_conf;
    
    train_perceptron(perc_bias[state.h2p_index], perc_w[state.h2p_index], state.perceptron_history_at_predict, taken);
  }

  // 5. Update global history registers
  ghr <<= 1;
  ghr[0] = taken;
  perceptron_history <<= 1;
  perceptron_history[0] = taken;
}

/**
 * Print performance statistics at the end of the simulation.
 */
gshare_h2p::~gshare_h2p()
{
  if (total_predictions == 0)
    return;

  auto get_pct = [](auto n, auto d) { return d ? (100.0 * n / d) : 0.0; };
  
  std::cerr << std::fixed << std::setprecision(2);
  std::cerr << "\n--- gshare_h2p Predictor Statistics ---\n";
  std::cerr << "Total Predictions: " << total_predictions << "\n";
  std::cerr << "GShare Selection:  " << gshare_predictions << " (" << get_pct(gshare_predictions, total_predictions) << "%)\n";
  std::cerr << "Perceptron Sel.:   " << perceptron_predictions << " (" << get_pct(perceptron_predictions, total_predictions) << "%)\n";
  std::cerr << "H2P Meta-State:\n";
  std::cerr << "  Promotions:      " << h2p_promotions << "\n";
  std::cerr << "  Decay Passes:    " << h2p_decay_passes << " (Cells decayed: " << h2p_decay_cells << ")\n";
  std::cerr << "Perceptron Training:\n";
  std::cerr << "  Total Trains:    " << perceptron_trains << "\n";
  std::cerr << "    Due to Mispred: " << perceptron_train_mispred << "\n";
  std::cerr << "    Due to Low Conf:" << perceptron_train_low_conf << "\n";
  std::cerr << "---------------------------------------\n";
}
