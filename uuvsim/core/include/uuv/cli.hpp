#pragma once
// "--key value" command-line overrides for Config, shared by uuv_viz and
// uuv_bench. Keys match the Config field names (e.g. --n 20 --slip 0.1
// --info rao --known_position 1).

#include <cstdlib>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "uuv/config.hpp"

namespace uuv {

// Returns true if `key` names a Config field (and applies `val`).
inline bool apply_config_arg(Config& c, const std::string& key, const std::string& val) {
    auto I = [&](int& f) { f = std::stoi(val); return true; };
    auto D = [&](double& f) { f = std::stod(val); return true; };
    if (key == "n") return I(c.n);
    if (key == "r") return I(c.r);
    if (key == "L") return I(c.L);
    if (key == "q") {
        std::vector<double> q;
        std::stringstream ss(val);
        std::string part;
        while (std::getline(ss, part, ',')) q.push_back(std::stod(part));
        if (q.empty()) throw std::invalid_argument("--q requires comma-separated probabilities");
        c.q = q;
        return true;
    }
    if (key == "world_q") {
        std::vector<double> q;
        std::stringstream ss(val);
        std::string part;
        while (std::getline(ss, part, ',')) q.push_back(std::stod(part));
        c.world_q = q;
        return true;
    }
    if (key == "world_mines") return I(c.world_mines);
    if (key == "world_scale") return I(c.world_scale);
    if (key == "world_mines_in_area") { c.world_mines_in_area = (val == "1" || val == "true"); return true; }
    if (key == "seabed") { c.seabed = (val == "1" || val == "true"); return true; }
    if (key == "seabed_seed") { c.seabed_seed = std::stoll(val); return true; }
    if (key == "depth_shore") return D(c.depth_shore);
    if (key == "depth_deep") return D(c.depth_deep);
    if (key == "depth_relief") return D(c.depth_relief);
    if (key == "depth_obs") { c.depth_obs = (val == "1" || val == "true"); if (c.depth_obs) c.seabed = true; return true; }
    if (key == "depth_max") return D(c.depth_max);
    if (key == "depth_sigma") return D(c.depth_sigma);
    if (key == "mag_map") { c.mag_map = (val == "1" || val == "true"); return true; }
    if (key == "mag_mines") { c.mag_mines = (val == "1" || val == "true"); return true; }
    if (key == "mag_seed") { c.mag_seed = std::stoll(val); return true; }
    if (key == "cell_m") return D(c.cell_m);
    if (key == "mag_height") return D(c.mag_height);
    if (key == "mag_moment_mine") return D(c.mag_moment_mine);
    if (key == "mag_moment_object") return D(c.mag_moment_object);
    if (key == "mag_object_none") return D(c.mag_object_none);
    if (key == "mag_range") return I(c.mag_range);
    if (key == "mag_map_sd") return D(c.mag_map_sd);
    if (key == "mag_map_scale") return D(c.mag_map_scale);
    if (key == "mag_map_err_sd") return D(c.mag_map_err_sd);
    if (key == "mag_sigma") return D(c.mag_sigma);
    if (key == "mag_drift_sd") return D(c.mag_drift_sd);
    if (key == "mag_drift_tau") return D(c.mag_drift_tau);
    if (key == "mag_outlier") return D(c.mag_outlier);
    if (key == "mag_exact") return I(c.mag_exact);
    if (key == "inspect") { c.inspect = (val == "1" || val == "true"); return true; }
    if (key == "id_radius") return I(c.id_radius);
    if (key == "id_acc") return D(c.id_acc);
    if (key == "mission") { c.mission = (val == "1" || val == "true"); return true; }
    if (key == "home_size") return I(c.home_size);
    if (key == "home_r0") return I(c.home_r0);
    if (key == "home_c0") return I(c.home_c0);
    if (key == "area_r0") return I(c.area_r0);
    if (key == "area_r1") return I(c.area_r1);
    if (key == "area_c0") return I(c.area_c0);
    if (key == "area_c1") return I(c.area_c1);
    if (key == "clear_target") return D(c.clear_target);
    if (key == "declare_p") return D(c.declare_p);
    if (key == "lambda_clear") return D(c.lambda_clear);
    if (key == "lambda_move") return D(c.lambda_move);
    if (key == "mission_reward") return D(c.mission_reward);
    if (key == "world_objects") return I(c.world_objects);
    if (key == "slip") return D(c.slip);
    if (key == "eps") return D(c.eps);
    if (key == "sonar_class") return D(c.sonar_class);
    if (key == "p0") return I(c.p0);
    if (key == "known_position") { c.known_position = (val == "1" || val == "true"); return true; }
    if (key == "initial_scan") { c.initial_scan = (val == "1" || val == "true"); return true; }
    if (key == "safe_launch") { c.safe_launch = (val == "1" || val == "true"); return true; }
    if (key == "boundary") { c.boundary = val; return true; }
    if (key == "d_min") return D(c.d_min);
    if (key == "lambda_exp") return D(c.lambda_exp);
    if (key == "lambda_mine") return D(c.lambda_mine);
    if (key == "lambda_obj") return D(c.lambda_obj);
    if (key == "beta") return D(c.beta);
    if (key == "strike_mine") return D(c.strike_mine);
    if (key == "strike_obj") return D(c.strike_obj);
    if (key == "mine_trigger") return D(c.mine_trigger);
    if (key == "objects_block") { c.objects_block = (val == "1" || val == "true"); return true; }
    if (key == "stay_no_slip") { c.stay_no_slip = (val == "1" || val == "true"); return true; }
    if (key == "safety_eval") { c.safety_eval = val; return true; }
    if (key == "shield_delta") return D(c.shield_delta);
    if (key == "info") {
        if (val == "shannon") c.info = InfoMeasure::Shannon;
        else if (val == "rao") c.info = InfoMeasure::Rao;
        else if (val == "mine") c.info = InfoMeasure::Mine;
        else throw std::invalid_argument("--info must be shannon, rao or mine");
        return true;
    }
    if (key == "horizon") return I(c.horizon);
    if (key == "particles") return I(c.particles);
    if (key == "resample_threshold") return D(c.resample_threshold);
    if (key == "rh_depth") return I(c.rh_depth);
    if (key == "rh_samples") return I(c.rh_samples);
    if (key == "mcts_sims") return I(c.mcts_sims);
    if (key == "mcts_depth") return I(c.mcts_depth);
    if (key == "rollout_depth") return I(c.rollout_depth);
    if (key == "ucb_c") return D(c.ucb_c);
    if (key == "pw_k") return D(c.pw_k);
    if (key == "pw_alpha") return D(c.pw_alpha);
    if (key == "rollout_eps") return D(c.rollout_eps);
    if (key == "threads") return I(c.threads);
    if (key == "path_risk_weight") return D(c.path_risk_weight);
    if (key == "path_block") return D(c.path_block);
    if (key == "dest_horizon") return I(c.dest_horizon);
    if (key == "dest_samples") return I(c.dest_samples);
    if (key == "dest_area_targets") return I(c.dest_area_targets);
    if (key == "dest_frontier_targets") return I(c.dest_frontier_targets);
    if (key == "dest_sweep") { c.dest_sweep = (val == "1" || val == "true"); return true; }
    if (key == "dest_check") { c.dest_check = (val == "1" || val == "true"); return true; }
    if (key == "dest_base") return I(c.dest_base);
    if (key == "abs_region") return I(c.abs_region);
    if (key == "abs_sims") return I(c.abs_sims);
    if (key == "abs_scenarios") return I(c.abs_scenarios);
    if (key == "abs_depth") return I(c.abs_depth);
    if (key == "abs_macro_len") return I(c.abs_macro_len);
    if (key == "abs_regions_k") return I(c.abs_regions_k);
    if (key == "abs_ucb_c") return D(c.abs_ucb_c);
    if (key == "abs_reloc") { c.abs_reloc = (val == "1" || val == "true"); return true; }
    if (key == "abs_shield_paths") { c.abs_shield_paths = (val == "1" || val == "true"); return true; }
    if (key == "abs_commit") { c.abs_commit = (val == "1" || val == "true"); return true; }
    if (key == "abs_inspect_cluster") { c.abs_inspect_cluster = (val == "1" || val == "true"); return true; }
    if (key == "abs_reloc_hpos") return D(c.abs_reloc_hpos);
    if (key == "mcts_cc") { c.mcts_cc = (val == "1" || val == "true"); return true; }
    if (key == "cc_budget") return D(c.cc_budget);
    if (key == "cc_alpha") return D(c.cc_alpha);
    if (key == "cc_lambda0") return D(c.cc_lambda0);
    if (key == "cc_lambda_max") return D(c.cc_lambda_max);
    if (key == "eval") { c.eval = val; return true; }
    if (key == "value_net") { c.value_net = val; c.eval = "net"; return true; }
    return false;
}

}  // namespace uuv
