// pybind11 bindings: `import uuvsim` (the pure-Python package re-exports these).
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "uuv/belief.hpp"
#include "uuv/episode.hpp"
#include "uuv/evaluator.hpp"
#include "uuv/policy.hpp"
#include "uuv/snapshot.hpp"

namespace py = pybind11;
using namespace uuv;

namespace {

py::array_t<double> grid(const std::vector<double>& v, int n, int L = 0) {
    std::vector<py::ssize_t> shape = {n, n};
    if (L) shape.push_back(L);
    py::array_t<double> a(shape);
    std::copy(v.begin(), v.end(), a.mutable_data());
    return a;
}

// one dict of numpy arrays (length T+1) per episode
py::dict log_to_dict(const std::vector<StepRecord>& log) {
    const size_t T = log.size();
    auto col = [&](auto get) {
        py::array_t<double> a(T);
        auto* p = a.mutable_data();
        for (size_t i = 0; i < T; ++i) p[i] = get(log[i]);
        return a;
    };
    py::dict d;
    d["t"] = col([](const StepRecord& r) { return r.t; });
    d["action"] = col([](const StepRecord& r) { return r.action; });
    d["true_pos"] = col([](const StepRecord& r) { return r.true_pos; });
    d["hamming"] = col([](const StepRecord& r) { return r.hamming; });
    d["msee_pos"] = col([](const StepRecord& r) { return r.msee_pos; });
    d["p_true_pos"] = col([](const StepRecord& r) { return r.p_true_pos; });
    d["map_accuracy"] = col([](const StepRecord& r) { return r.map_accuracy; });
    d["H_fact"] = col([](const StepRecord& r) { return r.H_fact; });
    d["H_pos"] = col([](const StepRecord& r) { return r.H_pos; });
    d["rao"] = col([](const StepRecord& r) { return r.rao; });
    d["c_safe"] = col([](const StepRecord& r) { return r.c_safe; });
    d["p_strike"] = col([](const StepRecord& r) { return r.p_strike; });
    d["c_exp"] = col([](const StepRecord& r) { return r.c_exp; });
    d["cost"] = col([](const StepRecord& r) { return r.cost; });
    d["disc_cost"] = col([](const StepRecord& r) { return r.disc_cost; });
    d["mine_exposure"] = col([](const StepRecord& r) { return r.mine_exposure; });
    d["obj_exposure"] = col([](const StepRecord& r) { return r.obj_exposure; });
    d["mine_strikes"] = col([](const StepRecord& r) { return r.mine_strikes; });
    d["obj_strikes"] = col([](const StepRecord& r) { return r.obj_strikes; });
    d["mine_occupancy"] = col([](const StepRecord& r) { return r.mine_occupancy; });
    d["obj_occupancy"] = col([](const StepRecord& r) { return r.obj_occupancy; });
    d["plan_ms"] = col([](const StepRecord& r) { return r.plan_ms; });
    d["filter_ms"] = col([](const StepRecord& r) { return r.filter_ms; });
    d["clearance"] = col([](const StepRecord& r) { return r.clearance; });
    d["c_clear"] = col([](const StepRecord& r) { return r.c_clear; });
    d["c_term"] = col([](const StepRecord& r) { return r.c_term; });
    d["cleared"] = col([](const StepRecord& r) { return r.cleared; });
    d["in_home"] = col([](const StepRecord& r) { return r.in_home; });
    d["complete"] = col([](const StepRecord& r) { return r.complete; });
    d["mines_found"] = col([](const StepRecord& r) { return r.mines_found; });
    d["false_mines"] = col([](const StepRecord& r) { return r.false_mines; });
    d["mines_total"] = col([](const StepRecord& r) { return r.mines_total; });
    d["area_mines_found"] = col([](const StepRecord& r) { return r.area_mines_found; });
    d["area_mines_total"] = col([](const StepRecord& r) { return r.area_mines_total; });
    d["cc_lambda"] = col([](const StepRecord& r) { return r.cc_lambda; });
    d["cc_hat"] = col([](const StepRecord& r) { return r.cc_hat; });
    d["edge_margin"] = col([](const StepRecord& r) { return r.edge_margin; });
    d["area_hamming"] = col([](const StepRecord& r) { return r.area_hamming; });
    d["area_accuracy"] = col([](const StepRecord& r) { return r.area_accuracy; });
    d["choice"] = col([](const StepRecord& r) { return r.choice; });
    d["depth"] = col([](const StepRecord& r) { return r.depth; });
    d["mag"] = col([](const StepRecord& r) { return r.mag; });
    d["mag_drift"] = col([](const StepRecord& r) { return r.mag_drift; });
    d["mag_drift_est"] = col([](const StepRecord& r) { return r.mag_drift_est; });
    return d;
}

Obs make_obs(const Model& m, py::array_t<int8_t, py::array::c_style | py::array::forcecast> y, int pos_hint) {
    if (y.ndim() != 1 || y.shape(0) != m.obs_len)
        throw std::invalid_argument("observation must be a 1-D int8 array of length obs_len");
    Obs o;
    o.y.assign(y.data(), y.data() + m.obs_len);
    for (int i = 0; i < m.obs_len; ++i)
        if (o.y[i] >= 0) o.mask.set(i);
    o.pos_hint = pos_hint;
    return o;
}

py::array_t<float> features_of(const Model& m, const Belief& b) {
    std::vector<float> f;
    belief_features(to_factored(m, b), f);
    py::array_t<float> a({kFeatureChannels, m.n, m.n});
    std::copy(f.begin(), f.end(), a.mutable_data());
    return a;
}

// `num` maps drawn from the belief, int8 (num, n, n). Uses its own generator,
// so it never touches the filter or planner random streams.
py::array_t<int8_t> sample_maps(const Model& m, const Belief& b, int num, uint64_t seed) {
    if (num < 1) throw std::invalid_argument("num must be >= 1");
    py::array_t<int8_t> a({num, m.n, m.n});
    Rng rng(seed);
    std::vector<int8_t> map;
    for (int i = 0; i < num; ++i) {
        b.sample_map(rng, map);
        std::copy(map.begin(), map.end(), a.mutable_data() + (size_t)i * m.num_cells);
    }
    return a;
}

// Belief bound together with the Model it points into (keeps it alive)
struct PyBelief {
    std::shared_ptr<Model> model;
    std::unique_ptr<Belief> b;
    Rng rng;
};

// Policy bound with its Model, usable on any Belief built from an equal config
struct PyPlanner {
    std::shared_ptr<Model> model;
    std::unique_ptr<Policy> p;
    Rng rng;
};

}  // namespace

PYBIND11_MODULE(_core, mod) {
    mod.doc() = "UUV mine-countermeasures POMDP core (C++)";

    py::enum_<InfoMeasure>(mod, "InfoMeasure")
        .value("Shannon", InfoMeasure::Shannon)
        .value("Rao", InfoMeasure::Rao)
        .value("Mine", InfoMeasure::Mine);

    py::class_<Config>(mod, "Config")
        .def(py::init<>())
        .def(py::init([](py::kwargs kw) {
            Config c;
            py::object o = py::cast(&c, py::return_value_policy::reference);
            for (auto item : kw) {
                const auto key = item.first.cast<std::string>();
                if (!py::hasattr(o, key.c_str())) throw std::invalid_argument("unknown Config field: " + key);
                o.attr(key.c_str()) = item.second;
            }
            return c;
        }))
        .def_readwrite("n", &Config::n)
        .def_readwrite("r", &Config::r)
        .def_readwrite("L", &Config::L)
        .def_readwrite("q", &Config::q)
        .def_readwrite("world_q", &Config::world_q)
        .def_readwrite("world_mines", &Config::world_mines)
        .def_readwrite("world_objects", &Config::world_objects)
        .def_readwrite("world_mines_in_area", &Config::world_mines_in_area)
        .def_readwrite("world_scale", &Config::world_scale)
        .def_readwrite("seabed", &Config::seabed)
        .def_readwrite("seabed_seed", &Config::seabed_seed)
        .def_readwrite("depth_shore", &Config::depth_shore)
        .def_readwrite("depth_deep", &Config::depth_deep)
        .def_readwrite("depth_relief", &Config::depth_relief)
        .def_readwrite("depth_obs", &Config::depth_obs)
        .def_readwrite("depth_max", &Config::depth_max)
        .def_readwrite("depth_sigma", &Config::depth_sigma)
        .def_readwrite("mag_map", &Config::mag_map)
        .def_readwrite("mag_mines", &Config::mag_mines)
        .def_readwrite("mag_seed", &Config::mag_seed)
        .def_readwrite("cell_m", &Config::cell_m)
        .def_readwrite("mag_height", &Config::mag_height)
        .def_readwrite("mag_moment_mine", &Config::mag_moment_mine)
        .def_readwrite("mag_moment_object", &Config::mag_moment_object)
        .def_readwrite("mag_object_none", &Config::mag_object_none)
        .def_readwrite("mag_range", &Config::mag_range)
        .def_readwrite("mag_map_sd", &Config::mag_map_sd)
        .def_readwrite("mag_map_scale", &Config::mag_map_scale)
        .def_readwrite("mag_map_err_sd", &Config::mag_map_err_sd)
        .def_readwrite("mag_sigma", &Config::mag_sigma)
        .def_readwrite("mag_drift_sd", &Config::mag_drift_sd)
        .def_readwrite("mag_drift_tau", &Config::mag_drift_tau)
        .def_readwrite("mag_outlier", &Config::mag_outlier)
        .def_readwrite("mag_exact", &Config::mag_exact)
        .def_readwrite("slip", &Config::slip)
        .def_readwrite("eps", &Config::eps)
        .def_readwrite("sonar_class", &Config::sonar_class)
        .def_readwrite("p0", &Config::p0)
        .def_readwrite("known_position", &Config::known_position)
        .def_readwrite("d_min", &Config::d_min)
        .def_readwrite("lambda_exp", &Config::lambda_exp)
        .def_readwrite("lambda_mine", &Config::lambda_mine)
        .def_readwrite("lambda_obj", &Config::lambda_obj)
        .def_readwrite("beta", &Config::beta)
        .def_readwrite("strike_mine", &Config::strike_mine)
        .def_readwrite("strike_obj", &Config::strike_obj)
        .def_readwrite("mine_trigger", &Config::mine_trigger)
        .def_readwrite("stay_no_slip", &Config::stay_no_slip)
        .def_readwrite("objects_block", &Config::objects_block)
        .def_readwrite("safety_eval", &Config::safety_eval)
        .def_readwrite("shield_delta", &Config::shield_delta)
        .def_readwrite("info", &Config::info)
        .def_readwrite("horizon", &Config::horizon)
        .def_readwrite("particles", &Config::particles)
        .def_readwrite("resample_threshold", &Config::resample_threshold)
        .def_readwrite("rh_depth", &Config::rh_depth)
        .def_readwrite("rh_samples", &Config::rh_samples)
        .def_readwrite("mcts_sims", &Config::mcts_sims)
        .def_readwrite("mcts_depth", &Config::mcts_depth)
        .def_readwrite("rollout_depth", &Config::rollout_depth)
        .def_readwrite("ucb_c", &Config::ucb_c)
        .def_readwrite("pw_k", &Config::pw_k)
        .def_readwrite("pw_alpha", &Config::pw_alpha)
        .def_readwrite("rollout_eps", &Config::rollout_eps)
        .def_readwrite("threads", &Config::threads)
        .def_readwrite("mcts_cc", &Config::mcts_cc)
        .def_readwrite("cc_budget", &Config::cc_budget)
        .def_readwrite("cc_alpha", &Config::cc_alpha)
        .def_readwrite("cc_lambda0", &Config::cc_lambda0)
        .def_readwrite("cc_lambda_max", &Config::cc_lambda_max)
        .def_readwrite("record_root", &Config::record_root)
        .def_readwrite("path_risk_weight", &Config::path_risk_weight)
        .def_readwrite("path_block", &Config::path_block)
        .def_readwrite("dest_horizon", &Config::dest_horizon)
        .def_readwrite("dest_samples", &Config::dest_samples)
        .def_readwrite("dest_area_targets", &Config::dest_area_targets)
        .def_readwrite("dest_frontier_targets", &Config::dest_frontier_targets)
        .def_readwrite("dest_sweep", &Config::dest_sweep)
        .def_readwrite("dest_check", &Config::dest_check)
        .def_readwrite("dest_base", &Config::dest_base)
        .def_readwrite("abs_inspect_cluster", &Config::abs_inspect_cluster)
        .def_readwrite("abs_reloc_hpos", &Config::abs_reloc_hpos)
        .def_readwrite("abs_region", &Config::abs_region)
        .def_readwrite("abs_sims", &Config::abs_sims)
        .def_readwrite("abs_scenarios", &Config::abs_scenarios)
        .def_readwrite("abs_depth", &Config::abs_depth)
        .def_readwrite("abs_macro_len", &Config::abs_macro_len)
        .def_readwrite("abs_regions_k", &Config::abs_regions_k)
        .def_readwrite("abs_ucb_c", &Config::abs_ucb_c)
        .def_readwrite("abs_reloc", &Config::abs_reloc)
        .def_readwrite("abs_commit", &Config::abs_commit)
        .def_readwrite("abs_shield_paths", &Config::abs_shield_paths)
        .def_readwrite("inspect", &Config::inspect)
        .def_readwrite("id_radius", &Config::id_radius)
        .def_readwrite("id_acc", &Config::id_acc)
        .def_readwrite("mission", &Config::mission)
        .def_readwrite("home_size", &Config::home_size)
        .def_readwrite("home_r0", &Config::home_r0)
        .def_readwrite("home_c0", &Config::home_c0)
        .def_readwrite("area_r0", &Config::area_r0)
        .def_readwrite("area_r1", &Config::area_r1)
        .def_readwrite("area_c0", &Config::area_c0)
        .def_readwrite("area_c1", &Config::area_c1)
        .def_readwrite("clear_target", &Config::clear_target)
        .def_readwrite("declare_p", &Config::declare_p)
        .def_readwrite("lambda_clear", &Config::lambda_clear)
        .def_readwrite("lambda_move", &Config::lambda_move)
        .def_readwrite("mission_reward", &Config::mission_reward)
        .def_readwrite("eval", &Config::eval)
        .def_readwrite("value_net", &Config::value_net)
        .def_readwrite("boundary", &Config::boundary)
        .def_readwrite("initial_scan", &Config::initial_scan)
        .def_readwrite("safe_launch", &Config::safe_launch)
        .def("validate", &Config::validate)
        .def("to_dict", [](const Config& c) {
            py::object o = py::cast(c);
            py::dict d;
            for (const char* k : {"n", "r", "L", "q", "slip", "eps", "sonar_class", "p0", "known_position", "d_min", "lambda_exp",
                                  "lambda_mine", "lambda_obj", "strike_mine", "strike_obj", "mine_trigger", "stay_no_slip", "objects_block", "safety_eval", "shield_delta", "beta", "horizon", "particles", "resample_threshold",
                                  "rh_depth", "rh_samples", "mcts_sims", "mcts_depth", "rollout_depth", "ucb_c",
                                  "pw_k", "pw_alpha", "rollout_eps", "threads", "eval", "value_net", "boundary", "initial_scan", "safe_launch", "world_q",
                                  "world_mines", "world_objects", "world_mines_in_area", "world_scale", "mcts_cc", "cc_budget", "path_risk_weight", "path_block",
                                  "mission", "home_size", "home_r0", "home_c0", "area_r0", "area_r1", "area_c0", "area_c1", "clear_target",
                                  "declare_p", "lambda_clear", "lambda_move", "mission_reward", "dest_horizon", "dest_samples",
                                  "dest_area_targets", "dest_frontier_targets", "dest_sweep", "dest_check", "abs_region", "abs_sims", "abs_scenarios", "abs_depth", "abs_macro_len",
                                  "abs_regions_k", "abs_ucb_c", "abs_reloc", "abs_commit", "abs_shield_paths", "dest_base",
                                  "abs_inspect_cluster", "abs_reloc_hpos", "inspect", "id_radius", "id_acc",
                                  "seabed", "seabed_seed", "depth_shore", "depth_deep", "depth_relief", "depth_obs",
                                  "depth_max", "depth_sigma",
                                  "mag_map", "mag_mines", "mag_seed", "cell_m", "mag_height", "mag_moment_mine", "mag_moment_object", "mag_object_none",
                                  "mag_range", "mag_map_sd", "mag_map_scale", "mag_map_err_sd", "mag_sigma", "mag_drift_sd", "mag_drift_tau", "mag_outlier", "mag_exact"})
                d[k] = o.attr(k);
            d["info"] = c.info == InfoMeasure::Rao ? "rao" : c.info == InfoMeasure::Mine ? "mine" : "shannon";
            return d;
        })
        .def("__repr__", [](const Config& c) {
            return "Config(n=" + std::to_string(c.n) + ", r=" + std::to_string(c.r) + ", L=" + std::to_string(c.L) +
                   ", slip=" + std::to_string(c.slip) + ", known_position=" + (c.known_position ? "True" : "False") +
                   ", horizon=" + std::to_string(c.horizon) + ")";
        });

    py::class_<Model, std::shared_ptr<Model>>(mod, "Model")
        .def(py::init<const Config&>())
        .def_readonly("n", &Model::n)
        .def_readonly("r", &Model::r)
        .def_readonly("L", &Model::L)
        .def_readonly("num_cells", &Model::num_cells)
        .def_readonly("obs_len", &Model::obs_len)
        .def_property_readonly("seabed", [](const Model& m) {
            py::array_t<double> a({m.n, m.n});
            std::fill(a.mutable_data(), a.mutable_data() + m.num_cells, std::nan(""));
            std::copy(m.seabed().begin(), m.seabed().end(), a.mutable_data());
            return a;
        }, "depth in metres per cell (n, n); NaN without cfg.seabed")
        .def("depth_likelihood", &Model::depth_likelihood, py::arg("pos"), py::arg("reading"),
             "likelihood of a depth reading at cell pos (up to a constant); 1 without depth_obs")
        .def_property_readonly("actions", [](const Model& m) {
            // enabled actions only (index 9 "inspect" when cfg.inspect)
            std::vector<std::pair<int, int>> v;
            for (int i = 0; i < m.active_actions(); ++i) v.emplace_back(m.actions()[i].di, m.actions()[i].dj);
            return v;
        })
        .def_property_readonly("offsets", [](const Model& m) {
            std::vector<std::pair<int, int>> v;
            for (auto& o : m.offsets()) v.emplace_back(o.di, o.dj);
            return v;
        })
        .def("sample_map", [](const Model& m, uint64_t seed) {
            Rng r(seed);
            auto v = m.sample_map(r);
            py::array_t<int8_t> a({m.n, m.n});
            std::copy(v.begin(), v.end(), a.mutable_data());
            return a;
        })
        .def("sample_next", [](const Model& m, int pos, int a, uint64_t seed) {
            Rng r(seed);
            return m.sample_next(pos, a, r);
        })
        .def_property_readonly("active_actions", &Model::active_actions)
        .def("sample_observation", [](const Model& m, py::array_t<int8_t, py::array::c_style | py::array::forcecast> map,
                                      int pos, uint64_t seed, int sensor) {
            std::vector<int8_t> mv(map.data(), map.data() + m.num_cells);
            Rng r(seed);
            Obs o = m.sample_observation(mv, pos, r, sensor);
            py::array_t<int8_t> a(m.obs_len);
            std::copy(o.y.begin(), o.y.end(), a.mutable_data());
            return a;
        }, py::arg("map"), py::arg("pos"), py::arg("seed") = 0, py::arg("sensor") = 0);

    py::class_<PyBelief>(mod, "Belief")
        .def(py::init([](std::shared_ptr<Model> m, const std::string& kind, int p0, uint64_t seed) {
                 auto pb = std::make_unique<PyBelief>();
                 pb->model = m;
                 pb->b = make_belief(kind, *m, p0);
                 pb->rng.reseed(seed);
                 return pb;
             }),
             py::arg("model"), py::arg("kind"), py::arg("p0"), py::arg("seed") = 0,
             "kind: 'exact' | 'factored' | 'rbpf'")
        .def("update",
             [](PyBelief& pb, int a, py::array_t<int8_t, py::array::c_style | py::array::forcecast> y, int pos_hint,
                double depth, double mag) {
                 Obs o = make_obs(*pb.model, y, pos_hint);
                 o.sensor = pb.model->sensor_of(a);  // the inspect action reads the identification sensor
                 o.depth = depth;
                 o.mag = mag;
                 pb.b->update(a, o, pb.rng);
             },
             py::arg("action"), py::arg("y"), py::arg("pos_hint") = -1, py::arg("depth") = std::nan(""),
             py::arg("mag") = std::nan(""),
             "depth: depth reading in metres (cfg.depth_obs), mag: magnetometer reading in nT, NaN = none")
        .def("pos_marginal", [](const PyBelief& pb) { return grid(pb.b->pos_marginal(), pb.model->n); })
        .def("cell_marginals",
             [](const PyBelief& pb) { return grid(pb.b->cell_marginals(), pb.model->n, pb.model->L); })
        .def("sample_maps",
             [](const PyBelief& pb, int num, uint64_t seed) { return sample_maps(*pb.model, *pb.b, num, seed); },
             py::arg("num"), py::arg("seed") = 0, "maps drawn from the (joint) belief, int8 (num, n, n)")
        .def_property_readonly("fallbacks", [](const PyBelief& pb) { return pb.b->fallbacks(); })
        .def_property_readonly("name", [](const PyBelief& pb) { return std::string(pb.b->name()); })
        .def("strike_prob", [](const PyBelief& pb, int a) { return strike_prob(*pb.model, *pb.b, a); },
             "P(next cell is a mine | action) on the joint belief")
        .def("strike_prob_marginal", [](const PyBelief& pb, int a) {
                return pb.b->Belief::expect_next(*pb.model, a,
                    [&](int q, const double* c) { return c[q * pb.model->L + 1]; });
            }, "same, but on the marginals (position-map coupling ignored)");

    py::class_<PyPlanner>(mod, "Planner")
        .def(py::init([](const Config& c, const std::string& kind, uint64_t seed) {
                 auto pp = std::make_unique<PyPlanner>();
                 pp->model = std::make_shared<Model>(c);
                 pp->p = make_policy(kind, *pp->model);
                 pp->rng.reseed(seed);
                 return pp;
             }),
             py::arg("config"), py::arg("kind"), py::arg("seed") = 0,
             "A C++ policy that acts on a uuvsim.Belief (kinds: uuvsim.policy_kinds()).")
        .def("act", [](PyPlanner& pp, const PyBelief& b) {
                if (b.model->num_cells != pp.model->num_cells || b.model->L != pp.model->L)
                    throw std::invalid_argument("planner and belief models differ");
                py::gil_scoped_release nogil;
                return pp.p->act(*b.b, pp.rng);
            })
        .def("reset", [](PyPlanner& pp) { pp.p->reset(); })
        .def("last_scores", [](const PyPlanner& pp) -> py::object {
                double q[Model::num_actions], s[Model::num_actions];
                if (!pp.p->last_scores(q, s)) return py::none();
                return py::make_tuple(std::vector<double>(q, q + Model::num_actions),
                                      std::vector<double>(s, s + Model::num_actions));
            }, "rh: per-action (total score, safety part) of the last act() (diagnostics)")
        .def_property_readonly("name", [](const PyPlanner& pp) { return std::string(pp.p->name()); });

    py::class_<Episode>(mod, "Episode")
        .def(py::init<const Config&, const std::string&, const std::string&, uint64_t>(), py::arg("config"),
             py::arg("filter") = "rbpf", py::arg("policy") = "mcts", py::arg("seed") = 0)
        .def("step", &Episode::step, py::call_guard<py::gil_scoped_release>())
        .def("step_with", &Episode::step_with, py::arg("action"), py::call_guard<py::gil_scoped_release>(),
             "take this action instead of asking the policy (replaying saved actions)")
        .def("run", &Episode::run, py::call_guard<py::gil_scoped_release>())
        .def("run_until", [](Episode& e, int t, const std::string& frame, double interval) {
                run_until(e, t, frame, interval);
            }, py::arg("t"), py::arg("frame") = "", py::arg("interval") = 0.1,
            py::call_guard<py::gil_scoped_release>(),
            "Step until time t or the end. With `frame`, also save a snapshot there for `uuv_viz --watch`, "
            "at most every `interval` seconds (see uuvsim.live).")
        .def("sample_maps",
             [](const Episode& e, int num, uint64_t seed) { return sample_maps(e.model(), e.belief(), num, seed); },
             py::arg("num"), py::arg("seed") = 0, "maps drawn from the (joint) belief, int8 (num, n, n)")
        .def("track_gospa", [](Episode& e, double c, double scale, int every, int samples) {
                GospaOptions o;
                o.c = c, o.scale = scale, o.every = every, o.samples = samples;
                return e.track_gospa(o);
            }, py::arg("c"), py::arg("scale") = 1.0, py::arg("every") = 1, py::arg("samples") = 100,
            "Score the map every `every` steps (c in grid cells, scores divided by scale). "
            "False = off, too many expected mines or objects.")
        .def("gospa_scores", [](const Episode& e) {
                std::vector<std::tuple<int, double, double>> v;
                for (const auto& s : e.gospa_scores()) v.emplace_back(s.t, s.all, s.area);
                return v;
            }, "list of (t, whole map, area + c cells)")
        .def_property_readonly("area_mask", [](const Episode& e) {
                py::array_t<bool> a({e.model().n, e.model().n});
                for (int k = 0; k < e.model().num_cells; ++k) a.mutable_data()[k] = e.model().in_area(k);
                return a;
            }, "True in the clearance area")
        .def_property_readonly("seabed", [](const Episode& e) {
                const Model& m = e.model();
                py::array_t<double> a({m.n, m.n});
                std::fill(a.mutable_data(), a.mutable_data() + m.num_cells, std::nan(""));
                std::copy(m.seabed().begin(), m.seabed().end(), a.mutable_data());
                return a;
            }, "this episode's seabed, depth in metres (n, n); NaN without cfg.seabed")
        .def_property_readonly("mag_background", [](const Episode& e) {
                const Model& m = e.model();
                py::array_t<double> a({m.n, m.n});
                std::fill(a.mutable_data(), a.mutable_data() + m.num_cells, std::nan(""));
                std::copy(m.mag_background().begin(), m.mag_background().end(), a.mutable_data());
                return a;
            }, "the agent's magnetic map in nT (n, n); NaN without the magnetometer")
        .def_property_readonly("seabed_seed", [](const Episode& e) { return e.model().cfg().seabed_seed; })
        .def_property_readonly("done", &Episode::done)
        .def_property_readonly("complete", &Episode::complete)
        .def_property_readonly("t", &Episode::t)
        .def_property_readonly("true_pos", &Episode::true_pos)
        .def_property_readonly("path", &Episode::path)
        .def_property_readonly("true_map",
                               [](const Episode& e) {
                                   py::array_t<int8_t> a({e.model().n, e.model().n});
                                   std::copy(e.true_map().begin(), e.true_map().end(), a.mutable_data());
                                   return a;
                               })
        .def("pos_marginal", [](const Episode& e) { return grid(e.belief().pos_marginal(), e.model().n); })
        .def("cell_marginals",
             [](const Episode& e) { return grid(e.belief().cell_marginals(), e.model().n, e.model().L); })
        .def("log", [](const Episode& e) { return log_to_dict(e.log()); })
        .def("last_scores", [](const Episode& e) -> py::object {
                double q[Model::num_actions], sf[Model::num_actions];
                if (!e.policy().last_scores(q, sf)) return py::none();
                return py::make_tuple(std::vector<double>(q, q + Model::num_actions),
                                      std::vector<double>(sf, sf + Model::num_actions));
            }, "rh: per-action (total score, safety part) of the last decision (diagnostics)")
        .def("root_info",
             [](const Episode& e) -> py::object {
                 const RootInfo* ri = e.policy().root_info();
                 if (!ri || ri->chosen < 0) return py::none();
                 constexpr int A = Model::num_actions;
                 auto arr = [&](const auto* v) {
                     py::array_t<double> a(A);
                     for (int i = 0; i < A; ++i) a.mutable_data()[i] = (double)v[i];
                     return a;
                 };
                 py::dict d;
                 d["chosen"] = ri->chosen;
                 d["lambda"] = ri->lambda;
                 d["N"] = arr(ri->N);
                 d["QR"] = arr(ri->QR);
                 d["QC"] = arr(ri->QC);
                 d["cR"] = arr(ri->cR);
                 d["cC"] = arr(ri->cC);
                 d["child_cR"] = arr(ri->child_cR);
                 d["has_child"] = arr(ri->has_child);
                 const int n = e.model().n;
                 py::array_t<float> f({A, kFeatureChannels, n, n});
                 if (ri->child_feat.size() == f.size())
                     std::copy(ri->child_feat.begin(), ri->child_feat.end(), f.mutable_data());
                 else
                     std::fill(f.mutable_data(), f.mutable_data() + f.size(), 0.0f);
                 d["child_feat"] = f;
                 return d;
             },
             "MCTS root statistics of the last decision (Config.record_root), else None.")
        .def("features", [](const Episode& e) { return features_of(e.model(), e.belief()); },
             "Value-net input features of the current belief, float32 (C, n, n).")
        .def("last", [](const Episode& e) {
            py::dict d = log_to_dict({e.log().back()});
            py::dict out;
            for (auto item : d) out[item.first] = item.second.cast<py::array_t<double>>().at(0);
            return out;
        });

    mod.def(
        "run_batch",
        [](const Config& c, const std::string& filter, const std::string& policy, std::vector<uint64_t> seeds,
           int threads) {
            std::vector<std::vector<StepRecord>> logs;
            {
                py::gil_scoped_release nogil;
                logs = run_batch(c, filter, policy, seeds, threads);
            }
            py::list out;
            for (auto& l : logs) out.append(log_to_dict(l));
            return out;
        },
        py::arg("config"), py::arg("filter"), py::arg("policy"), py::arg("seeds"), py::arg("threads") = 1,
        "Run one episode per seed in parallel; returns a list of per-episode dicts of arrays.");

    mod.def(
        "safe_distance_field",
        [](const Config& c, py::array_t<double, py::array::c_style | py::array::forcecast> cells, int target) {
            Model m(c);
            if (cells.size() != (py::ssize_t)m.num_cells * m.L) throw std::invalid_argument("cells must be (n, n, L)");
            std::vector<double> v(cells.data(), cells.data() + cells.size());
            return grid(safe_distance_field(m, v, target), m.n);
        },
        py::arg("config"), py::arg("cells"), py::arg("target"),
        "Safe path planner cost-to-go to `target` from every cell (inf = unreachable).");
    mod.def("policy_kinds", &policy_kinds);
    mod.def("_gospa", [](const std::vector<Point>& x, const std::vector<Point>& y, double c) {
        const Gospa g = gospa(x, y, c);
        return py::make_tuple(g.total, g.loc, g.missed, g.extra);
    }, "C++ GOSPA, for the parity test with uuvsim.metrics");
    mod.attr("FEATURE_CHANNELS") = kFeatureChannels;
    mod.def(
        "net_forward",
        [](const std::string& path, py::array_t<float, py::array::c_style | py::array::forcecast> x) {
            if (x.ndim() != 3 || x.shape(0) != kFeatureChannels || x.shape(1) != x.shape(2))
                throw std::invalid_argument("features must be (C, n, n)");
            return ValueNet::load(path)->forward(x.data(), (int)x.shape(1));
        },
        "C++ forward pass of a value-net file (for parity checks with PyTorch).");
    mod.def(
        "net_forward_heads",
        [](const std::string& path, py::array_t<float, py::array::c_style | py::array::forcecast> x) {
            if (x.ndim() != 3 || x.shape(0) != kFeatureChannels || x.shape(1) != x.shape(2))
                throw std::invalid_argument("features must be (C, n, n)");
            auto net = ValueNet::load(path);
            std::vector<double> out(net->num_heads());
            net->forward_heads(x.data(), (int)x.shape(1), out.data());
            return out;
        },
        "C++ forward pass returning every head (after scale/bias/transform): [V_R, V_C].");
    mod.def("exact_state_count", [](const Config& c) { return ExactBelief::state_count(Model(c)); });
}
