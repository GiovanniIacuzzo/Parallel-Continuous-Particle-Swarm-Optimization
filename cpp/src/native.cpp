#include "cpso/thread_pool.hpp"
#include <sstream>
#include "cpso/optimizer.hpp"
#include "cpso/inverse_diffusion_benchmark.hpp"
#include <algorithm>
#include <iostream>
#include <iomanip>
#include <random>
#include <string>
#include <cmath>
#include <cstdlib>

int main(int argc, char** argv) try {
    if (argc != 10) throw std::runtime_error("N D steps generations seed graph maxP weak orderSeed");
    cpso::Config c;
    c.population_size = std::stoul(argv[1]);
    const int d = std::stoi(argv[2]), k = std::stoi(argv[3]);
    c.iterations = std::stoul(argv[4]);
    c.seed = std::stoull(argv[5]);
    const int graph = std::stoi(argv[6]), p = std::stoi(argv[7]);
    c.topology = static_cast<cpso::TopologyKind>(graph == 7 ? 4 : graph);
    if (graph == 7) c.topology_degree = 8;
    if (graph == 2) {
        c.grid_rows = static_cast<size_t>(std::sqrt(c.population_size));
        while (c.population_size % c.grid_rows) --c.grid_rows;
        c.grid_columns = c.population_size / c.grid_rows;
    }
    c.dt = std::stod(std::getenv("CPSO_DT"));
    c.lower_bounds.assign(d,-2.);
    c.upper_bounds.assign(d,2.);
    cpso::Objective obj = [k](const auto& x) {
        return cpso::evaluate_inverse_diffusion_benchmark(x,k);
    };
    using Job = std::pair<std::string,int>;
    std::vector<Job> jobs{{"serial",1}};
    const char* grid = std::getenv("CPSO_GRID");
    if (!grid) throw std::invalid_argument("Missing CPSO_GRID");
    std::istringstream input(grid);
    for (int w; input >> w;) if (std::stoi(argv[8]) ? w == p : w <= p)
        for (auto name : {"master","particle","fused"}) jobs.emplace_back(name,w);
    std::mt19937 engine(std::stoul(argv[9]));
    std::shuffle(jobs.begin(),jobs.end(),engine);
    auto run = [&](cpso::Config cfg, const Job& j) {
        cfg.fuse_evaluation = j.first == "fused";
        if (j.first == "serial") return cpso::minimize_serial(cfg,obj);
        if (j.first == "master") return cpso::minimize_master_slave(cfg,obj,j.second);
        return cpso::minimize_particle_parallel(cfg,obj,j.second);
    };
    auto warm = c;
    warm.iterations = 1;
    for (auto& j : jobs) (void)run(warm,j);
    std::vector<cpso::Result> results;
    for (auto& j : jobs) {
        results.push_back(run(c,j));
#ifdef CPSO_WORKER_STATS
        if (j.first!="serial") {
            int id=0;
            for (auto& a: cpso::activity)
                std::cerr << std::setprecision(17) << j.first << ',' << j.second << ',' << id++ << ','
                          << a.items << ',' << a.busy << ',' << a.window-a.busy << '\n';
        }
#endif
    }
    const auto& ref = results[std::find(jobs.begin(),jobs.end(),Job{"serial",1})-jobs.begin()];
    if (std::getenv("CPSO_HISTORY")) {
        std::cerr << "history" << std::setprecision(17);
        for (auto v:ref.best_history) std::cerr << ',' << v;
        std::cerr << '\n';
    }
    for (size_t i=0; i<jobs.size(); ++i) {
        const auto& y = results[i];
        if (y.best_position != ref.best_position || y.best_history != ref.best_history ||
            y.history_evaluations != ref.history_evaluations || y.best_value != ref.best_value ||
            y.function_evaluations != c.population_size*(c.iterations+1))
            throw std::runtime_error("Serial equivalence failed");
        std::cout << std::setprecision(17) << jobs[i].first << ',' << jobs[i].second << ','
                  << y.elapsed_seconds << ',' << y.evaluation_wall_seconds << ','
                  << y.propagation_seconds << ',' << y.social_selection_seconds << ','
                  << y.initialization_seconds+y.topology_setup_seconds << ',' << y.fused_seconds
                  << ',' << y.evaluation_worker_seconds << ',' << y.function_evaluations
                  << ',' << y.best_value << '\n';
    }
} catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
