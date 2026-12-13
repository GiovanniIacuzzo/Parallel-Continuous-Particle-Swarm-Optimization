#include "cpso/inverse_diffusion_benchmark.hpp"
#include <iostream>
#include <iomanip>
#include <random>

int main() {
    std::mt19937 gen(782);
    std::uniform_real_distribution<double> draw(-2.,2.);
    std::cout << "D,point,steps,J,J_ref,absolute_error,relative_error\n" << std::setprecision(17);
    for (int d : {30,100}) {
        for (int i=0;i<12;++i) {
            std::vector<double> x(d);
            for (double& v : x) v=draw(gen);
            const auto ref=cpso::evaluate_inverse_diffusion_benchmark(x,8192);
            for (int k : {16,32,64,128,256,512,1024,2048,4096}) {
                const auto y=cpso::evaluate_inverse_diffusion_benchmark(x,k);
                const auto err=std::abs(y-ref);
                std::cout << d << ',' << i << ',' << k << ',' << y << ',' << ref
                          << ',' << err << ',' << err/ref << '\n';
            }
        }
    }
}
