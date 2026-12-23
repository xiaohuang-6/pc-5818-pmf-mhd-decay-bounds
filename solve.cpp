#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

static constexpr double PI = 3.14159265358979323846;

using cpx = std::complex<double>;

struct FFTPlan1D {
    int N;
    int logN;
    std::vector<int> bitrev;
    std::vector<cpx> tw_fwd;
    std::vector<cpx> tw_inv;

    explicit FFTPlan1D(int n) : N(n), logN(0) {
        int tmp = n;
        while (tmp > 1) {
            if (tmp % 2 != 0) {
                throw std::runtime_error("FFT size must be a power of 2");
            }
            tmp >>= 1;
            ++logN;
        }
        bitrev.resize(N);
        for (int i = 0; i < N; ++i) {
            int r = 0, x = i;
            for (int b = 0; b < logN; ++b) {
                r = (r << 1) | (x & 1);
                x >>= 1;
            }
            bitrev[i] = r;
        }
        tw_fwd.resize(N / 2);
        tw_inv.resize(N / 2);
        for (int k = 0; k < N / 2; ++k) {
            double ang = -2.0 * PI * k / N;
            tw_fwd[k] = cpx(std::cos(ang), std::sin(ang));
            tw_inv[k] = cpx(std::cos(-ang), std::sin(-ang));
        }
    }

    inline void exec(cpx* a, bool inverse) const {
        for (int i = 0; i < N; ++i) {
            int j = bitrev[i];
            if (i < j) std::swap(a[i], a[j]);
        }
        const auto& tw = inverse ? tw_inv : tw_fwd;
        for (int len = 2; len <= N; len <<= 1) {
            int half = len >> 1;
            int step = N / len;
            for (int i = 0; i < N; i += len) {
                for (int j = 0; j < half; ++j) {
                    cpx u = a[i + j];
                    cpx v = a[i + j + half] * tw[j * step];
                    a[i + j] = u + v;
                    a[i + j + half] = u - v;
                }
            }
        }
        if (inverse) {
            double invN = 1.0 / static_cast<double>(N);
            for (int i = 0; i < N; ++i) a[i] *= invN;
        }
    }
};

// 3D complex FFT with OpenMP. Forward = exp(-i k.x) / N^3, Inverse = exp(+i k.x)
// so that u(x) = sum_k u_hat(k) exp(i k.x).
static void fft3d(std::vector<cpx>& data, const FFTPlan1D& plan, bool inverse) {
    const int N = plan.N;
    const size_t N2 = static_cast<size_t>(N) * N;

    // Note: In our convention, forward FFT divides by N^3, inverse does NOT divide.
    // Our 1D exec divides by N when inverse==true, so we call exec(!inverse) and swap sign.
    auto exec_1d = [&](cpx* buf) {
        if (!inverse) {
            // Forward: exp(-i k.x), normalized by 1/N
            plan.exec(buf, false);
            double invN = 1.0 / static_cast<double>(N);
            for (int i = 0; i < N; ++i) buf[i] *= invN;
        } else {
            // Inverse: exp(+i k.x), unnormalized
            plan.exec(buf, true);
            for (int i = 0; i < N; ++i) buf[i] *= static_cast<double>(N);
        }
    };

    // Along z (contiguous)
    #pragma omp parallel for collapse(2) schedule(static)
    for (int x = 0; x < N; ++x) {
        for (int y = 0; y < N; ++y) {
            exec_1d(&data[static_cast<size_t>(x) * N2 + static_cast<size_t>(y) * N]);
        }
    }

    // Along y
    #pragma omp parallel
    {
        std::vector<cpx> buf(N);
        #pragma omp for collapse(2) schedule(static)
        for (int x = 0; x < N; ++x) {
            for (int z = 0; z < N; ++z) {
                size_t base = static_cast<size_t>(x) * N2 + z;
                for (int y = 0; y < N; ++y) buf[y] = data[base + static_cast<size_t>(y) * N];
                exec_1d(buf.data());
                for (int y = 0; y < N; ++y) data[base + static_cast<size_t>(y) * N] = buf[y];
            }
        }
    }

    // Along x
    #pragma omp parallel
    {
        std::vector<cpx> buf(N);
        #pragma omp for collapse(2) schedule(static)
        for (int y = 0; y < N; ++y) {
            for (int z = 0; z < N; ++z) {
                size_t base = static_cast<size_t>(y) * N + z;
                for (int x = 0; x < N; ++x) buf[x] = data[base + static_cast<size_t>(x) * N2];
                exec_1d(buf.data());
                for (int x = 0; x < N; ++x) data[base + static_cast<size_t>(x) * N2] = buf[x];
            }
        }
    }
}

inline int wave_index(int i, int N) {
    return (i <= N / 2) ? i : (i - N);
}

struct VecField {
    std::vector<cpx> x, y, z;
    explicit VecField(size_t n3) : x(n3, cpx(0.0, 0.0)), y(n3, cpx(0.0, 0.0)), z(n3, cpx(0.0, 0.0)) {}
};

struct Diagnostics {
    double t = 0.0;
    double E_B = 0.0;
    double E_u = 0.0;
    double E_tot = 0.0;
    double l_B = 0.0;
    double l_u = 0.0;
    double v_A = 0.0;
    double u_rms = 0.0;
    double tau_A = 0.0;
    double S = 0.0;
    double Re = 0.0;
    double eps_B = 0.0;
    double eps_u = 0.0;
    double H_M = 0.0;
    double sigma_M = 0.0;
    double I_H_k1 = 0.0;
    double I_H_k12 = 0.0;
    double I_H_k13 = 0.0;
    double J_rms = 0.0;
    double J_max = 0.0;
    double k_peak_B = 0.0;
    double k_eta = 0.0;
    double k_nu = 0.0;
    double tau_E_inst = 0.0;
    double tau_E_over_tau_A = 0.0;
};

struct Config {
    int N = 64;
    double eta_m = 1e-3;
    double nu = 1e-3;
    double k_peak = 8.0;
    double t_max = 20.0;
    double cfl = 0.35;
    double dt_max = 0.05;
    double diag_interval = 0.5;
    double max_wall_sec = 41400.0; // 11.5 hours
    int max_steps = 1000000;
    uint64_t seed = 42;
    std::string out_path = "results.json";
    std::string mode = "production";
};

static Config parse_args(int argc, char** argv) {
    Config cfg;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next_val = [&](const char* name) -> std::string {
            if (i + 1 >= argc) throw std::runtime_error(std::string("Missing value for ") + name);
            return argv[++i];
        };
        if (a == "--N") cfg.N = std::stoi(next_val("--N"));
        else if (a == "--eta") cfg.eta_m = std::stod(next_val("--eta"));
        else if (a == "--nu") cfg.nu = std::stod(next_val("--nu"));
        else if (a == "--kpeak") cfg.k_peak = std::stod(next_val("--kpeak"));
        else if (a == "--tmax") cfg.t_max = std::stod(next_val("--tmax"));
        else if (a == "--cfl") cfg.cfl = std::stod(next_val("--cfl"));
        else if (a == "--dtmax") cfg.dt_max = std::stod(next_val("--dtmax"));
        else if (a == "--diag") cfg.diag_interval = std::stod(next_val("--diag"));
        else if (a == "--wall") cfg.max_wall_sec = std::stod(next_val("--wall"));
        else if (a == "--maxsteps") cfg.max_steps = std::stoi(next_val("--maxsteps"));
        else if (a == "--seed") cfg.seed = std::stoull(next_val("--seed"));
        else if (a == "--out") cfg.out_path = next_val("--out");
        else if (a == "--mode") cfg.mode = next_val("--mode");
    }
    return cfg;
}

static void enforce_hermitian_and_dealias(VecField& F, int N, double k_dealias2) {
    const size_t N2 = static_cast<size_t>(N) * N;
    // Dealias and remove k=0
    #pragma omp parallel for collapse(2) schedule(static)
    for (int ix = 0; ix < N; ++ix) {
        for (int iy = 0; iy < N; ++iy) {
            int kx = wave_index(ix, N);
            int ky = wave_index(iy, N);
            size_t row = static_cast<size_t>(ix) * N2 + static_cast<size_t>(iy) * N;
            for (int iz = 0; iz < N; ++iz) {
                int kz = wave_index(iz, N);
                double k2 = static_cast<double>(kx * kx + ky * ky + kz * kz);
                if (k2 == 0.0 || k2 > k_dealias2) {
                    F.x[row + iz] = 0.0;
                    F.y[row + iz] = 0.0;
                    F.z[row + iz] = 0.0;
                }
            }
        }
    }
    // Enforce F(-k) = conj(F(k))
    #pragma omp parallel for schedule(static)
    for (int ix = 0; ix < N; ++ix) {
        int mx = (N - ix) % N;
        for (int iy = 0; iy < N; ++iy) {
            int my = (N - iy) % N;
            for (int iz = 0; iz < N; ++iz) {
                int mz = (N - iz) % N;
                size_t i1 = static_cast<size_t>(ix) * N2 + static_cast<size_t>(iy) * N + iz;
                size_t i2 = static_cast<size_t>(mx) * N2 + static_cast<size_t>(my) * N + mz;
                if (i1 == i2) {
                    F.x[i1] = cpx(F.x[i1].real(), 0.0);
                    F.y[i1] = cpx(F.y[i1].real(), 0.0);
                    F.z[i1] = cpx(F.z[i1].real(), 0.0);
                } else if (i1 < i2) {
                    F.x[i2] = std::conj(F.x[i1]);
                    F.y[i2] = std::conj(F.y[i1]);
                    F.z[i2] = std::conj(F.z[i1]);
                }
            }
        }
    }
}

static void init_magnetic_field(VecField& B_hat, const Config& cfg) {
    const int N = cfg.N;
    const size_t N2 = static_cast<size_t>(N) * N;
    const double k_dealias = static_cast<double>(N) / 3.0;
    const double k_dealias2 = k_dealias * k_dealias;

    std::mt19937_64 rng(cfg.seed);
    std::normal_distribution<double> gauss(0.0, 1.0);

    // Non-helical (statistically zero net helicity) Batchelor-like primordial spectrum:
    // E_B(k) ~ k^4 exp(-2 (k/k_peak)^2) => |B_hat(k)| ~ k exp(-(k/k_peak)^2)
    for (int ix = 0; ix < N; ++ix) {
        int kx = wave_index(ix, N);
        for (int iy = 0; iy < N; ++iy) {
            int ky = wave_index(iy, N);
            for (int iz = 0; iz < N; ++iz) {
                int kz = wave_index(iz, N);
                double k2 = static_cast<double>(kx * kx + ky * ky + kz * kz);
                if (k2 == 0.0 || k2 > k_dealias2) continue;
                double k = std::sqrt(k2);
                double amp = k * std::exp(-(k / cfg.k_peak) * (k / cfg.k_peak));

                cpx bx(gauss(rng), gauss(rng));
                cpx by(gauss(rng), gauss(rng));
                cpx bz(gauss(rng), gauss(rng));

                // Solenoidal projection
                cpx kdotb = static_cast<double>(kx) * bx + static_cast<double>(ky) * by + static_cast<double>(kz) * bz;
                bx -= kdotb * (static_cast<double>(kx) / k2);
                by -= kdotb * (static_cast<double>(ky) / k2);
                bz -= kdotb * (static_cast<double>(kz) / k2);

                size_t idx = static_cast<size_t>(ix) * N2 + static_cast<size_t>(iy) * N + iz;
                B_hat.x[idx] = amp * bx;
                B_hat.y[idx] = amp * by;
                B_hat.z[idx] = amp * bz;
            }
        }
    }

    enforce_hermitian_and_dealias(B_hat, N, k_dealias2);

    // Normalize to E_B = 0.5 (v_A = 1.0)
    double EB = 0.0;
    const size_t N3 = static_cast<size_t>(N) * N * N;
    #pragma omp parallel for reduction(+:EB) schedule(static)
    for (size_t i = 0; i < N3; ++i) {
        EB += std::norm(B_hat.x[i]) + std::norm(B_hat.y[i]) + std::norm(B_hat.z[i]);
    }
    EB *= 0.5;
    double scale = (EB > 0.0) ? std::sqrt(0.5 / EB) : 1.0;
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < N3; ++i) {
        B_hat.x[i] *= scale;
        B_hat.y[i] *= scale;
        B_hat.z[i] *= scale;
    }
}

struct Workspace {
    int N;
    size_t N3;
    FFTPlan1D plan;
    VecField u_phys, B_phys, w_phys, J_phys;
    VecField eu_hat, eB_hat;
    std::vector<cpx> scalar;

    explicit Workspace(int n)
        : N(n),
          N3(static_cast<size_t>(n) * n * n),
          plan(n),
          u_phys(N3), B_phys(N3), w_phys(N3), J_phys(N3),
          eu_hat(N3), eB_hat(N3),
          scalar(N3, cpx(0.0, 0.0)) {}
};

// Computes nonlinear RHS N_u, N_B in Fourier space from u_hat, B_hat.
// Also returns max(|u| + |B|) in real space for CFL calculation.
static double compute_rhs(
    const VecField& u_hat,
    const VecField& B_hat,
    VecField& Nu_hat,
    VecField& NB_hat,
    Workspace& ws,
    double k_dealias2
) {
    const int N = ws.N;
    const size_t N2 = static_cast<size_t>(N) * N;
    const size_t N3 = ws.N3;

    // Build Fourier fields u, B, w = i k x u, J = i k x B
    #pragma omp parallel for collapse(2) schedule(static)
    for (int ix = 0; ix < N; ++ix) {
        for (int iy = 0; iy < N; ++iy) {
            double kx = static_cast<double>(wave_index(ix, N));
            double ky = static_cast<double>(wave_index(iy, N));
            size_t row = static_cast<size_t>(ix) * N2 + static_cast<size_t>(iy) * N;
            for (int iz = 0; iz < N; ++iz) {
                double kz = static_cast<double>(wave_index(iz, N));
                size_t i = row + iz;
                cpx ux = u_hat.x[i], uy = u_hat.y[i], uz = u_hat.z[i];
                cpx bx = B_hat.x[i], by = B_hat.y[i], bz = B_hat.z[i];

                ws.u_phys.x[i] = ux; ws.u_phys.y[i] = uy; ws.u_phys.z[i] = uz;
                ws.B_phys.x[i] = bx; ws.B_phys.y[i] = by; ws.B_phys.z[i] = bz;

                // i k x u
                ws.w_phys.x[i] = cpx(0.0, 1.0) * (ky * uz - kz * uy);
                ws.w_phys.y[i] = cpx(0.0, 1.0) * (kz * ux - kx * uz);
                ws.w_phys.z[i] = cpx(0.0, 1.0) * (kx * uy - ky * ux);

                // i k x B
                ws.J_phys.x[i] = cpx(0.0, 1.0) * (ky * bz - kz * by);
                ws.J_phys.y[i] = cpx(0.0, 1.0) * (kz * bx - kx * bz);
                ws.J_phys.z[i] = cpx(0.0, 1.0) * (kx * by - ky * bx);
            }
        }
    }

    // 12 inverse FFTs
    fft3d(ws.u_phys.x, ws.plan, true);
    fft3d(ws.u_phys.y, ws.plan, true);
    fft3d(ws.u_phys.z, ws.plan, true);
    fft3d(ws.B_phys.x, ws.plan, true);
    fft3d(ws.B_phys.y, ws.plan, true);
    fft3d(ws.B_phys.z, ws.plan, true);
    fft3d(ws.w_phys.x, ws.plan, true);
    fft3d(ws.w_phys.y, ws.plan, true);
    fft3d(ws.w_phys.z, ws.plan, true);
    fft3d(ws.J_phys.x, ws.plan, true);
    fft3d(ws.J_phys.y, ws.plan, true);
    fft3d(ws.J_phys.z, ws.plan, true);

    double max_speed = 0.0;
    #pragma omp parallel for reduction(max:max_speed) schedule(static)
    for (size_t i = 0; i < N3; ++i) {
        double ux = ws.u_phys.x[i].real(), uy = ws.u_phys.y[i].real(), uz = ws.u_phys.z[i].real();
        double bx = ws.B_phys.x[i].real(), by = ws.B_phys.y[i].real(), bz = ws.B_phys.z[i].real();
        double wx = ws.w_phys.x[i].real(), wy = ws.w_phys.y[i].real(), wz = ws.w_phys.z[i].real();
        double jx = ws.J_phys.x[i].real(), jy = ws.J_phys.y[i].real(), jz = ws.J_phys.z[i].real();

        double umag = std::sqrt(ux * ux + uy * uy + uz * uz);
        double bmag = std::sqrt(bx * bx + by * by + bz * bz);
        double spd = umag + bmag;
        if (spd > max_speed) max_speed = spd;

        // u x w + J x B
        double eux = (uy * wz - uz * wy) + (jy * bz - jz * by);
        double euy = (uz * wx - ux * wz) + (jz * bx - jx * bz);
        double euz = (ux * wy - uy * wx) + (jx * by - jy * bx);

        // u x B
        double ebx = (uy * bz - uz * by);
        double eby = (uz * bx - ux * bz);
        double ebz = (ux * by - uy * bx);

        ws.eu_hat.x[i] = cpx(eux, 0.0);
        ws.eu_hat.y[i] = cpx(euy, 0.0);
        ws.eu_hat.z[i] = cpx(euz, 0.0);
        ws.eB_hat.x[i] = cpx(ebx, 0.0);
        ws.eB_hat.y[i] = cpx(eby, 0.0);
        ws.eB_hat.z[i] = cpx(ebz, 0.0);
    }

    // 6 forward FFTs
    fft3d(ws.eu_hat.x, ws.plan, false);
    fft3d(ws.eu_hat.y, ws.plan, false);
    fft3d(ws.eu_hat.z, ws.plan, false);
    fft3d(ws.eB_hat.x, ws.plan, false);
    fft3d(ws.eB_hat.y, ws.plan, false);
    fft3d(ws.eB_hat.z, ws.plan, false);

    // Project N_u = P(eu_hat) and N_B = i k x eB_hat, with 2/3 dealiasing
    #pragma omp parallel for collapse(2) schedule(static)
    for (int ix = 0; ix < N; ++ix) {
        for (int iy = 0; iy < N; ++iy) {
            double kx = static_cast<double>(wave_index(ix, N));
            double ky = static_cast<double>(wave_index(iy, N));
            size_t row = static_cast<size_t>(ix) * N2 + static_cast<size_t>(iy) * N;
            for (int iz = 0; iz < N; ++iz) {
                double kz = static_cast<double>(wave_index(iz, N));
                double k2 = kx * kx + ky * ky + kz * kz;
                size_t i = row + iz;
                if (k2 == 0.0 || k2 > k_dealias2) {
                    Nu_hat.x[i] = 0.0; Nu_hat.y[i] = 0.0; Nu_hat.z[i] = 0.0;
                    NB_hat.x[i] = 0.0; NB_hat.y[i] = 0.0; NB_hat.z[i] = 0.0;
                } else {
                    cpx ex = ws.eu_hat.x[i], ey = ws.eu_hat.y[i], ez = ws.eu_hat.z[i];
                    cpx kdote = kx * ex + ky * ey + kz * ez;
                    Nu_hat.x[i] = ex - kdote * (kx / k2);
                    Nu_hat.y[i] = ey - kdote * (ky / k2);
                    Nu_hat.z[i] = ez - kdote * (kz / k2);

                    cpx bx = ws.eB_hat.x[i], by = ws.eB_hat.y[i], bz = ws.eB_hat.z[i];
                    NB_hat.x[i] = cpx(0.0, 1.0) * (ky * bz - kz * by);
                    NB_hat.y[i] = cpx(0.0, 1.0) * (kz * bx - kx * bz);
                    NB_hat.z[i] = cpx(0.0, 1.0) * (kx * by - ky * bx);
                }
            }
        }
    }

    return max_speed;
}

static Diagnostics compute_diagnostics(
    double t,
    const VecField& u_hat,
    const VecField& B_hat,
    Workspace& ws,
    const Config& cfg,
    std::vector<double>& spec_B_out,
    std::vector<double>& spec_u_out
) {
    const int N = cfg.N;
    const size_t N2 = static_cast<size_t>(N) * N;
    const size_t N3 = ws.N3;
    const int kmax_shell = N / 2;

    std::vector<double> EB_k(kmax_shell + 1, 0.0);
    std::vector<double> Eu_k(kmax_shell + 1, 0.0);

    double E_B = 0.0, E_u = 0.0;
    double eps_B = 0.0, eps_u = 0.0;
    double H_M = 0.0;
    double sum_invk_EB = 0.0, sum_invk_Eu = 0.0;

    // Also compute A_hat = i k x B_hat / k^2, J_hat = i k x B_hat, B_hat for Hosking integral and J_max
    #pragma omp parallel for collapse(2) reduction(+:E_B,E_u,eps_B,eps_u,H_M,sum_invk_EB,sum_invk_Eu) schedule(static)
    for (int ix = 0; ix < N; ++ix) {
        for (int iy = 0; iy < N; ++iy) {
            double kx = static_cast<double>(wave_index(ix, N));
            double ky = static_cast<double>(wave_index(iy, N));
            size_t row = static_cast<size_t>(ix) * N2 + static_cast<size_t>(iy) * N;
            for (int iz = 0; iz < N; ++iz) {
                double kz = static_cast<double>(wave_index(iz, N));
                double k2 = kx * kx + ky * ky + kz * kz;
                size_t i = row + iz;

                cpx bx = B_hat.x[i], by = B_hat.y[i], bz = B_hat.z[i];
                cpx ux = u_hat.x[i], uy = u_hat.y[i], uz = u_hat.z[i];

                double eb = 0.5 * (std::norm(bx) + std::norm(by) + std::norm(bz));
                double eu = 0.5 * (std::norm(ux) + std::norm(uy) + std::norm(uz));
                E_B += eb;
                E_u += eu;

                if (k2 > 0.0) {
                    double k = std::sqrt(k2);
                    eps_B += cfg.eta_m * k2 * (2.0 * eb);
                    eps_u += cfg.nu * k2 * (2.0 * eu);
                    sum_invk_EB += eb / k;
                    sum_invk_Eu += eu / k;

                    // J = i k x B
                    cpx jx = cpx(0.0, 1.0) * (ky * bz - kz * by);
                    cpx jy = cpx(0.0, 1.0) * (kz * bx - kx * bz);
                    cpx jz = cpx(0.0, 1.0) * (kx * by - ky * bx);
                    ws.J_phys.x[i] = jx;
                    ws.J_phys.y[i] = jy;
                    ws.J_phys.z[i] = jz;

                    // A = J / k^2
                    cpx ax = jx / k2;
                    cpx ay = jy / k2;
                    cpx az = jz / k2;
                    ws.u_phys.x[i] = ax;
                    ws.u_phys.y[i] = ay;
                    ws.u_phys.z[i] = az;

                    H_M += (ax * std::conj(bx) + ay * std::conj(by) + az * std::conj(bz)).real();
                } else {
                    ws.J_phys.x[i] = 0.0; ws.J_phys.y[i] = 0.0; ws.J_phys.z[i] = 0.0;
                    ws.u_phys.x[i] = 0.0; ws.u_phys.y[i] = 0.0; ws.u_phys.z[i] = 0.0;
                }
                ws.B_phys.x[i] = bx; ws.B_phys.y[i] = by; ws.B_phys.z[i] = bz;
            }
        }
    }

    // Shell spectra (serial over bins or tiny atomic)
    for (int ix = 0; ix < N; ++ix) {
        int kx = wave_index(ix, N);
        for (int iy = 0; iy < N; ++iy) {
            int ky = wave_index(iy, N);
            size_t row = static_cast<size_t>(ix) * N2 + static_cast<size_t>(iy) * N;
            for (int iz = 0; iz < N; ++iz) {
                int kz = wave_index(iz, N);
                int kb = static_cast<int>(std::lround(std::sqrt(static_cast<double>(kx * kx + ky * ky + kz * kz))));
                if (kb >= 1 && kb <= kmax_shell) {
                    size_t i = row + iz;
                    EB_k[kb] += 0.5 * (std::norm(B_hat.x[i]) + std::norm(B_hat.y[i]) + std::norm(B_hat.z[i]));
                    Eu_k[kb] += 0.5 * (std::norm(u_hat.x[i]) + std::norm(u_hat.y[i]) + std::norm(u_hat.z[i]));
                }
            }
        }
    }

    spec_B_out = EB_k;
    spec_u_out = Eu_k;

    double k_peak_B = 1.0;
    double best_EBk = -1.0;
    for (int k = 1; k <= kmax_shell; ++k) {
        if (EB_k[k] > best_EBk) {
            best_EBk = EB_k[k];
            k_peak_B = static_cast<double>(k);
        }
    }

    // Inverse FFT A, B, J to compute h(x) = A(x).B(x) and J_max
    fft3d(ws.u_phys.x, ws.plan, true);
    fft3d(ws.u_phys.y, ws.plan, true);
    fft3d(ws.u_phys.z, ws.plan, true);
    fft3d(ws.B_phys.x, ws.plan, true);
    fft3d(ws.B_phys.y, ws.plan, true);
    fft3d(ws.B_phys.z, ws.plan, true);
    fft3d(ws.J_phys.x, ws.plan, true);
    fft3d(ws.J_phys.y, ws.plan, true);
    fft3d(ws.J_phys.z, ws.plan, true);

    double J_sq_sum = 0.0;
    double J_max = 0.0;
    #pragma omp parallel for reduction(+:J_sq_sum) reduction(max:J_max) schedule(static)
    for (size_t i = 0; i < N3; ++i) {
        double h = ws.u_phys.x[i].real() * ws.B_phys.x[i].real()
                 + ws.u_phys.y[i].real() * ws.B_phys.y[i].real()
                 + ws.u_phys.z[i].real() * ws.B_phys.z[i].real();
        ws.scalar[i] = cpx(h, 0.0);

        double jx = ws.J_phys.x[i].real();
        double jy = ws.J_phys.y[i].real();
        double jz = ws.J_phys.z[i].real();
        double j2 = jx * jx + jy * jy + jz * jz;
        J_sq_sum += j2;
        double jmag = std::sqrt(j2);
        if (jmag > J_max) J_max = jmag;
    }

    fft3d(ws.scalar, ws.plan, false);

    // Hosking integral estimator: I_H = lim_{k->0} (2*pi)^3 * <|h_hat(k)|^2>
    const double V = std::pow(2.0 * PI, 3.0);
    double sum_k1 = 0.0; int cnt_k1 = 0;
    double sum_k12 = 0.0; int cnt_k12 = 0;
    double sum_k13 = 0.0; int cnt_k13 = 0;
    for (int ix = 0; ix < N; ++ix) {
        int kx = wave_index(ix, N);
        for (int iy = 0; iy < N; ++iy) {
            int ky = wave_index(iy, N);
            for (int iz = 0; iz < N; ++iz) {
                int kz = wave_index(iz, N);
                double k2 = static_cast<double>(kx * kx + ky * ky + kz * kz);
                if (k2 == 0.0) continue;
                double k = std::sqrt(k2);
                if (k <= 3.5) {
                    size_t i = static_cast<size_t>(ix) * N2 + static_cast<size_t>(iy) * N + iz;
                    double p = V * std::norm(ws.scalar[i]);
                    if (k <= 1.2) { sum_k1 += p; ++cnt_k1; }
                    if (k <= 2.2) { sum_k12 += p; ++cnt_k12; }
                    sum_k13 += p; ++cnt_k13;
                }
            }
        }
    }

    Diagnostics d;
    d.t = t;
    d.E_B = E_B;
    d.E_u = E_u;
    d.E_tot = E_B + E_u;
    d.v_A = std::sqrt(std::max(0.0, 2.0 * E_B));
    d.u_rms = std::sqrt(std::max(0.0, 2.0 * E_u));
    d.l_B = (E_B > 0.0) ? (2.0 * PI * sum_invk_EB / E_B) : 0.0;
    d.l_u = (E_u > 0.0) ? (2.0 * PI * sum_invk_Eu / E_u) : 0.0;
    d.tau_A = (d.v_A > 0.0) ? (d.l_B / d.v_A) : 0.0;
    d.S = (cfg.eta_m > 0.0) ? (d.v_A * d.l_B / cfg.eta_m) : 0.0;
    d.Re = (cfg.nu > 0.0) ? (d.v_A * d.l_B / cfg.nu) : 0.0;
    d.eps_B = eps_B;
    d.eps_u = eps_u;
    d.H_M = H_M;
    d.sigma_M = (E_B > 0.0 && d.l_B > 0.0) ? (H_M / (2.0 * d.l_B * E_B)) : 0.0;
    d.I_H_k1 = (cnt_k1 > 0) ? (sum_k1 / cnt_k1) : 0.0;
    d.I_H_k12 = (cnt_k12 > 0) ? (sum_k12 / cnt_k12) : 0.0;
    d.I_H_k13 = (cnt_k13 > 0) ? (sum_k13 / cnt_k13) : 0.0;
    d.J_rms = std::sqrt(J_sq_sum / static_cast<double>(N3));
    d.J_max = J_max;
    d.k_peak_B = k_peak_B;
    d.k_eta = (cfg.eta_m > 0.0 && eps_B > 0.0) ? std::pow(eps_B / (cfg.eta_m * cfg.eta_m * cfg.eta_m), 0.25) : 0.0;
    d.k_nu = (cfg.nu > 0.0 && eps_u > 0.0) ? std::pow(eps_u / (cfg.nu * cfg.nu * cfg.nu), 0.25) : 0.0;
    return d;
}

static double fit_loglog_slope(const std::vector<double>& x, const std::vector<double>& y) {
    size_t n = x.size();
    if (n < 3) return 0.0;
    double sx = 0.0, sy = 0.0, sxx = 0.0, sxy = 0.0;
    size_t cnt = 0;
    for (size_t i = 0; i < n; ++i) {
        if (x[i] <= 0.0 || y[i] <= 0.0) continue;
        double lx = std::log(x[i]);
        double ly = std::log(y[i]);
        sx += lx; sy += ly; sxx += lx * lx; sxy += lx * ly;
        ++cnt;
    }
    if (cnt < 3) return 0.0;
    double denom = cnt * sxx - sx * sx;
    if (std::abs(denom) < 1e-18) return 0.0;
    return (cnt * sxy - sx * sy) / denom;
}

static void write_json(
    const Config& cfg,
    const std::vector<Diagnostics>& history,
    const std::vector<double>& spec_B_init,
    const std::vector<double>& spec_B_final,
    const std::vector<double>& spec_u_final,
    int total_steps,
    double wall_sec,
    bool hit_wall_limit,
    int omp_threads
) {
    // Late-time scaling fits (last half of history, where t > 0)
    size_t start_fit = history.size() / 2;
    std::vector<double> t_fit, EB_fit, lB_fit, IH_fit;
    double tau_ratio_sum = 0.0;
    double tau_ratio_sq_sum = 0.0;
    double S_late_sum = 0.0;
    int late_cnt = 0;
    for (size_t i = start_fit; i < history.size(); ++i) {
        const auto& d = history[i];
        if (d.t > 0.0 && d.E_B > 0.0 && d.l_B > 0.0) {
            t_fit.push_back(d.t);
            EB_fit.push_back(d.E_B);
            lB_fit.push_back(d.l_B);
            IH_fit.push_back(d.I_H_k12);
            if (d.tau_E_over_tau_A > 0.0 && std::isfinite(d.tau_E_over_tau_A)) {
                tau_ratio_sum += d.tau_E_over_tau_A;
                tau_ratio_sq_sum += d.tau_E_over_tau_A * d.tau_E_over_tau_A;
                S_late_sum += d.S;
                ++late_cnt;
            }
        }
    }
    double p_E = -fit_loglog_slope(t_fit, EB_fit);
    double p_l = fit_loglog_slope(t_fit, lB_fit);
    double p_IH = fit_loglog_slope(t_fit, IH_fit);
    double tau_ratio_mean = (late_cnt > 0) ? (tau_ratio_sum / late_cnt) : 0.0;
    double tau_ratio_std = 0.0;
    if (late_cnt > 1) {
        double var = std::max(0.0, tau_ratio_sq_sum / late_cnt - tau_ratio_mean * tau_ratio_mean);
        tau_ratio_std = std::sqrt(var);
    }
    double S_late_mean = (late_cnt > 0) ? (S_late_sum / late_cnt) : 0.0;
    double Pm = (cfg.eta_m > 0.0) ? (cfg.nu / cfg.eta_m) : 0.0;

    std::ofstream out(cfg.out_path);
    out << std::setprecision(10);
    out << "{\n";
    out << "  \"pc_id\": \"PC-005818\",\n";
    out << "  \"mode\": \"" << cfg.mode << "\",\n";
    out << "  \"grid_N\": " << cfg.N << ",\n";
    out << "  \"omp_threads\": " << omp_threads << ",\n";
    out << "  \"eta_m\": " << cfg.eta_m << ",\n";
    out << "  \"nu\": " << cfg.nu << ",\n";
    out << "  \"P_m\": " << Pm << ",\n";
    out << "  \"k_peak_init\": " << cfg.k_peak << ",\n";
    out << "  \"seed\": " << cfg.seed << ",\n";
    out << "  \"t_max_target\": " << cfg.t_max << ",\n";
    out << "  \"t_final\": " << (history.empty() ? 0.0 : history.back().t) << ",\n";
    out << "  \"total_steps\": " << total_steps << ",\n";
    out << "  \"wall_sec\": " << wall_sec << ",\n";
    out << "  \"hit_wall_limit\": " << (hit_wall_limit ? "true" : "false") << ",\n";
    out << "  \"summary\": {\n";
    out << "    \"S_init\": " << (history.empty() ? 0.0 : history.front().S) << ",\n";
    out << "    \"S_final\": " << (history.empty() ? 0.0 : history.back().S) << ",\n";
    out << "    \"S_late_mean\": " << S_late_mean << ",\n";
    out << "    \"E_B_init\": " << (history.empty() ? 0.0 : history.front().E_B) << ",\n";
    out << "    \"E_B_final\": " << (history.empty() ? 0.0 : history.back().E_B) << ",\n";
    out << "    \"E_u_final\": " << (history.empty() ? 0.0 : history.back().E_u) << ",\n";
    out << "    \"l_B_init\": " << (history.empty() ? 0.0 : history.front().l_B) << ",\n";
    out << "    \"l_B_final\": " << (history.empty() ? 0.0 : history.back().l_B) << ",\n";
    out << "    \"sigma_M_init\": " << (history.empty() ? 0.0 : history.front().sigma_M) << ",\n";
    out << "    \"sigma_M_final\": " << (history.empty() ? 0.0 : history.back().sigma_M) << ",\n";
    out << "    \"tau_E_over_tau_A_late_mean\": " << tau_ratio_mean << ",\n";
    out << "    \"tau_E_over_tau_A_late_std\": " << tau_ratio_std << ",\n";
    out << "    \"exponent_p_E\": " << p_E << ",\n";
    out << "    \"exponent_p_l\": " << p_l << ",\n";
    out << "    \"exponent_p_IH\": " << p_IH << ",\n";
    out << "    \"J_max_over_J_rms_final\": " << ((history.empty() || history.back().J_rms == 0.0) ? 0.0 : (history.back().J_max / history.back().J_rms)) << ",\n";
    out << "    \"k_eta_final\": " << (history.empty() ? 0.0 : history.back().k_eta) << ",\n";
    out << "    \"k_nu_final\": " << (history.empty() ? 0.0 : history.back().k_nu) << ",\n";
    out << "    \"k_dealias\": " << (static_cast<double>(cfg.N) / 3.0) << "\n";
    out << "  },\n";

    out << "  \"timeseries\": [\n";
    for (size_t i = 0; i < history.size(); ++i) {
        const auto& d = history[i];
        out << "    {\"t\":" << d.t
            << ",\"E_B\":" << d.E_B
            << ",\"E_u\":" << d.E_u
            << ",\"l_B\":" << d.l_B
            << ",\"v_A\":" << d.v_A
            << ",\"tau_A\":" << d.tau_A
            << ",\"tau_E_over_tau_A\":" << d.tau_E_over_tau_A
            << ",\"S\":" << d.S
            << ",\"Re\":" << d.Re
            << ",\"eps_B\":" << d.eps_B
            << ",\"eps_u\":" << d.eps_u
            << ",\"H_M\":" << d.H_M
            << ",\"sigma_M\":" << d.sigma_M
            << ",\"I_H_k1\":" << d.I_H_k1
            << ",\"I_H_k12\":" << d.I_H_k12
            << ",\"I_H_k13\":" << d.I_H_k13
            << ",\"J_rms\":" << d.J_rms
            << ",\"J_max\":" << d.J_max
            << ",\"k_peak_B\":" << d.k_peak_B
            << ",\"k_eta\":" << d.k_eta
            << ",\"k_nu\":" << d.k_nu
            << "}" << (i + 1 < history.size() ? "," : "") << "\n";
    }
    out << "  ],\n";

    auto write_vec = [&](const char* name, const std::vector<double>& v, bool comma) {
        out << "  \"" << name << "\": [";
        for (size_t i = 0; i < v.size(); ++i) {
            out << v[i] << (i + 1 < v.size() ? "," : "");
        }
        out << "]" << (comma ? "," : "") << "\n";
    };
    write_vec("spectrum_B_init", spec_B_init, true);
    write_vec("spectrum_B_final", spec_B_final, true);
    write_vec("spectrum_u_final", spec_u_final, false);
    out << "}\n";
    out.close();
}

int main(int argc, char** argv) {
    Config cfg = parse_args(argc, argv);
    auto t_wall0 = std::chrono::steady_clock::now();

    int omp_threads = 1;
#ifdef _OPENMP
    omp_threads = omp_get_max_threads();
#endif

    const int N = cfg.N;
    const size_t N2 = static_cast<size_t>(N) * N;
    const size_t N3 = static_cast<size_t>(N) * N * N;
    const double dx = 2.0 * PI / static_cast<double>(N);
    const double k_dealias = static_cast<double>(N) / 3.0;
    const double k_dealias2 = k_dealias * k_dealias;

    VecField u_hat(N3), B_hat(N3);
    VecField u_star(N3), B_star(N3);
    VecField Nu1(N3), NB1(N3), Nu2(N3), NB2(N3);
    Workspace ws(N);

    init_magnetic_field(B_hat, cfg);

    std::vector<double> spec_B_init, spec_B_final, spec_u_final;
    std::vector<Diagnostics> history;

    double t = 0.0;
    double next_diag = cfg.diag_interval;
    int step = 0;
    bool hit_wall_limit = false;

    Diagnostics d0 = compute_diagnostics(t, u_hat, B_hat, ws, cfg, spec_B_init, spec_u_final);
    history.push_back(d0);
    spec_B_final = spec_B_init;

    while (t < cfg.t_max && step < cfg.max_steps) {
        double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_wall0).count();
        if (elapsed >= cfg.max_wall_sec) {
            hit_wall_limit = true;
            break;
        }

        // Stage 1
        double max_speed = compute_rhs(u_hat, B_hat, Nu1, NB1, ws, k_dealias2);
        double dt = cfg.dt_max;
        if (max_speed > 1e-12) {
            dt = std::min(dt, cfg.cfl * dx / max_speed);
        }
        if (t + dt > cfg.t_max) dt = cfg.t_max - t;
        if (dt <= 0.0) break;

        // Integrating-factor RK2 (Heun)
        #pragma omp parallel for collapse(2) schedule(static)
        for (int ix = 0; ix < N; ++ix) {
            for (int iy = 0; iy < N; ++iy) {
                double kx = static_cast<double>(wave_index(ix, N));
                double ky = static_cast<double>(wave_index(iy, N));
                size_t row = static_cast<size_t>(ix) * N2 + static_cast<size_t>(iy) * N;
                for (int iz = 0; iz < N; ++iz) {
                    double kz = static_cast<double>(wave_index(iz, N));
                    double k2 = kx * kx + ky * ky + kz * kz;
                    double E_nu = std::exp(-cfg.nu * k2 * dt);
                    double E_eta = std::exp(-cfg.eta_m * k2 * dt);
                    size_t i = row + iz;

                    u_star.x[i] = E_nu * (u_hat.x[i] + dt * Nu1.x[i]);
                    u_star.y[i] = E_nu * (u_hat.y[i] + dt * Nu1.y[i]);
                    u_star.z[i] = E_nu * (u_hat.z[i] + dt * Nu1.z[i]);

                    B_star.x[i] = E_eta * (B_hat.x[i] + dt * NB1.x[i]);
                    B_star.y[i] = E_eta * (B_hat.y[i] + dt * NB1.y[i]);
                    B_star.z[i] = E_eta * (B_hat.z[i] + dt * NB1.z[i]);
                }
            }
        }

        // Stage 2
        compute_rhs(u_star, B_star, Nu2, NB2, ws, k_dealias2);

        #pragma omp parallel for collapse(2) schedule(static)
        for (int ix = 0; ix < N; ++ix) {
            for (int iy = 0; iy < N; ++iy) {
                double kx = static_cast<double>(wave_index(ix, N));
                double ky = static_cast<double>(wave_index(iy, N));
                size_t row = static_cast<size_t>(ix) * N2 + static_cast<size_t>(iy) * N;
                for (int iz = 0; iz < N; ++iz) {
                    double kz = static_cast<double>(wave_index(iz, N));
                    double k2 = kx * kx + ky * ky + kz * kz;
                    double E_nu = std::exp(-cfg.nu * k2 * dt);
                    double E_eta = std::exp(-cfg.eta_m * k2 * dt);
                    size_t i = row + iz;

                    u_hat.x[i] = E_nu * u_hat.x[i] + 0.5 * dt * (E_nu * Nu1.x[i] + Nu2.x[i]);
                    u_hat.y[i] = E_nu * u_hat.y[i] + 0.5 * dt * (E_nu * Nu1.y[i] + Nu2.y[i]);
                    u_hat.z[i] = E_nu * u_hat.z[i] + 0.5 * dt * (E_nu * Nu1.z[i] + Nu2.z[i]);

                    B_hat.x[i] = E_eta * B_hat.x[i] + 0.5 * dt * (E_eta * NB1.x[i] + NB2.x[i]);
                    B_hat.y[i] = E_eta * B_hat.y[i] + 0.5 * dt * (E_eta * NB1.y[i] + NB2.y[i]);
                    B_hat.z[i] = E_eta * B_hat.z[i] + 0.5 * dt * (E_eta * NB1.z[i] + NB2.z[i]);
                }
            }
        }

        t += dt;
        ++step;

        if (t >= next_diag || t >= cfg.t_max || step >= cfg.max_steps) {
            Diagnostics d = compute_diagnostics(t, u_hat, B_hat, ws, cfg, spec_B_final, spec_u_final);
            // Finite-difference instantaneous tau_E = |d ln E_B / dt|^{-1}
            if (!history.empty()) {
                const auto& prev = history.back();
                double dlt = d.t - prev.t;
                if (dlt > 0.0 && d.E_B > 0.0 && prev.E_B > 0.0) {
                    double rate = std::abs((std::log(d.E_B) - std::log(prev.E_B)) / dlt);
                    if (rate > 1e-12) {
                        d.tau_E_inst = 1.0 / rate;
                        d.tau_E_over_tau_A = (d.tau_A > 0.0) ? (d.tau_E_inst / d.tau_A) : 0.0;
                    }
                }
            }
            history.push_back(d);
            next_diag += cfg.diag_interval;
            if (next_diag <= t) next_diag = t + cfg.diag_interval;

            // Flush intermediate checkpoint JSON so progress is never lost
            double wall_now = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_wall0).count();
            write_json(cfg, history, spec_B_init, spec_B_final, spec_u_final, step, wall_now, false, omp_threads);
        }
    }

    double wall_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_wall0).count();
    write_json(cfg, history, spec_B_init, spec_B_final, spec_u_final, step, wall_sec, hit_wall_limit, omp_threads);

    std::cout << "PC-5818 done: N=" << cfg.N
              << " steps=" << step
              << " t_final=" << (history.empty() ? 0.0 : history.back().t)
              << " E_B_final=" << (history.empty() ? 0.0 : history.back().E_B)
              << " S_final=" << (history.empty() ? 0.0 : history.back().S)
              << " wall=" << wall_sec << "s\n";
    return 0;
}
