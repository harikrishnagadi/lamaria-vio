// Fast exact mutual-best + Lowe-ratio L2 descriptor matcher using native BLAS
// (Apple AMX via Accelerate on macOS; OpenBLAS/Eigen SIMD on Linux).
// 100% mathematically identical to Python mutual + max_dist + Lowe ratio filtering.
#ifdef __APPLE__
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#elif defined(USE_CBLAS)
#include <cblas.h>
#else
#include <Eigen/Dense>
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

extern "C" {

// Match unit-L2 float32 descriptors d1 (n1 x 128) and d2 (n2 x 128).
// Writes verified (i, j) pairs into out_pairs (capacity >= 2 * n1) and returns match count.
int match_rootsift_mutual(
    const float *d1, int n1,
    const float *d2, int n2,
    float ratio, float max_dist,
    int32_t *out_pairs
) {
    if (n1 < 2 || n2 < 2) return 0;

    // Thread-local reusable buffers to avoid malloc/free churn across 40,000+ pairs
    thread_local std::vector<float> sim;
    thread_local std::vector<int32_t> best_j;
    thread_local std::vector<float> best_s;
    thread_local std::vector<float> sec_s;
    thread_local std::vector<int32_t> best_i;
    thread_local std::vector<float> col_max;

    const size_t sz = (size_t)n1 * (size_t)n2;
    if (sim.size() < sz) sim.resize(sz);

#if defined(__APPLE__) || defined(USE_CBLAS)
    // Native BLAS SGEMM (Apple AMX via Accelerate on macOS; OpenBLAS AVX2/AVX-512 on Linux)
    cblas_sgemm(
        CblasRowMajor, CblasNoTrans, CblasTrans,
        n1, n2, 128,
        1.0f, d1, 128, d2, 128,
        0.0f, sim.data(), n2
    );
#else
    using RMMat = Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
    Eigen::Map<const RMMat> M1(d1, n1, 128);
    Eigen::Map<const RMMat> M2(d2, n2, 128);
    Eigen::Map<RMMat> S(sim.data(), n1, n2);
    S.noalias() = M1 * M2.transpose();
#endif

    best_j.resize(n1);
    best_s.resize(n1);
    sec_s.resize(n1);
    best_i.assign(n2, -1);
    col_max.assign(n2, -2.0f);

    // Single cache-sequential row-major pass computes row top-2 AND column top-1 simultaneously!
    for (int i = 0; i < n1; ++i) {
        const float *row = sim.data() + (size_t)i * (size_t)n2;
        float b1 = -2.0f, b2 = -2.0f;
        int j1 = 0;
        for (int j = 0; j < n2; ++j) {
            const float v = row[j];
            if (v > b1) {
                b2 = b1;
                b1 = v;
                j1 = j;
            } else if (v > b2) {
                b2 = v;
            }
            if (v > col_max[j]) {
                col_max[j] = v;
                best_i[j] = i;
            }
        }
        best_j[i] = j1;
        best_s[i] = b1;
        sec_s[i] = b2;
    }

    const float min_sim = 1.0f - 0.5f * max_dist * max_dist;
    const float ratio_sq = ratio * ratio;
    int count = 0;
    for (int i = 0; i < n1; ++i) {
        const float bs = best_s[i];
        if (bs <= min_sim) continue;
        const int j = best_j[i];
        if (best_i[j] != i) continue;
        const float d_best_sq = std::max(2.0f - 2.0f * bs, 0.0f);
        const float d_sec_sq = std::max(2.0f - 2.0f * sec_s[i], 1e-12f);
        if (d_best_sq < ratio_sq * d_sec_sq) {
            out_pairs[2 * count] = i;
            out_pairs[2 * count + 1] = j;
            ++count;
        }
    }
    return count;
}

} // extern "C"
