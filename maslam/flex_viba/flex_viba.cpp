// FlexVIO v2: Native C++17 Cold-Start Whole-Walk Sparse-Schur VI-BA Solver
// Clean-room implementation using Eigen3 + C++17 std::thread (zero AGPL dependencies).
//
// Jointly optimizes across an entire recording from factory calibration only:
//   - Keyframe poses (R_i, p_i) in SE(3) and velocities v_i
//   - 3D landmarks X_j (eliminated analytically via per-landmark Schur complement)
//   - Chunked IMU biases b_g(k), b_a(k) with random-walk priors
//   - Chunked relative stereo extrinsics T_01(k) (T_B0 fixed -> zero gauge split!)
//     with tight baseline-norm prior + smooth random walk
//   - Chunked isotropic focal lengths f_0(k), f_1(k) with smooth random walk
//   - Global cold-start inertial calibration:
//       * gravity g (3)
//       * full 3x3 gyro response/misalignment matrix M_g (9)
//       * accelerometer alignment ar (3) + symmetric scale/cross-axis sc (6)
//       * camera-IMU time offsets dt_g, dt_a (2)
//
// Multi-pass robust schedule:
//   Pass 0: Huber loss (delta=1.5 px), full joint optimization
//   Outlier pruning + adaptive Cauchy scale from median residual
//   Pass 1: Adaptive Cauchy loss, re-integrated IMU, full joint optimization
//   Pass 2: Frozen calibration + candidate track recovery + high-precision refinement

#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <Eigen/SparseCholesky>
#ifdef __APPLE__
#include <Accelerate/Accelerate.h>
#elif defined(USE_CHOLMOD)
#include <Eigen/CholmodSupport>
#endif
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

using namespace std;
using V2 = Eigen::Vector2d;
using V3 = Eigen::Vector3d;
using V6 = Eigen::Matrix<double, 6, 1>;
using V9 = Eigen::Matrix<double, 9, 1>;
using M3 = Eigen::Matrix3d;
using M9 = Eigen::Matrix<double, 9, 9>;
using M23 = Eigen::Matrix<double, 2, 3>;
using M26 = Eigen::Matrix<double, 2, 6>;
using M39 = Eigen::Matrix<double, 3, 9>;
using M36 = Eigen::Matrix<double, 3, 6>;
using M32 = Eigen::Matrix<double, 3, 2>;
using Q = Eigen::Quaterniond;

static inline M3 skew(const V3 &v) {
    M3 S;
    S << 0.0, -v.z(), v.y(),
         v.z(), 0.0, -v.x(),
        -v.y(), v.x(), 0.0;
    return S;
}

static inline M3 expSO3(const V3 &w) {
    double th = w.norm();
    M3 W = skew(w);
    if (th < 1e-8) return M3::Identity() + W + 0.5 * W * W;
    return M3::Identity() + (sin(th) / th) * W + ((1.0 - cos(th)) / (th * th)) * (W * W);
}

static inline V3 logSO3(const M3 &R) {
    double tr = clamp((R.trace() - 1.0) * 0.5, -1.0, 1.0);
    double th = acos(tr);
    V3 w(R(2, 1) - R(1, 2), R(0, 2) - R(2, 0), R(1, 0) - R(0, 1));
    if (th < 1e-7) return 0.5 * w;
    double s = sin(th);
    if (fabs(s) < 1e-7) return 0.5 * w;
    return (0.5 * th / s) * w;
}

// Inverse right Jacobian of SO(3): log(R exp(d)) ~ log(R) + Jr_inv(log(R)) d
static inline M3 JrInvSO3(const V3 &phi) {
    double th = phi.norm();
    M3 W = skew(phi);
    if (th < 1e-6) return M3::Identity() + 0.5 * W + (1.0 / 12.0) * W * W;
    double half = 0.5 * th;
    double cot_half = cos(half) / sin(half);
    return M3::Identity() + 0.5 * W + ((1.0 / (th * th)) - (1.0 + cos(th)) / (2.0 * th * sin(th))) * (W * W);
}

static inline M3 sym6(const V6 &s) {
    M3 S;
    S << s[0], s[3], s[4],
         s[3], s[1], s[5],
         s[4], s[5], s[2];
    return S;
}

// Unified camera projection (cam_model: 0=PINHOLE, 1=RAD_TAN_THIN_PRISM_FISHEYE, 2=PINHOLE_RADTAN)
// Computes normalized distorted coordinates (du, dv) and optional 2x3 Jacobian d(du, dv)/d(x, y, z_eff).
// Caller multiplies by (f, fy) and adds (cx, cy).
static inline void project_norm_cam(
    int cam_model, const double dist[12],
    double x, double y, double z_eff,
    double &du, double &dv,
    M23 *J_duv_pc = nullptr) {
    if (cam_model == 0) {
        double iz = 1.0 / z_eff;
        du = x * iz;
        dv = y * iz;
        if (J_duv_pc) {
            (*J_duv_pc) << iz, 0.0, -du * iz,
                           0.0, iz, -dv * iz;
        }
        return;
    }
    if (cam_model == 2) {
        // OpenCV / Kalibr Brown-Conrady PINHOLE_RADTAN: dist = [k1, k2, p1, p2, ...]
        double iz = 1.0 / z_eff;
        double u = x * iz, v = y * iz;
        double u2 = u * u, v2 = v * v, uv = u * v;
        double r2 = u2 + v2, r4 = r2 * r2;
        double k1 = dist[0], k2 = dist[1], p1 = dist[2], p2 = dist[3];
        double rad = 1.0 + k1 * r2 + k2 * r4;
        du = u * rad + 2.0 * p1 * uv + p2 * (r2 + 2.0 * u2);
        dv = v * rad + p1 * (r2 + 2.0 * v2) + 2.0 * p2 * uv;
        if (J_duv_pc) {
            double drad_dr2 = k1 + 2.0 * k2 * r2;
            M23 J_uv_pc;
            J_uv_pc << iz, 0.0, -u * iz,
                       0.0, iz, -v * iz;
            Eigen::Matrix2d D_uv;
            D_uv(0, 0) = rad + 2.0 * u2 * drad_dr2 + 2.0 * p1 * v + 6.0 * p2 * u;
            D_uv(0, 1) = 2.0 * uv * drad_dr2 + 2.0 * p1 * u + 2.0 * p2 * v;
            D_uv(1, 0) = D_uv(0, 1);
            D_uv(1, 1) = rad + 2.0 * v2 * drad_dr2 + 6.0 * p1 * v + 2.0 * p2 * u;
            (*J_duv_pc).noalias() = D_uv * J_uv_pc;
        }
        return;
    }

    // RAD_TAN_THIN_PRISM_FISHEYE (COLMAP / Meta Project Aria 16-param model):
    // dist = [k0, k1, k2, k3, k4, k5, p0, p1, s0, s1, s2, s3]
    double r2_xy = x * x + y * y;
    double r_xy = sqrt(r2_xy);
    double r2_3d = r2_xy + z_eff * z_eff;
    double u, v;
    M23 J_uv_pc;
    if (r_xy < 1e-6 * z_eff) {
        double iz = 1.0 / z_eff;
        double iz2 = iz * iz;
        double iz3 = iz2 * iz;
        double t2 = r2_xy * iz2;
        double s = iz * (1.0 - t2 / 3.0);
        u = x * s;
        v = y * s;
        if (J_duv_pc) {
            double c_xy = (-2.0 / 3.0) * x * y * iz3;
            J_uv_pc(0, 0) = iz - (3.0 * x * x + y * y) * (iz3 / 3.0);
            J_uv_pc(0, 1) = c_xy;
            J_uv_pc(0, 2) = -x * iz2 * (1.0 - t2);
            J_uv_pc(1, 0) = c_xy;
            J_uv_pc(1, 1) = iz - (x * x + 3.0 * y * y) * (iz3 / 3.0);
            J_uv_pc(1, 2) = -y * iz2 * (1.0 - t2);
        }
    } else {
        double theta = atan2(r_xy, z_eff);
        double s = theta / r_xy;
        u = x * s;
        v = y * s;
        if (J_duv_pc) {
            double inv_r2_3d = 1.0 / r2_3d;
            double c_r = (z_eff * inv_r2_3d - s) / r2_xy;
            J_uv_pc(0, 0) = s + c_r * x * x;
            J_uv_pc(0, 1) = c_r * x * y;
            J_uv_pc(0, 2) = -x * inv_r2_3d;
            J_uv_pc(1, 0) = c_r * x * y;
            J_uv_pc(1, 1) = s + c_r * y * y;
            J_uv_pc(1, 2) = -y * inv_r2_3d;
        }
    }

    double u2 = u * u, v2 = v * v, uv = u * v;
    double r2 = u2 + v2;
    double r4 = r2 * r2;
    double r6 = r4 * r2;
    double r8 = r4 * r4;
    double r10 = r8 * r2;
    double r12 = r6 * r6;

    double k0 = dist[0], k1 = dist[1], k2 = dist[2], k3 = dist[3], k4 = dist[4], k5 = dist[5];
    double p0 = dist[6], p1 = dist[7];
    double s0 = dist[8], s1 = dist[9], s2 = dist[10], s3 = dist[11];

    double rad = 1.0 + k0 * r2 + k1 * r4 + k2 * r6 + k3 * r8 + k4 * r10 + k5 * r12;
    du = u * rad + p0 * (r2 + 2.0 * u2) + 2.0 * p1 * uv + s0 * r2 + s1 * r4;
    dv = v * rad + 2.0 * p0 * uv + p1 * (r2 + 2.0 * v2) + s2 * r2 + s3 * r4;

    if (J_duv_pc) {
        double drad_dr2 = k0 + 2.0 * k1 * r2 + 3.0 * k2 * r4
                        + 4.0 * k3 * r6 + 5.0 * k4 * r8 + 6.0 * k5 * r10;
        Eigen::Matrix2d D_uv;
        D_uv(0, 0) = rad + 2.0 * u2 * drad_dr2 + 6.0 * p0 * u + 2.0 * p1 * v + 2.0 * s0 * u + 4.0 * s1 * r2 * u;
        D_uv(0, 1) = 2.0 * uv * drad_dr2 + 2.0 * p0 * v + 2.0 * p1 * u + 2.0 * s0 * v + 4.0 * s1 * r2 * v;
        D_uv(1, 0) = 2.0 * uv * drad_dr2 + 2.0 * p0 * v + 2.0 * p1 * u + 2.0 * s2 * u + 4.0 * s3 * r2 * u;
        D_uv(1, 1) = rad + 2.0 * v2 * drad_dr2 + 2.0 * p0 * u + 6.0 * p1 * v + 2.0 * s2 * v + 4.0 * s3 * r2 * v;
        (*J_duv_pc).noalias() = D_uv * J_uv_pc;
    }
}

// Unified camera unprojection to unit 3D bearing ray in camera frame
static inline V3 unproject_cam(
    int cam_model, const double dist[12],
    double u_px, double v_px, double fx, double fy, double cx, double cy) {
    double du_t = (u_px - cx) / fx;
    double dv_t = (v_px - cy) / fy;
    if (cam_model == 0) {
        return V3(du_t, dv_t, 1.0).normalized();
    }
    if (cam_model == 2) {
        double k1 = dist[0], k2 = dist[1], p1 = dist[2], p2 = dist[3];
        double u = du_t, v = dv_t;
        for (int it = 0; it < 15; it++) {
            double u2 = u * u, v2 = v * v, uv = u * v;
            double r2 = u2 + v2, r4 = r2 * r2;
            double rad = 1.0 + k1 * r2 + k2 * r4;
            double f0 = u * rad + 2.0 * p1 * uv + p2 * (r2 + 2.0 * u2) - du_t;
            double f1 = v * rad + p1 * (r2 + 2.0 * v2) + 2.0 * p2 * uv - dv_t;
            if (fabs(f0) < 1e-12 && fabs(f1) < 1e-12) break;
            double drad_dr2 = k1 + 2.0 * k2 * r2;
            double j00 = rad + 2.0 * u2 * drad_dr2 + 2.0 * p1 * v + 6.0 * p2 * u;
            double j01 = 2.0 * uv * drad_dr2 + 2.0 * p1 * u + 2.0 * p2 * v;
            double j11 = rad + 2.0 * v2 * drad_dr2 + 6.0 * p1 * v + 2.0 * p2 * u;
            double det = j00 * j11 - j01 * j01;
            if (fabs(det) < 1e-14) break;
            u -= clamp((j11 * f0 - j01 * f1) / det, -0.5, 0.5);
            v -= clamp((-j01 * f0 + j00 * f1) / det, -0.5, 0.5);
        }
        return V3(u, v, 1.0).normalized();
    }
    double k0 = dist[0], k1 = dist[1], k2 = dist[2], k3 = dist[3], k4 = dist[4], k5 = dist[5];
    double p0 = dist[6], p1 = dist[7];
    double s0 = dist[8], s1 = dist[9], s2 = dist[10], s3 = dist[11];

    double u = du_t, v = dv_t;
    for (int it = 0; it < 15; it++) {
        double u2 = u * u, v2 = v * v, uv = u * v;
        double r2 = u2 + v2;
        double r4 = r2 * r2, r6 = r4 * r2, r8 = r4 * r4, r10 = r8 * r2, r12 = r6 * r6;
        double rad = 1.0 + k0 * r2 + k1 * r4 + k2 * r6 + k3 * r8 + k4 * r10 + k5 * r12;
        double f0 = u * rad + p0 * (r2 + 2.0 * u2) + 2.0 * p1 * uv + s0 * r2 + s1 * r4 - du_t;
        double f1 = v * rad + 2.0 * p0 * uv + p1 * (r2 + 2.0 * v2) + s2 * r2 + s3 * r4 - dv_t;
        if (fabs(f0) < 1e-12 && fabs(f1) < 1e-12) break;
        double drad_dr2 = k0 + 2.0 * k1 * r2 + 3.0 * k2 * r4
                        + 4.0 * k3 * r6 + 5.0 * k4 * r8 + 6.0 * k5 * r10;
        double j00 = rad + 2.0 * u2 * drad_dr2 + 6.0 * p0 * u + 2.0 * p1 * v + 2.0 * s0 * u + 4.0 * s1 * r2 * u;
        double j01 = 2.0 * uv * drad_dr2 + 2.0 * p0 * v + 2.0 * p1 * u + 2.0 * s0 * v + 4.0 * s1 * r2 * v;
        double j10 = 2.0 * uv * drad_dr2 + 2.0 * p0 * v + 2.0 * p1 * u + 2.0 * s2 * u + 4.0 * s3 * r2 * u;
        double j11 = rad + 2.0 * v2 * drad_dr2 + 2.0 * p0 * u + 6.0 * p1 * v + 2.0 * s2 * v + 4.0 * s3 * r2 * v;
        double det = j00 * j11 - j01 * j10;
        if (fabs(det) < 1e-14) break;
        double du_step = (j11 * f0 - j01 * f1) / det;
        double dv_step = (-j10 * f0 + j00 * f1) / det;
        u -= clamp(du_step, -0.5, 0.5);
        v -= clamp(dv_step, -0.5, 0.5);
    }
    double theta = hypot(u, v);
    double sinc = (theta > 1e-12) ? (sin(theta) / theta) : 1.0;
    return V3(u * sinc, v * sinc, cos(theta)).normalized();
}

struct ImuSample {
    double t;
    V3 w, a;
};

struct Obs {
    int kf;
    int cam;
    int lm;
    double u, v;
    double w;
};

static constexpr double LM_SPLIT_OBS_W = 4.0;  // per-observation cost relative to one Schur block pair

struct CandObs {
    int kf;
    int cam;
    int tid;
    double u, v;
};

struct Preint {
    double dt = 0.0;
    M3 dR = M3::Identity();
    V3 dv = V3::Zero();
    V3 dp = V3::Zero();
    // Operating point
    V3 bg0 = V3::Zero(), ba0 = V3::Zero();
    Eigen::Matrix<double, 9, 1> mg0 = Eigen::Matrix<double, 9, 1>::Zero();
    V3 ar0 = V3::Zero();
    V6 sc0 = V6::Zero();
    V2 tm0 = V2::Zero();
    // First-order Jacobians
    M3 J_R_bg = M3::Zero(), J_v_bg = M3::Zero(), J_p_bg = M3::Zero();
    M3 J_v_ba = M3::Zero(), J_p_ba = M3::Zero();
    M39 J_R_mg = M39::Zero(), J_v_mg = M39::Zero(), J_p_mg = M39::Zero();
    M3 J_v_ar = M3::Zero(), J_p_ar = M3::Zero();
    M36 J_v_sc = M36::Zero(), J_p_sc = M36::Zero();
    M32 J_R_tm = M32::Zero(), J_v_tm = M32::Zero(), J_p_tm = M32::Zero();
    // Exact 9x9 Forster unit-variance preintegration covariances: Sigma = sg^2*cov_g + sa^2*cov_a
    M9 cov_g = M9::Zero(), cov_a = M9::Zero();
};

// Integrate IMU over [t0, t1] with shifted timestamps (t_imu + dt_g / dt_a)
static void integrate_raw(
    const vector<ImuSample> &imu, double t0, double t1,
    const V3 &bg, const V3 &ba, const M3 &Mg, const V3 &ar, const V6 &sc,
    double dt_g, double dt_a,
    M3 &dR, V3 &dv, V3 &dp,
    bool with_jac,
    Preint *out_jac = nullptr) {

    dR = M3::Identity();
    dv = V3::Zero();
    dp = V3::Zero();
    if (with_jac && out_jac) {
        out_jac->J_R_bg.setZero(); out_jac->J_v_bg.setZero(); out_jac->J_p_bg.setZero();
        out_jac->J_v_ba.setZero(); out_jac->J_p_ba.setZero();
        out_jac->J_R_mg.setZero(); out_jac->J_v_mg.setZero(); out_jac->J_p_mg.setZero();
        out_jac->J_v_ar.setZero(); out_jac->J_p_ar.setZero();
        out_jac->J_v_sc.setZero(); out_jac->J_p_sc.setZero();
        out_jac->cov_g.setZero(); out_jac->cov_a.setZero();
    }

    M3 A_acc = M3::Identity() + skew(ar) + sym6(sc);
    M3 A_gyr = M3::Identity() + Mg;

    // Helper: sample gyro at time t (shifted by dt_g) and accel at time t (shifted by dt_a)
    auto sample_w = [&](double t) -> V3 {
        double ts = t - dt_g;
        auto it = lower_bound(imu.begin(), imu.end(), ts,
                              [](const ImuSample &s, double val) { return s.t < val; });
        if (it == imu.begin()) return it->w;
        if (it == imu.end()) return imu.back().w;
        auto prev = it - 1;
        double den = it->t - prev->t;
        double alpha = (den > 1e-12) ? clamp((ts - prev->t) / den, 0.0, 1.0) : 0.0;
        return (1.0 - alpha) * prev->w + alpha * it->w;
    };
    auto sample_a = [&](double t) -> V3 {
        double ts = t - dt_a;
        auto it = lower_bound(imu.begin(), imu.end(), ts,
                              [](const ImuSample &s, double val) { return s.t < val; });
        if (it == imu.begin()) return it->a;
        if (it == imu.end()) return imu.back().a;
        auto prev = it - 1;
        double den = it->t - prev->t;
        double alpha = (den > 1e-12) ? clamp((ts - prev->t) / den, 0.0, 1.0) : 0.0;
        return (1.0 - alpha) * prev->a + alpha * it->a;
    };

    // Walk along native IMU timestamps shifted by dt_g
    auto it = lower_bound(imu.begin(), imu.end(), t0 - dt_g,
                          [](const ImuSample &s, double val) { return s.t < val; });
    if (it != imu.begin()) --it;

    double cur = t0;
    V3 w_prev_raw = sample_w(cur);
    V3 a_prev_raw = sample_a(cur);
    while (cur < t1 - 1e-9) {
        double nxt = t1;
        while (it != imu.end() && it->t + dt_g <= cur + 1e-9) ++it;
        if (it != imu.end() && it->t + dt_g < t1) nxt = it->t + dt_g;
        double dt = nxt - cur;
        if (dt <= 0.0) { cur = nxt; continue; }

        V3 w_nxt_raw = sample_w(nxt);
        V3 a_nxt_raw = sample_a(nxt);
        V3 w_raw = 0.5 * (w_prev_raw + w_nxt_raw);
        V3 a_raw = 0.5 * (a_prev_raw + a_nxt_raw);

        V3 w = A_gyr * w_raw - bg;
        V3 a = A_acc * a_raw - ba;
        M3 stepR = expSO3(w * dt);
        M3 R_mid = dR * expSO3(0.5 * w * dt);
        V3 a_rot = R_mid * a;

        if (with_jac && out_jac) {
            // Propagate Jacobians (midpoint linearization)
            M3 Ra_skew = R_mid * skew(a);
            double hdt2 = 0.5 * dt * dt;

            // Update p, v Jacobians from previous R Jacobians
            out_jac->J_p_bg += out_jac->J_v_bg * dt - Ra_skew * out_jac->J_R_bg * hdt2;
            out_jac->J_v_bg += -Ra_skew * out_jac->J_R_bg * dt;
            out_jac->J_p_mg += out_jac->J_v_mg * dt - Ra_skew * out_jac->J_R_mg * hdt2;
            out_jac->J_v_mg += -Ra_skew * out_jac->J_R_mg * dt;

            // Update R Jacobians: dR_new = dR * stepR -> J_R_new = stepR^T * J_R + d(stepR)/dparam
            M3 stT = stepR.transpose();
            out_jac->J_R_bg = stT * out_jac->J_R_bg - M3::Identity() * dt;
            // d(Mg * w_raw)/dMg: row r gets w_raw^T in cols [3r..3r+2]
            M39 dMg = M39::Zero();
            dMg.block<1, 3>(0, 0) = w_raw.transpose() * dt;
            dMg.block<1, 3>(1, 3) = w_raw.transpose() * dt;
            dMg.block<1, 3>(2, 6) = w_raw.transpose() * dt;
            out_jac->J_R_mg = stT * out_jac->J_R_mg + dMg;

            // Accel bias Jacobians
            out_jac->J_p_ba += out_jac->J_v_ba * dt - R_mid * hdt2;
            out_jac->J_v_ba += -R_mid * dt;

            // Accel alignment ar: skew(ar)*a_raw = -skew(a_raw)*ar
            M3 d_ar = -R_mid * skew(a_raw);
            out_jac->J_p_ar += out_jac->J_v_ar * dt + d_ar * hdt2;
            out_jac->J_v_ar += d_ar * dt;

            // Accel symmetric scale/cross sc = [s0, s1, s2, s3(xy), s4(xz), s5(yz)]
            M36 Dsc;
            Dsc << a_raw.x(), 0, 0, a_raw.y(), a_raw.z(), 0,
                   0, a_raw.y(), 0, a_raw.x(), 0, a_raw.z(),
                   0, 0, a_raw.z(), 0, a_raw.x(), a_raw.y();
            M36 d_sc = R_mid * Dsc;
            out_jac->J_p_sc += out_jac->J_v_sc * dt + d_sc * hdt2;
            out_jac->J_v_sc += d_sc * dt;

            // Exact 9x9 Forster discrete-time covariance propagation (unit-variance gyro & accel)
            M9 A_cov = M9::Identity();
            A_cov.block<3, 3>(0, 0) = stT;
            A_cov.block<3, 3>(3, 0) = -Ra_skew * dt;
            A_cov.block<3, 3>(6, 0) = -Ra_skew * hdt2;
            A_cov.block<3, 3>(6, 3) = M3::Identity() * dt;
            out_jac->cov_g = A_cov * out_jac->cov_g * A_cov.transpose();
            out_jac->cov_g.block<3, 3>(0, 0) += M3::Identity() * dt;
            out_jac->cov_a = A_cov * out_jac->cov_a * A_cov.transpose();
            double dt3_3 = dt * dt * dt / 3.0;
            out_jac->cov_a.block<3, 3>(3, 3) += M3::Identity() * dt;
            out_jac->cov_a.block<3, 3>(3, 6) += M3::Identity() * hdt2;
            out_jac->cov_a.block<3, 3>(6, 3) += M3::Identity() * hdt2;
            out_jac->cov_a.block<3, 3>(6, 6) += M3::Identity() * dt3_3;
        }

        dp += dv * dt + 0.5 * a_rot * (dt * dt);
        dv += a_rot * dt;
        dR = dR * stepR;

        cur = nxt;
        w_prev_raw = w_nxt_raw;
        a_prev_raw = a_nxt_raw;
    }
}

static Preint compute_preint(
    const vector<ImuSample> &imu, double t0, double t1,
    const V3 &bg, const V3 &ba, const Eigen::Matrix<double, 9, 1> &mg_vec,
    const V3 &ar, const V6 &sc, const V2 &tm) {

    Preint z;
    z.dt = t1 - t0;
    z.bg0 = bg; z.ba0 = ba; z.mg0 = mg_vec; z.ar0 = ar; z.sc0 = sc; z.tm0 = tm;
    M3 Mg;
    Mg << mg_vec[0], mg_vec[1], mg_vec[2],
          mg_vec[3], mg_vec[4], mg_vec[5],
          mg_vec[6], mg_vec[7], mg_vec[8];

    integrate_raw(imu, t0, t1, bg, ba, Mg, ar, sc, tm[0], tm[1], z.dR, z.dv, z.dp, true, &z);

    // Exact central-difference time-offset Jacobians (2 tiny scalar perturbations)
    const double eps = 2e-4;
    for (int k = 0; k < 2; k++) {
        double dgp = tm[0] + (k == 0 ? eps : 0.0), dap = tm[1] + (k == 1 ? eps : 0.0);
        double dgm = tm[0] - (k == 0 ? eps : 0.0), dam = tm[1] - (k == 1 ? eps : 0.0);
        M3 Rp, Rm; V3 vp, vm, pp, pm;
        integrate_raw(imu, t0, t1, bg, ba, Mg, ar, sc, dgp, dap, Rp, vp, pp, false);
        integrate_raw(imu, t0, t1, bg, ba, Mg, ar, sc, dgm, dam, Rm, vm, pm, false);
        z.J_R_tm.col(k) = logSO3(Rm.transpose() * Rp) / (2.0 * eps);
        z.J_v_tm.col(k) = (vp - vm) / (2.0 * eps);
        z.J_p_tm.col(k) = (pp - pm) / (2.0 * eps);
    }
    return z;
}

struct State {
    int N = 0, P = 0, C = 0;
    vector<M3> R;
    vector<V3> p, v;
    vector<V3> X;
    vector<V3> bg, ba;
    vector<M3> R01;
    vector<V3> t01;
    vector<V2> foc; // [f0, f1] per chunk
    V3 g = V3(0, 0, -9.8065);
    Eigen::Matrix<double, 9, 1> mg = Eigen::Matrix<double, 9, 1>::Zero();
    V3 ar = V3::Zero();
    V6 sc = V6::Zero();
    V2 tm = V2::Zero();
    V6 th0 = V6::Zero(); // 2-exponential thermal gyro warm-up basis [c1(3), c2(3)] for imu0
    // Optional secondary IMU (e.g. Aria imu-left at lever arm T_BL from imu-right)
    vector<V3> bg1, ba1;
    Eigen::Matrix<double, 9, 1> mg1 = Eigen::Matrix<double, 9, 1>::Zero();
    V3 ar1 = V3::Zero();
    V6 sc1 = V6::Zero();
    V2 tm1 = V2::Zero();
    V6 th1 = V6::Zero(); // 2-exponential thermal gyro warm-up basis [c1(3), c2(3)] for imu1
    // Optional 3rd camera (e.g. Aria forward 110-deg camera-rgb rigidly mounted on flex_cam pod)
    M3 R_f2 = M3::Identity();
    V3 t_f2 = V3::Zero();
    double foc2 = 0.0;
};

struct Config {
    double chunk_dt = 8.0;
    double sigma_g = 0.0005;
    double sigma_a = 0.003;
    double sigma_g1 = 0.0006;
    double sigma_a1 = 0.0035;
    string imu1_path = "";
    string cabin_mask_path = "";
    double bg_rw = 2e-5;       // rad/s / sqrt(s)
    double bg_curv = 0.0;      // optional 2nd-order gyro-bias curvature prior (rad/s per chunk^2; <=0 disables)
    double ba_rw = 4e-3;       // m/s^2 / sqrt(s)
    double extr_r_rw = 0.00018; // rad per chunk (smooth thermal flex, prevents 16s scale jitter)
    double extr_t_rw = 0.00012; // m per chunk
    double focal_rw = 0.035;   // px per chunk
    double focal_eq_sig = 0.05; // px coupling prior on (f0 - f0_fac) - (f1 - f1_fac) (<=0 disables)
    double vis_weight = 1.0;   // global visual observation weight multiplier
    double vis_kf_neff = 0.0;  // optional fixed per-KF effective-DOF cap (overrides vis_rate if > 0)
    double vis_rate = 0.0;     // optional time-invariant visual effective obs/sec (<=0 disables)
    double loop_boost = 1.0;   // multiplier on long-horizon loop landmarks (1.0 = neutral)
    bool enable_thermal = false; // free 2-exp basis off by default (use real IMU temperature instead!)
    double mg_sym_sig = 0.006; // prior sigma on symmetric gyro scale/non-orthogonality
    double sc_diag_sig = 0.008; // prior sigma on accel diagonal scale
    bool legacy_anchor = false; // if true, pin cam0 instead of auto-pinning IMU-proximate rigid cam
    double huber_px = 1.5;
    double outlier_px = 3.5;
    double recover_px = 1.5;
    double imu_acc_huber = 8.0; // whitened 6-D [rv,rp] Huber threshold (<=0 disables -> L2)
    double imu_gyr_huber = 12.0; // whitened 3-D rR Huber threshold (<=0 disables -> L2)
    bool imu_cauchy = false;    // if true, use Cauchy on accel in Pass 1/2 (heavy moving platforms)
    bool diag_imu_cov = false;  // if true, revert to legacy diagonal IMU whitening instead of exact 9x9 Forster
    int max_iters_p0 = 260;
    int max_iters_p1 = 240;
    int max_iters_p2 = 60;
    int threads = 8;
    bool enable_stereo_flex = true;
    bool enable_focal = true;
    bool enable_gyro_mat = true;
    bool enable_acc_cal = true;
    bool enable_time = true;
    bool check_grad = false;
    bool diag = false;
    bool no_grav_align = false;
    bool pin_kf0 = false;
    string init_calib_path = "";
    string save_calib_path = "";
    string marg_load_path = "";
    string marg_save_path = "";
    int marg_drop_kfs = 0;
    int marg_keep_max = 16;
};

struct MargPrior {
    bool active = false;
    int n_kf = 0;
    vector<int> kf_idx;
    vector<M3> R0;
    vector<V3> p0, v0;
    V3 bg0 = V3::Zero(), ba0 = V3::Zero();
    M3 R01_0 = M3::Identity();
    V3 t01_0 = V3::Zero();
    V2 foc0 = V2::Zero();
    Eigen::Matrix<double, 9, 1> mg0 = Eigen::Matrix<double, 9, 1>::Zero();
    V3 ar0 = V3::Zero();
    V6 sc0 = V6::Zero();
    V2 tm0 = V2::Zero();
    int dim = 0;
    double c0 = 0.0;
    Eigen::MatrixXd H;
    Eigen::VectorXd g;
};

static bool load_marg_prior(const string &path, int N, MargPrior &mp) {
    ifstream f(path, ios::binary);
    if (!f) { cerr << "Cannot open marg_load: " << path << "\n"; return false; }
    char magic[8];
    f.read(magic, 8);
    if (memcmp(magic, "FMRG0001", 8) != 0) { cerr << "Bad marg magic\n"; return false; }
    int32_t n_kf = 0, dim = 0;
    f.read((char *)&n_kf, 4);
    f.read((char *)&dim, 4);
    if (n_kf < 0 || dim != 9 * n_kf + 34) { cerr << "Bad marg dims\n"; return false; }
    mp.n_kf = n_kf;
    mp.dim = dim;
    mp.kf_idx.resize(n_kf);
    if (n_kf > 0) f.read((char *)mp.kf_idx.data(), 4 * n_kf);
    for (int idx : mp.kf_idx) {
        if (idx < 0 || idx >= N) { cerr << "marg kf_idx out of range: " << idx << "/" << N << "\n"; return false; }
    }
    mp.R0.resize(n_kf); mp.p0.resize(n_kf); mp.v0.resize(n_kf);
    for (int a = 0; a < n_kf; a++) {
        double buf[9]; f.read((char *)buf, 72);
        for (int r = 0; r < 3; r++) for (int c = 0; c < 3; c++) mp.R0[a](r, c) = buf[3 * r + c];
    }
    for (int a = 0; a < n_kf; a++) { double b[3]; f.read((char *)b, 24); mp.p0[a] = V3(b[0], b[1], b[2]); }
    for (int a = 0; a < n_kf; a++) { double b[3]; f.read((char *)b, 24); mp.v0[a] = V3(b[0], b[1], b[2]); }
    double cb[3 + 3 + 9 + 3 + 2 + 9 + 3 + 6 + 2];
    f.read((char *)cb, sizeof(cb));
    int o = 0;
    for (int q = 0; q < 3; q++) mp.bg0[q] = cb[o++];
    for (int q = 0; q < 3; q++) mp.ba0[q] = cb[o++];
    for (int r = 0; r < 3; r++) for (int c = 0; c < 3; c++) mp.R01_0(r, c) = cb[o++];
    for (int q = 0; q < 3; q++) mp.t01_0[q] = cb[o++];
    for (int q = 0; q < 2; q++) mp.foc0[q] = cb[o++];
    for (int q = 0; q < 9; q++) mp.mg0[q] = cb[o++];
    for (int q = 0; q < 3; q++) mp.ar0[q] = cb[o++];
    for (int q = 0; q < 6; q++) mp.sc0[q] = cb[o++];
    for (int q = 0; q < 2; q++) mp.tm0[q] = cb[o++];
    f.read((char *)&mp.c0, 8);
    mp.H.resize(dim, dim);
    mp.g.resize(dim);
    f.read((char *)mp.H.data(), (streamsize)sizeof(double) * dim * dim);
    f.read((char *)mp.g.data(), (streamsize)sizeof(double) * dim);
    if (!f) { cerr << "Truncated marg_load file\n"; return false; }
    mp.active = true;
    return true;
}

static bool save_marg_prior(const string &path, const MargPrior &mp) {
    ofstream f(path, ios::binary);
    if (!f) { cerr << "Cannot open marg_save: " << path << "\n"; return false; }
    f.write("FMRG0001", 8);
    int32_t n_kf = mp.n_kf, dim = mp.dim;
    f.write((char *)&n_kf, 4);
    f.write((char *)&dim, 4);
    if (n_kf > 0) f.write((char *)mp.kf_idx.data(), 4 * n_kf);
    for (int a = 0; a < n_kf; a++) {
        double buf[9];
        for (int r = 0; r < 3; r++) for (int c = 0; c < 3; c++) buf[3 * r + c] = mp.R0[a](r, c);
        f.write((char *)buf, 72);
    }
    for (int a = 0; a < n_kf; a++) { double b[3] = {mp.p0[a][0], mp.p0[a][1], mp.p0[a][2]}; f.write((char *)b, 24); }
    for (int a = 0; a < n_kf; a++) { double b[3] = {mp.v0[a][0], mp.v0[a][1], mp.v0[a][2]}; f.write((char *)b, 24); }
    double cb[3 + 3 + 9 + 3 + 2 + 9 + 3 + 6 + 2];
    int o = 0;
    for (int q = 0; q < 3; q++) cb[o++] = mp.bg0[q];
    for (int q = 0; q < 3; q++) cb[o++] = mp.ba0[q];
    for (int r = 0; r < 3; r++) for (int c = 0; c < 3; c++) cb[o++] = mp.R01_0(r, c);
    for (int q = 0; q < 3; q++) cb[o++] = mp.t01_0[q];
    for (int q = 0; q < 2; q++) cb[o++] = mp.foc0[q];
    for (int q = 0; q < 9; q++) cb[o++] = mp.mg0[q];
    for (int q = 0; q < 3; q++) cb[o++] = mp.ar0[q];
    for (int q = 0; q < 6; q++) cb[o++] = mp.sc0[q];
    for (int q = 0; q < 2; q++) cb[o++] = mp.tm0[q];
    f.write((char *)cb, sizeof(cb));
    f.write((char *)&mp.c0, 8);
    f.write((char *)mp.H.data(), (streamsize)sizeof(double) * dim * dim);
    f.write((char *)mp.g.data(), (streamsize)sizeof(double) * dim);
    return (bool)f;
}

struct BlockTriplet {
    int r, c;
    double val;
};

// Fixed-size zero-heap-allocation landmark-to-variable Jacobian block (visual vars have dim 1 or 6)
struct HlxEntry {
    int off;
    int dim; // 1 or 6
    Eigen::Matrix<double, 3, 6> M; // first dim columns valid
};

// Persistent per-pass workspace (allocated ONCE per pass -> zero per-iter mmap/malloc churn!)
struct PassWorkspace {
    int nthreads = 1;
    int nnz = 0;
    int dim_red = 0;
    int n_lm = 0;
    vector<vector<double>> t_vals;
    vector<Eigen::VectorXd> t_rhs;
    vector<M3> Hll_inv;
    vector<V3> gl;
    vector<vector<HlxEntry>> t_hlx;
    vector<int> lm_hlx_beg;
    vector<int> lm_hlx_end;
    vector<int> lm_hlx_tid;
    // Precomputed per-(kf, cam) world-to-camera transforms for O(1) observation projection
    vector<M3> R_iT;
    vector<M3> R01_T;
    vector<M3> R_cw;
    vector<V3> p_cam_w;
    vector<M3> RBc_T;

    void init(int nt, int nnz_, int dim_red_, int n_lm_, int N_, int C_) {
        nthreads = max(1, nt);
        nnz = nnz_;
        dim_red = dim_red_;
        n_lm = n_lm_;
        t_vals.assign(nthreads, vector<double>(nnz, 0.0));
        t_rhs.assign(nthreads, Eigen::VectorXd::Zero(dim_red));
        Hll_inv.assign(n_lm, M3::Zero());
        gl.assign(n_lm, V3::Zero());
        t_hlx.assign(nthreads, {});
        lm_hlx_beg.assign(n_lm, 0);
        lm_hlx_end.assign(n_lm, 0);
        lm_hlx_tid.assign(n_lm, 0);
        R_iT.resize(N_);
        R01_T.resize(C_);
        R_cw.resize(3 * N_);
        p_cam_w.resize(3 * N_);
        RBc_T.resize(3 * N_);
    }
};

// Fast fixed-pattern CSC accumulator with O(1) open-addressed block-slot cache
// and zero-allocation templated block scatter.
struct FastCSC {
    int dim = 0;
    int nnz = 0;
    const int *outer = nullptr;
    const int *inner = nullptr;

    struct BlockSlotEntry {
        uint64_t key = 0; // 0 = empty; else (((uint64_t)r0 + 1) << 32) | (uint32_t)(c0 + 1)
        int slots[6] = {-1, -1, -1, -1, -1, -1};
    };
    vector<BlockSlotEntry> bcache;
    uint32_t bmask = 0;
    int bshift = 0;

    void bind(const Eigen::SparseMatrix<double> &M) {
        dim = (int)M.cols();
        nnz = (int)M.nonZeros();
        outer = M.outerIndexPtr();
        inner = M.innerIndexPtr();
        bcache.clear();
        bmask = 0;
        bshift = 0;
    }

    inline int find_slot(int r, int c) const {
        // Lower triangle: r >= c, column-major CSC -> search inner[outer[c]..outer[c+1]) for r
        const int *beg = inner + outer[c];
        const int *end = inner + outer[c + 1];
        const int *it = lower_bound(beg, end, r);
        return (it != end && *it == r) ? (int)(it - inner) : -1;
    }

    static inline uint64_t make_bkey(int r0, int c0) {
        return (((uint64_t)(uint32_t)r0 + 1ULL) << 32) | ((uint64_t)(uint32_t)c0 + 1ULL);
    }

    void build_block_cache(const vector<pair<int, int>> &uniq_blocks) {
        bcache.clear();
        if (uniq_blocks.empty()) return;
        size_t cap = 1024;
        int bits = 10;
        while (cap < uniq_blocks.size() * 2) { cap <<= 1; bits++; }
        bcache.resize(cap);
        bmask = (uint32_t)(cap - 1);
        bshift = 64 - bits;
        for (const auto &rc : uniq_blocks) {
            int r0 = rc.first, c0 = rc.second;
            if (r0 < c0) continue;
            uint64_t key = make_bkey(r0, c0);
            uint32_t idx = (uint32_t)((key * 11400714819323198485ULL) >> bshift);
            while (bcache[idx].key != 0 && bcache[idx].key != key)
                idx = (idx + 1) & bmask;
            if (bcache[idx].key == key) continue;
            bcache[idx].key = key;
            int max_j = min(6, dim - c0);
            for (int j = 0; j < max_j; j++) {
                int r_want = (r0 == c0) ? (r0 + j) : r0;
                bcache[idx].slots[j] = (r_want < dim) ? find_slot(r_want, c0 + j) : -1;
            }
        }
    }

    inline const int *lookup_block_slots(int r0, int c0) const {
        if (bcache.empty()) return nullptr;
        uint64_t key = make_bkey(r0, c0);
        uint32_t idx = (uint32_t)((key * 11400714819323198485ULL) >> bshift);
        while (true) {
            uint64_t k = bcache[idx].key;
            if (k == key) return bcache[idx].slots;
            if (k == 0) return nullptr;
            idx = (idx + 1) & bmask;
        }
    }

    inline void add_entry(double *vals, int r, int c, double v) const {
        if (v == 0.0) return;
        int slot = find_slot(r, c);
        if (slot >= 0) vals[slot] += v;
    }

    template <typename Derived>
    inline void add_sym_block(double *vals, int r0, int c0, const Eigen::MatrixBase<Derived> &B) const {
        const int nr = (int)B.rows(), nc = (int)B.cols();
        if (r0 == c0) {
            const int *slots = (nc <= 6) ? lookup_block_slots(r0, c0) : nullptr;
            if (slots) {
                for (int j = 0; j < nc; j++) {
                    int sl = slots[j];
                    if (sl >= 0) {
                        double *dst = vals + sl;
                        for (int i = j; i < nr; i++) dst[i - j] += B(i, j);
                    }
                }
                return;
            }
            for (int j = 0; j < nc; j++) {
                int col = c0 + j;
                const int *beg = inner + outer[col];
                const int *end = inner + outer[col + 1];
                const int *it = lower_bound(beg, end, r0 + j);
                if (it != end && *it == r0 + j) {
                    double *dst = vals + (it - inner);
                    for (int i = j; i < nr; i++) dst[i - j] += B(i, j);
                }
            }
        } else if (r0 > c0) {
            const int *slots = (nc <= 6) ? lookup_block_slots(r0, c0) : nullptr;
            if (slots) {
                for (int j = 0; j < nc; j++) {
                    int sl = slots[j];
                    if (sl >= 0) {
                        double *dst = vals + sl;
                        for (int i = 0; i < nr; i++) dst[i] += B(i, j);
                    }
                }
                return;
            }
            for (int j = 0; j < nc; j++) {
                int col = c0 + j;
                const int *beg = inner + outer[col];
                const int *end = inner + outer[col + 1];
                const int *it = lower_bound(beg, end, r0);
                if (it != end && *it == r0) {
                    double *dst = vals + (it - inner);
                    for (int i = 0; i < nr; i++) dst[i] += B(i, j);
                }
            }
        } else {
            // Store transpose in lower triangle: row = c0 + j, col = r0 + i
            const int *slots = (nr <= 6) ? lookup_block_slots(c0, r0) : nullptr;
            if (slots) {
                for (int i = 0; i < nr; i++) {
                    int sl = slots[i];
                    if (sl >= 0) {
                        double *dst = vals + sl;
                        for (int j = 0; j < nc; j++) dst[j] += B(i, j);
                    }
                }
                return;
            }
            for (int i = 0; i < nr; i++) {
                int col = r0 + i;
                const int *beg = inner + outer[col];
                const int *end = inner + outer[col + 1];
                const int *it = lower_bound(beg, end, c0);
                if (it != end && *it == c0) {
                    double *dst = vals + (it - inner);
                    for (int j = 0; j < nc; j++) dst[j] += B(i, j);
                }
            }
        }
    }
};

// Accumulate symmetric lower triangle (row >= col) into triplets (used once to build CSC pattern)
static inline void add_sym_block(vector<Eigen::Triplet<double>> &trips,
                                 int r0, int c0, const Eigen::MatrixXd &B) {
    int nr = B.rows(), nc = B.cols();
    if (r0 == c0) {
        for (int i = 0; i < nr; i++) {
            for (int j = 0; j <= i; j++) {
                double val = B(i, j);
                if (val != 0.0) trips.emplace_back(r0 + i, c0 + j, val);
            }
        }
    } else if (r0 > c0) {
        for (int i = 0; i < nr; i++)
            for (int j = 0; j < nc; j++) {
                double val = B(i, j);
                if (val != 0.0) trips.emplace_back(r0 + i, c0 + j, val);
            }
    } else {
        // Store transpose in lower triangle
        for (int i = 0; i < nr; i++)
            for (int j = 0; j < nc; j++) {
                double val = B(i, j);
                if (val != 0.0) trips.emplace_back(c0 + j, r0 + i, val);
            }
    }
}

struct VarSlice {
    int off;
    int dim;
};

static inline void add_factor_fast(
    const FastCSC &csc, double *vals, Eigen::VectorXd &rhs,
    const vector<VarSlice> &vars, const vector<Eigen::MatrixXd> &Js,
    const Eigen::VectorXd &r, double weight = 1.0) {
    int nv = (int)vars.size();
    for (int a = 0; a < nv; a++) {
        rhs.segment(vars[a].off, vars[a].dim).noalias() -= weight * (Js[a].transpose() * r);
        for (int b = 0; b <= a; b++) {
            Eigen::MatrixXd H = weight * (Js[a].transpose() * Js[b]);
            csc.add_sym_block(vals, vars[a].off, vars[b].off, H);
        }
    }
}

static inline void add_factor(
    vector<Eigen::Triplet<double>> &trips, Eigen::VectorXd &rhs,
    const vector<VarSlice> &vars, const vector<Eigen::MatrixXd> &Js,
    const Eigen::VectorXd &r, double weight = 1.0) {
    int nv = (int)vars.size();
    for (int a = 0; a < nv; a++) {
        rhs.segment(vars[a].off, vars[a].dim).noalias() -= weight * (Js[a].transpose() * r);
        for (int b = 0; b <= a; b++) {
            Eigen::MatrixXd H = weight * (Js[a].transpose() * Js[b]);
            add_sym_block(trips, vars[a].off, vars[b].off, H);
        }
    }
}

int main(int argc, char **argv) {
    if (argc < 3) {
        cerr << "Usage: flex_viba <packet.bin> <out_prefix> [options]\n";
        return 1;
    }
    string pkt_path = argv[1];
    string out_prefix = argv[2];
    Config cfg;
    for (int i = 3; i < argc; i++) {
        string a = argv[i];
        auto nextd = [&]() { return (i + 1 < argc) ? atof(argv[++i]) : 0.0; };
        auto nexti = [&]() { return (i + 1 < argc) ? atoi(argv[++i]) : 0; };
        if (a == "--chunk_dt") cfg.chunk_dt = nextd();
        else if (a == "--bg_rw") cfg.bg_rw = nextd();
        else if (a == "--bg_curv") cfg.bg_curv = nextd();
        else if (a == "--ba_rw") cfg.ba_rw = nextd();
        else if (a == "--extr_r_rw") cfg.extr_r_rw = nextd();
        else if (a == "--extr_t_rw") cfg.extr_t_rw = nextd();
        else if (a == "--focal_rw") cfg.focal_rw = nextd();
        else if (a == "--threads") cfg.threads = max(1, nexti());
        else if (a == "--iters0") cfg.max_iters_p0 = nexti();
        else if (a == "--iters1") cfg.max_iters_p1 = nexti();
        else if (a == "--iters2") cfg.max_iters_p2 = nexti();
        else if (a == "--outlier") cfg.outlier_px = nextd();
        else if (a == "--no_flex") cfg.enable_stereo_flex = false;
        else if (a == "--no_focal") cfg.enable_focal = false;
        else if (a == "--no_gyro") cfg.enable_gyro_mat = false;
        else if (a == "--no_acc") cfg.enable_acc_cal = false;
        else if (a == "--no_time") cfg.enable_time = false;
        else if (a == "--no_thermal") cfg.enable_thermal = false;
        else if (a == "--check_grad") cfg.check_grad = true;
        else if (a == "--diag") cfg.diag = true;
        else if (a == "--imu1" && i + 1 < argc) cfg.imu1_path = argv[++i];
        else if (a == "--cabin_mask" && i + 1 < argc) cfg.cabin_mask_path = argv[++i];
        else if (a == "--sigma_g") cfg.sigma_g = nextd();
        else if (a == "--sigma_a") cfg.sigma_a = nextd();
        else if (a == "--sigma_g1") cfg.sigma_g1 = nextd();
        else if (a == "--sigma_a1") cfg.sigma_a1 = nextd();
        else if (a == "--imu_acc_huber") cfg.imu_acc_huber = nextd();
        else if (a == "--imu_gyr_huber") cfg.imu_gyr_huber = nextd();
        else if (a == "--imu_cauchy") cfg.imu_cauchy = true;
        else if (a == "--diag_imu_cov") cfg.diag_imu_cov = true;
        else if (a == "--focal_eq_sig") cfg.focal_eq_sig = nextd();
        else if (a == "--vis_weight") cfg.vis_weight = nextd();
        else if (a == "--vis_kf_neff") cfg.vis_kf_neff = nextd();
        else if (a == "--vis_rate") cfg.vis_rate = nextd();
        else if (a == "--loop_boost") cfg.loop_boost = nextd();
        else if (a == "--mg_sym_sig") cfg.mg_sym_sig = nextd();
        else if (a == "--sc_diag_sig") cfg.sc_diag_sig = nextd();
        else if (a == "--legacy_anchor") cfg.legacy_anchor = true;
        else if (a == "--no_grav_align") cfg.no_grav_align = true;
        else if (a == "--pin_kf0") cfg.pin_kf0 = true;
        else if (a == "--init_calib" && i + 1 < argc) cfg.init_calib_path = argv[++i];
        else if (a == "--save_calib" && i + 1 < argc) cfg.save_calib_path = argv[++i];
        else if (a == "--marg_load" && i + 1 < argc) cfg.marg_load_path = argv[++i];
        else if (a == "--marg_save" && i + 1 < argc) cfg.marg_save_path = argv[++i];
        else if (a == "--marg_drop_kfs") cfg.marg_drop_kfs = nexti();
        else if (a == "--marg_keep_max") cfg.marg_keep_max = max(1, nexti());
    }

    auto t_prog0 = chrono::steady_clock::now();

    // 1. Read binary packet ("FVBA0001" pinhole, "FVBA0002" 2-cam fisheye, "FVBA0003" 3-cam fisheye+RGB)
    ifstream f(pkt_path, ios::binary);
    if (!f) { cerr << "Cannot open packet: " << pkt_path << "\n"; return 2; }
    char magic[8];
    f.read(magic, 8);
    int pkt_ver = 0;
    if (memcmp(magic, "FVBA0001", 8) == 0) pkt_ver = 1;
    else if (memcmp(magic, "FVBA0002", 8) == 0) pkt_ver = 2;
    else if (memcmp(magic, "FVBA0003", 8) == 0) pkt_ver = 3;
    else { cerr << "Bad packet magic\n"; return 3; }
    const int ncams = (pkt_ver >= 3) ? 3 : 2;
    const bool has_cam2 = (ncams == 3);
    int64_t H[5];
    f.read((char *)H, sizeof(H));
    int N = (int)H[0], P = (int)H[1], O = (int)H[2], I_cnt = (int)H[3], C_obs = (int)H[4];

    double K_fac[3][4];
    memset(K_fac, 0, sizeof(K_fac));
    f.read((char *)K_fac, ncams * 4 * sizeof(double));
    double aspect[3] = {
        K_fac[0][1] / max(K_fac[0][0], 1e-9),
        K_fac[1][1] / max(K_fac[1][0], 1e-9),
        has_cam2 ? (K_fac[2][1] / max(K_fac[2][0], 1e-9)) : 1.0
    };

    Eigen::Matrix<double, 4, 4, Eigen::RowMajor> Tbc0_raw, Tbc1_raw, Tbc2_raw;
    Tbc2_raw.setIdentity();
    f.read((char *)Tbc0_raw.data(), 16 * sizeof(double));
    f.read((char *)Tbc1_raw.data(), 16 * sizeof(double));
    if (has_cam2) f.read((char *)Tbc2_raw.data(), 16 * sizeof(double));
    int cam_model = 0;
    double cam_dist[3][12];
    memset(cam_dist, 0, sizeof(cam_dist));
    if (pkt_ver >= 2) {
        int64_t cm64 = 0;
        f.read((char *)&cm64, sizeof(cm64));
        cam_model = (int)cm64;
        f.read((char *)cam_dist, ncams * 12 * sizeof(double));
    }
    cerr << "CAMERA model=" << (cam_model == 0 ? "PINHOLE" : (cam_model == 1 ? "RAD_TAN_THIN_PRISM_FISHEYE" : "PINHOLE_RADTAN"))
         << " ncams=" << ncams
         << " f0=" << fixed << setprecision(2) << K_fac[0][0]
         << " f1=" << K_fac[1][0];
    if (has_cam2) cerr << " f2=" << K_fac[2][0];
    cerr << " | imu_robust=(" << setprecision(1) << cfg.imu_acc_huber
         << "," << cfg.imu_gyr_huber << (cfg.imu_cauchy ? ",CauchyP12" : ",Huber") << ")" << endl;
    M3 RB0_raw = Tbc0_raw.block<3, 3>(0, 0);
    V3 tB0_raw = Tbc0_raw.block<3, 1>(0, 3);
    M3 RB1_raw = Tbc1_raw.block<3, 3>(0, 0);
    V3 tB1_raw = Tbc1_raw.block<3, 1>(0, 3);
    M3 RB2_raw = Tbc2_raw.block<3, 3>(0, 0);
    V3 tB2_raw = Tbc2_raw.block<3, 1>(0, 3);
    // Physically anchor the camera rigidly mounted next to imu0 (e.g. Aria camera-slam-right,
    // 6.7mm from imu-right) and flex the opposite-temple camera across the flexible nose bridge!
    const int rigid_cam = (!cfg.legacy_anchor && tB1_raw.norm() < tB0_raw.norm()) ? 1 : 0;
    const int flex_cam = 1 - rigid_cam;
    M3 RB0 = (rigid_cam == 0) ? RB0_raw : RB1_raw;
    V3 tB0 = (rigid_cam == 0) ? tB0_raw : tB1_raw;
    M3 RB1_fac = (flex_cam == 1) ? RB1_raw : RB0_raw;
    V3 tB1_fac = (flex_cam == 1) ? tB1_raw : tB0_raw;
    M3 R01_fac = RB0.transpose() * RB1_fac;
    V3 t01_fac = RB0.transpose() * (tB1_fac - tB0);
    // cam2 (camera-rgb) is mounted 1.38 cm from flex_cam (slam-left) in the same rigid left pod
    M3 R_f2_fac = RB1_fac.transpose() * RB2_raw;
    V3 t_f2_fac = RB1_fac.transpose() * (tB2_raw - tB1_fac);
    double B_fac = t01_fac.norm();
    cerr << "ANCHOR rigid_cam=cam" << rigid_cam << " (|t_B|=" << fixed << setprecision(4) << tB0.norm()
         << "m) flex_cam=cam" << flex_cam << " (|t_B|=" << tB1_fac.norm() << "m)";
    if (has_cam2) cerr << " cam2_rgb (|t_f2|=" << t_f2_fac.norm() << "m on flex pod)";
    cerr << " | extr_r_rw=" << setprecision(5) << cfg.extr_r_rw
         << " focal_eq=" << setprecision(3) << cfg.focal_eq_sig
         << " vis_w=" << cfg.vis_weight << " vis_rate=" << setprecision(1) << cfg.vis_rate
         << "/s loop_boost=" << cfg.loop_boost << "x" << endl;

    vector<double> times(N);
    f.read((char *)times.data(), N * sizeof(double));

    State st;
    st.N = N; st.P = P;
    st.R.resize(N); st.p.resize(N); st.v.resize(N);
    vector<double> qbuf(4 * N), pbuf(3 * N), vbuf(3 * N);
    f.read((char *)qbuf.data(), 4 * N * sizeof(double));
    f.read((char *)pbuf.data(), 3 * N * sizeof(double));
    f.read((char *)vbuf.data(), 3 * N * sizeof(double));
    for (int i = 0; i < N; i++) {
        Q q(qbuf[4 * i], qbuf[4 * i + 1], qbuf[4 * i + 2], qbuf[4 * i + 3]);
        q.normalize();
        st.R[i] = q.toRotationMatrix();
        st.p[i] = V3(pbuf[3 * i], pbuf[3 * i + 1], pbuf[3 * i + 2]);
        st.v[i] = V3(vbuf[3 * i], vbuf[3 * i + 1], vbuf[3 * i + 2]);
    }

    // Optional cabin mask sidecar (N uint8 bytes) for Moving-Platform accel decoupling (v4.6-MP)
    vector<uint8_t> cabin_kf(N, 0);
    int n_cabin_kfs = 0;
    if (!cfg.cabin_mask_path.empty()) {
        ifstream fc(cfg.cabin_mask_path, ios::binary);
        if (fc) {
            fc.read((char *)cabin_kf.data(), N);
            if ((int)fc.gcount() == N) {
                for (auto b : cabin_kf) if (b) n_cabin_kfs++;
                cerr << "CABIN_MASK loaded " << n_cabin_kfs << "/" << N
                     << " moving-cabin KFs (v5.2 Newtonian: visual decoupled, IMU=1.0x full)" << endl;
            } else {
                fill(cabin_kf.begin(), cabin_kf.end(), 0);
            }
        }
    }

    st.X.resize(P);
    if (P > 0) {
        vector<double> xbuf(3 * P);
        f.read((char *)xbuf.data(), 3 * P * sizeof(double));
        for (int j = 0; j < P; j++)
            st.X[j] = V3(xbuf[3 * j], xbuf[3 * j + 1], xbuf[3 * j + 2]);
    }

    vector<Obs> obs(O);
    vector<double> kf_vis_scale(N, cfg.vis_weight);
    if (O > 0) {
        vector<double> obuf(6 * O);
        f.read((char *)obuf.data(), 6 * O * sizeof(double));
        for (int j = 0; j < O; j++) {
            obs[j] = {(int)llround(obuf[6 * j]), (int)llround(obuf[6 * j + 1]),
                      (int)llround(obuf[6 * j + 2]), obuf[6 * j + 3], obuf[6 * j + 4],
                      obuf[6 * j + 5]};
        }
        // v5.2 Newtonian Moving-Cabin Visual Decoupling:
        // On detected moving-cabin KFs (where |int(R*a+g)dt - dv_vis| proves visual features are
        // locked onto accelerating cabin walls), drop cabin visual obs so static tram/train seats
        // cannot fight Newton's 2nd Law (dual-IMU bridge) or snap back pre/post-transit PGO loops.
        if (n_cabin_kfs > 0) {
            vector<int> non_cab_cnt(P, 0);
            for (const auto &o : obs) {
                if (!cabin_kf[o.kf]) non_cab_cnt[o.lm]++;
            }
            vector<Obs> obs_clean;
            obs_clean.reserve(obs.size());
            int dropped_cab = 0;
            for (const auto &o : obs) {
                if (!cabin_kf[o.kf] && non_cab_cnt[o.lm] >= 2) {
                    obs_clean.push_back(o);
                } else {
                    dropped_cab++;
                }
            }
            cerr << "CABIN_VIS_DECOUPLE dropped " << dropped_cab << "/" << obs.size()
                 << " moving-cabin visual obs (kept " << obs_clean.size() << " static-world obs)" << endl;
            obs.swap(obs_clean);
            O = (int)obs.size();
        }
        // Identify temporally uncorrelated long-horizon loop landmarks (span > 25 s)
        vector<int> lm_min(P, N), lm_max(P, -1);
        for (const auto &o : obs) {
            if (o.kf < lm_min[o.lm]) lm_min[o.lm] = o.kf;
            if (o.kf > lm_max[o.lm]) lm_max[o.lm] = o.kf;
        }
        vector<uint8_t> is_loop_lm(P, 0);
        for (int j = 0; j < P; j++) {
            if (lm_max[j] > lm_min[j] && (times[lm_max[j]] - times[lm_min[j]]) > 25.0)
                is_loop_lm[j] = 1;
        }
        if (cfg.vis_kf_neff > 0.0 || cfg.vis_rate > 0.0) {
            vector<double> kf_wsum(N, 0.0);
            for (const auto &o : obs) kf_wsum[o.kf] += o.w;
            for (int i = 0; i < N; i++) {
                double dt_i = 0.4;
                if (N >= 2) {
                    if (i == 0) dt_i = times[1] - times[0];
                    else if (i == N - 1) dt_i = times[N - 1] - times[N - 2];
                    else dt_i = 0.5 * (times[i + 1] - times[i - 1]);
                    dt_i = clamp(dt_i, 0.15, 2.0);
                }
                double neff_i = (cfg.vis_kf_neff > 0.0) ? cfg.vis_kf_neff : (cfg.vis_rate * dt_i);
                kf_vis_scale[i] = (kf_wsum[i] > neff_i) ? (neff_i / kf_wsum[i]) : 1.0;
                kf_vis_scale[i] *= cfg.vis_weight;
            }
        }
        for (auto &o : obs) {
            double sc = kf_vis_scale[o.kf];
            if (is_loop_lm[o.lm] && cfg.loop_boost > 1.0)
                sc = min(1.0 * cfg.vis_weight, sc * cfg.loop_boost);
            o.w *= sc;
        }
    }

    vector<CandObs> cands(C_obs);
    if (C_obs > 0) {
        vector<double> cbuf(5 * C_obs);
        f.read((char *)cbuf.data(), 5 * C_obs * sizeof(double));
        for (int j = 0; j < C_obs; j++) {
            cands[j] = {(int)llround(cbuf[5 * j]), (int)llround(cbuf[5 * j + 1]),
                        (int)llround(cbuf[5 * j + 2]), cbuf[5 * j + 3], cbuf[5 * j + 4]};
        }
    }

    vector<ImuSample> imu(I_cnt);
    if (I_cnt > 0) {
        vector<double> ibuf(7 * I_cnt);
        f.read((char *)ibuf.data(), 7 * I_cnt * sizeof(double));
        for (int j = 0; j < I_cnt; j++) {
            imu[j].t = ibuf[7 * j];
            imu[j].w = V3(ibuf[7 * j + 1], ibuf[7 * j + 2], ibuf[7 * j + 3]);
            imu[j].a = V3(ibuf[7 * j + 4], ibuf[7 * j + 5], ibuf[7 * j + 6]);
        }
    }
    f.close();

    // 2. Setup chunks
    double duration = times.back() - times.front();
    int C = max(1, (int)(duration / cfg.chunk_dt) + 1);
    st.C = C;
    vector<int> ci(N);
    for (int i = 0; i < N; i++)
        ci[i] = min(C - 1, max(0, (int)((times[i] - times.front()) / cfg.chunk_dt)));
    st.bg.assign(C, V3::Zero());
    st.ba.assign(C, V3::Zero());
    st.R01.assign(C, R01_fac);
    st.t01.assign(C, t01_fac);
    st.foc.assign(C, V2(K_fac[0][0], K_fac[1][0]));
    st.R_f2 = R_f2_fac;
    st.t_f2 = t_f2_fac;
    st.foc2 = has_cam2 ? K_fac[2][0] : 0.0;

    if (!cfg.init_calib_path.empty()) {
        ifstream fc(cfg.init_calib_path);
        if (fc) {
            V3 bg_i = V3::Zero(), ba_i = V3::Zero(), t01_i = t01_fac;
            M3 R01_i = R01_fac;
            V2 foc_i(K_fac[0][0], K_fac[1][0]);
            for (int q = 0; q < 9; q++) fc >> st.mg[q];
            for (int q = 0; q < 3; q++) fc >> st.ar[q];
            for (int q = 0; q < 6; q++) fc >> st.sc[q];
            for (int q = 0; q < 2; q++) fc >> st.tm[q];
            for (int q = 0; q < 3; q++) fc >> bg_i[q];
            for (int q = 0; q < 3; q++) fc >> ba_i[q];
            for (int r = 0; r < 3; r++) for (int c_ = 0; c_ < 3; c_++) fc >> R01_i(r, c_);
            for (int q = 0; q < 3; q++) fc >> t01_i[q];
            fc >> foc_i[0] >> foc_i[1];
            st.bg.assign(C, bg_i);
            st.ba.assign(C, ba_i);
            st.R01.assign(C, R01_i);
            st.t01.assign(C, t01_i);
            st.foc.assign(C, foc_i);
        }
    }

    // Optional secondary IMU sidecar ("FIMU0001")
    bool has_imu1 = false;
    vector<ImuSample> imu1;
    M3 R_BL_fac = M3::Identity();
    V3 t_BL = V3::Zero();
    vector<V3> arm_v(N, V3::Zero());
    if (!cfg.imu1_path.empty()) {
        ifstream f1(cfg.imu1_path, ios::binary);
        if (!f1) { cerr << "Cannot open imu1 sidecar: " << cfg.imu1_path << "\n"; return 4; }
        char m1[8];
        f1.read(m1, 8);
        if (memcmp(m1, "FIMU0001", 8) != 0) { cerr << "Bad imu1 magic\n"; return 5; }
        int64_t I1_cnt = 0;
        f1.read((char *)&I1_cnt, sizeof(I1_cnt));
        Eigen::Matrix<double, 4, 4, Eigen::RowMajor> TBL_raw;
        f1.read((char *)TBL_raw.data(), 16 * sizeof(double));
        R_BL_fac = TBL_raw.block<3, 3>(0, 0);
        t_BL = TBL_raw.block<3, 1>(0, 3);
        imu1.resize((size_t)I1_cnt);
        if (I1_cnt > 0) {
            vector<double> ib1(7 * (size_t)I1_cnt);
            f1.read((char *)ib1.data(), 7 * (size_t)I1_cnt * sizeof(double));
            for (int64_t j = 0; j < I1_cnt; j++) {
                imu1[j].t = ib1[7 * j];
                imu1[j].w = V3(ib1[7 * j + 1], ib1[7 * j + 2], ib1[7 * j + 3]);
                imu1[j].a = V3(ib1[7 * j + 4], ib1[7 * j + 5], ib1[7 * j + 6]);
            }
            has_imu1 = true;
            st.bg1.assign(C, V3::Zero());
            st.ba1.assign(C, V3::Zero());
        }
        f1.close();
    }

    // Helper: compute exact time-aligned rigid-body lever-arm tangential velocity
    // u_i = omega_B(t_i - tm[0]) x t_BL at each keyframe using linear interpolation of imu0.
    auto update_arm_v = [&](const State &S) {
        if (!has_imu1 || imu.empty()) return;
        M3 A_gyr0 = M3::Identity();
        A_gyr0(0,0)+=S.mg[0]; A_gyr0(0,1)+=S.mg[1]; A_gyr0(0,2)+=S.mg[2];
        A_gyr0(1,0)+=S.mg[3]; A_gyr0(1,1)+=S.mg[4]; A_gyr0(1,2)+=S.mg[5];
        A_gyr0(2,0)+=S.mg[6]; A_gyr0(2,1)+=S.mg[7]; A_gyr0(2,2)+=S.mg[8];
        for (int i = 0; i < N; i++) {
            double ts = times[i] - S.tm[0];
            auto it = lower_bound(imu.begin(), imu.end(), ts,
                                  [](const ImuSample &s, double val) { return s.t < val; });
            V3 w_raw;
            if (it == imu.begin()) w_raw = it->w;
            else if (it == imu.end()) w_raw = imu.back().w;
            else {
                auto prev = it - 1;
                double den = it->t - prev->t;
                double a = (den > 1e-12) ? clamp((ts - prev->t) / den, 0.0, 1.0) : 0.0;
                w_raw = (1.0 - a) * prev->w + a * it->w;
            }
            V3 w_corr = A_gyr0 * w_raw - S.bg[ci[i]];
            arm_v[i] = w_corr.cross(t_BL);
        }
    };
    update_arm_v(st);

    // Initialize gravity from VIO poses + raw IMU average specific force, then pre-rotate
    // the entire state (R, p, v, X) so gravity is EXACTLY [0, 0, -9.8065] (4-DOF VI-BA gauge!).
    // This eliminates 50-150m rigid-body tilt unwinding around a noisy kf 0 startup pose.
    M3 R_grav_align = M3::Identity();
    if (!cfg.no_grav_align) {
        V3 av = V3::Zero();
        for (int i = 0; i < N - 1; i++) {
            M3 dR; V3 dv, dp;
            integrate_raw(imu, times[i], times[i + 1], V3::Zero(), V3::Zero(),
                          M3::Zero(), V3::Zero(), V6::Zero(), 0.0, 0.0, dR, dv, dp, false);
            av += st.R[i] * dv;
        }
        V3 g_est = -av.normalized();
        V3 g_tgt(0.0, 0.0, -1.0);
        V3 axis = g_est.cross(g_tgt);
        double sin_a = axis.norm();
        double cos_a = clamp(g_est.dot(g_tgt), -1.0, 1.0);
        if (sin_a > 1e-9) {
            R_grav_align = expSO3((atan2(sin_a, cos_a) / sin_a) * axis);
        } else if (cos_a < 0.0) {
            R_grav_align = expSO3(V3(M_PI, 0.0, 0.0));
        }
        for (int i = 0; i < N; i++) {
            st.R[i] = R_grav_align * st.R[i];
            st.p[i] = R_grav_align * st.p[i];
            st.v[i] = R_grav_align * st.v[i];
        }
        for (int j = 0; j < P; j++) st.X[j] = R_grav_align * st.X[j];
        st.g = V3(0.0, 0.0, -9.8065);
    }

    MargPrior marg_prior;
    if (!cfg.marg_load_path.empty()) {
        if (has_imu1 || has_cam2) { cerr << "marg_load unsupported with imu1/cam2\n"; return 6; }
        if (!load_marg_prior(cfg.marg_load_path, N, marg_prior)) return 7;
    }
    const bool marg_mode = marg_prior.active || !cfg.marg_save_path.empty();

    // Pick well-constrained mid-walk gauge anchor keyframe (or kf 0 when --pin_kf0 is set for causal sliding windows)
    int anchor_kf = cfg.pin_kf0 ? 0 : (N / 2);
    if (!cfg.pin_kf0) {
        vector<int> kf_obs_cnt(N, 0);
        for (const auto &o : obs) kf_obs_cnt[o.kf]++;
        for (int off = 0; off < N / 2; off++) {
            int c1 = N / 2 + off, c2 = N / 2 - off;
            if (c1 < N && kf_obs_cnt[c1] >= 50) { anchor_kf = c1; break; }
            if (c2 >= 0 && kf_obs_cnt[c2] >= 50) { anchor_kf = c2; break; }
        }
    }
    V3 anchor_axis(1.0, 0.0, 0.0);
    V3 anchor_w = V3(0.0, 0.0, 1.0).cross(st.R[anchor_kf] * anchor_axis);
    if (anchor_w.norm() < 0.2) {
        anchor_axis = V3(0.0, 1.0, 0.0);
        anchor_w = V3(0.0, 0.0, 1.0).cross(st.R[anchor_kf] * anchor_axis);
    }
    anchor_w.normalize();

    cerr << "FLEX_VIBA loaded N=" << N << " P=" << P << " O=" << O << " I=" << I_cnt
         << (has_imu1 ? (" I1=" + to_string(imu1.size())) : "")
         << " C=" << C << " B_fac=" << fixed << setprecision(4) << B_fac
         << " anchor_kf=" << anchor_kf << " g=[0,0,-9.8065] (4-DOF gauge)" << endl;

    // Variable layout in reduced system:
    //   Keyframes: 0 .. 9*N - 1  (kf i: [dtheta(3), dp(3), dv(3)] at 9*i)
    //   Chunks:    9*N .. 9*N + CH_STRIDE*C - 1  (chunk k: [bg(3), ba(3), dphi01(3), dt01(3), df0(1), df1(1), (opt: bg1(3), ba1(3))])
    //   Globals:   OFF_GL .. +DIM_GL-1 ([g(3), mg(9), ar(3), sc(6), tm(2), (opt: mg1(9), ar1(3), sc1(6), tm1(2))])
    const int CH_STRIDE = has_imu1 ? 20 : 14;
    const int DIM_GL_BASE = has_imu1 ? 55 : 29;
    const int DIM_GL = DIM_GL_BASE + (has_cam2 ? 7 : 0);
    const int OFF_KF = 0;
    const int OFF_CH = 9 * N;
    const int OFF_GL = OFF_CH + CH_STRIDE * C;
    const int DIM_RED = OFF_GL + DIM_GL;

    auto kf_pose_off = [&](int i) { return OFF_KF + 9 * i; };
    auto kf_vel_off  = [&](int i) { return OFF_KF + 9 * i + 6; };
    auto ch_bg_off   = [&](int k) { return OFF_CH + CH_STRIDE * k; };
    auto ch_ba_off   = [&](int k) { return OFF_CH + CH_STRIDE * k + 3; };
    auto ch_r01_off  = [&](int k) { return OFF_CH + CH_STRIDE * k + 6; };
    auto ch_t01_off  = [&](int k) { return OFF_CH + CH_STRIDE * k + 9; };
    auto ch_foc_off  = [&](int k) { return OFF_CH + CH_STRIDE * k + 12; };
    auto ch_bg1_off  = [&](int k) { return OFF_CH + CH_STRIDE * k + 14; };
    auto ch_ba1_off  = [&](int k) { return OFF_CH + CH_STRIDE * k + 17; };
    const int G_OFF   = OFF_GL;
    const int MG_OFF  = OFF_GL + 3;
    const int AR_OFF  = OFF_GL + 12;
    const int SC_OFF  = OFF_GL + 15;
    const int TM_OFF  = OFF_GL + 21;
    const int MG1_OFF = OFF_GL + 23;
    const int AR1_OFF = OFF_GL + 32;
    const int SC1_OFF = OFF_GL + 35;
    const int TM1_OFF = OFF_GL + 41;
    const int TH0_OFF = OFF_GL + (has_imu1 ? 43 : 23);
    const int TH1_OFF = OFF_GL + 49;
    const int C2R_OFF = OFF_GL + DIM_GL_BASE;
    const int C2T_OFF = OFF_GL + DIM_GL_BASE + 3;
    const int C2F_OFF = OFF_GL + DIM_GL_BASE + 6;

    // Precompute 2-exponential thermal basis increments dphi1[k], dphi2[k] for chunk transitions (k-1 -> k)
    vector<double> dphi1(C, 0.0), dphi2(C, 0.0);
    for (int k = 1; k < C; k++) {
        double t_prev = (k - 1) * cfg.chunk_dt;
        double t_cur  = k * cfg.chunk_dt;
        dphi1[k] = (1.0 - exp(-t_cur / 150.0)) - (1.0 - exp(-t_prev / 150.0));
        dphi2[k] = (1.0 - exp(-t_cur / 600.0)) - (1.0 - exp(-t_prev / 600.0));
    }

    // Initial velocities & mid-walk anchor saved for 4-DOF gauge
    V3 v0_init = st.v[0];
    M3 R_anc_init = st.R[anchor_kf];
    V3 p_anc_init = st.p[anchor_kf];
    (void)R_anc_init;

    // Helper: group observations by landmark
    auto build_lm_obs = [&](int num_P, const vector<Obs> &cur_obs) {
        vector<vector<int>> lm_obs(num_P);
        for (int idx = 0; idx < (int)cur_obs.size(); idx++) {
            lm_obs[cur_obs[idx].lm].push_back(idx);
        }
        return lm_obs;
    };

    // Helper: robust loss (mode 0 = Huber, mode 1 = Cauchy)
    auto robust_rho_w = [](double e2, int mode, double scale, double &rho, double &w) {
        if (mode == 0) {
            double d = sqrt(max(e2, 0.0));
            if (d <= scale) { rho = 0.5 * e2; w = 1.0; }
            else { rho = scale * (d - 0.5 * scale); w = scale / d; }
        } else {
            double s2 = scale * scale;
            double inv = 1.0 / (1.0 + e2 / s2);
            rho = 0.5 * s2 * log(1.0 + e2 / s2);
            w = inv;
        }
    };

    // Helper: build fixed structural sparsity pattern of Smat once per pass (+ unique block list for O(1) cache)
    // Deduplicates block coordinates FIRST (36x fewer ints than expanding per-landmark!), then expands unique blocks.
    auto build_pattern = [&](const vector<Obs> &cur_obs, const vector<vector<int>> &lm_obs,
                             bool freeze_calib, vector<pair<int, int>> *uniq_blocks_out = nullptr) -> Eigen::SparseMatrix<double> {
        vector<vector<uint64_t>> blk_entries(DIM_RED);
        auto pack_blk = [](int r0, int nr, int nc) -> uint64_t {
            return ((uint64_t)(uint32_t)r0 << 16) | ((uint64_t)(uint8_t)nr << 8) | (uint64_t)(uint8_t)nc;
        };
        auto mark_block = [&](int r0, int nr, int c0, int nc) {
            if (r0 >= c0) blk_entries[c0].push_back(pack_blk(r0, nr, nc));
            else blk_entries[r0].push_back(pack_blk(c0, nc, nr));
        };

        // Visual structural fill-in per landmark
        vector<pair<int, int>> vlist;
        for (const auto &olist : lm_obs) {
            if (olist.empty()) continue;
            vlist.clear();
            auto push_u = [&](int off, int dim) {
                for (auto &p : vlist) if (p.first == off) return;
                vlist.emplace_back(off, dim);
            };
            for (int oidx : olist) {
                const Obs &o = cur_obs[oidx];
                int i = o.kf, c = o.cam, k = ci[i];
                push_u(kf_pose_off(i), 6);
                if (!freeze_calib && cfg.enable_stereo_flex && (c == flex_cam || c == 2))
                    push_u(ch_r01_off(k), 6);
                if (!freeze_calib && c == 2)
                    push_u(C2R_OFF, 6);
                if (!freeze_calib && cfg.enable_focal)
                    push_u(c == 2 ? C2F_OFF : (ch_foc_off(k) + c), 1);
            }
            for (size_t a = 0; a < vlist.size(); a++)
                for (size_t b = 0; b <= a; b++)
                    mark_block(vlist[a].first, vlist[a].second, vlist[b].first, vlist[b].second);
        }

        // IMU factors
        for (int i = 0; i < N - 1; i++) {
            int k = ci[i];
            vector<pair<int, int>> vl = {
                {kf_pose_off(i), 6}, {kf_vel_off(i), 3},
                {kf_pose_off(i + 1), 6}, {kf_vel_off(i + 1), 3},
                {ch_bg_off(k), 3}, {ch_ba_off(k), 3}
            };
            if (!freeze_calib) {
                vl.emplace_back(G_OFF, 3);
                if (cfg.enable_gyro_mat) vl.emplace_back(MG_OFF, 9);
                if (cfg.enable_acc_cal) { vl.emplace_back(AR_OFF, 3); vl.emplace_back(SC_OFF, 6); }
                if (cfg.enable_time) vl.emplace_back(TM_OFF, 2);
            }
            for (size_t a = 0; a < vl.size(); a++)
                for (size_t b = 0; b <= a; b++)
                    mark_block(vl[a].first, vl[a].second, vl[b].first, vl[b].second);

            if (has_imu1) {
                vector<pair<int, int>> vl1 = {
                    {kf_pose_off(i), 6}, {kf_vel_off(i), 3},
                    {kf_pose_off(i + 1), 6}, {kf_vel_off(i + 1), 3},
                    {ch_bg1_off(k), 3}, {ch_ba1_off(k), 3}
                };
                if (!freeze_calib) {
                    vl1.emplace_back(G_OFF, 3);
                    if (cfg.enable_gyro_mat) vl1.emplace_back(MG1_OFF, 9);
                    if (cfg.enable_acc_cal) { vl1.emplace_back(AR1_OFF, 3); vl1.emplace_back(SC1_OFF, 6); }
                    if (cfg.enable_time) vl1.emplace_back(TM1_OFF, 2);
                }
                for (size_t a = 0; a < vl1.size(); a++)
                    for (size_t b = 0; b <= a; b++)
                        mark_block(vl1[a].first, vl1[a].second, vl1[b].first, vl1[b].second);
            }
        }

        // Chunk random walks & priors
        for (int k = 0; k < C; k++) {
            if (!freeze_calib && cfg.enable_stereo_flex) {
                mark_block(ch_r01_off(k), 3, ch_r01_off(k), 3);
                mark_block(ch_t01_off(k), 3, ch_t01_off(k), 3);
            }
            if (!freeze_calib && cfg.enable_focal && cfg.focal_eq_sig > 0.0) {
                mark_block(ch_foc_off(k), 2, ch_foc_off(k), 2);
            }
            if (k > 0) {
                mark_block(ch_bg_off(k), 3, ch_bg_off(k - 1), 3);
                mark_block(ch_ba_off(k), 3, ch_ba_off(k - 1), 3);
                if (k > 1 && cfg.bg_curv > 0.0) {
                    mark_block(ch_bg_off(k), 3, ch_bg_off(k - 2), 3);
                    if (has_imu1) mark_block(ch_bg1_off(k), 3, ch_bg1_off(k - 2), 3);
                }
                if (!freeze_calib && cfg.enable_thermal) {
                    mark_block(TH0_OFF, 6, ch_bg_off(k - 1), 3);
                    mark_block(TH0_OFF, 6, ch_bg_off(k), 3);
                    mark_block(TH0_OFF, 6, TH0_OFF, 6);
                }
                if (has_imu1) {
                    mark_block(ch_bg1_off(k), 3, ch_bg1_off(k - 1), 3);
                    mark_block(ch_ba1_off(k), 3, ch_ba1_off(k - 1), 3);
                    if (!freeze_calib && cfg.enable_thermal) {
                        mark_block(TH1_OFF, 6, ch_bg1_off(k - 1), 3);
                        mark_block(TH1_OFF, 6, ch_bg1_off(k), 3);
                        mark_block(TH1_OFF, 6, TH1_OFF, 6);
                    }
                }
                if (!freeze_calib && cfg.enable_stereo_flex) {
                    mark_block(ch_r01_off(k), 3, ch_r01_off(k - 1), 3);
                    mark_block(ch_t01_off(k), 3, ch_t01_off(k - 1), 3);
                }
                if (!freeze_calib && cfg.enable_focal) {
                    mark_block(ch_foc_off(k), 2, ch_foc_off(k - 1), 2);
                }
            }
        }
        if (!freeze_calib) {
            mark_block(G_OFF, 3, G_OFF, 3);
            if (has_cam2) {
                mark_block(C2R_OFF, 3, C2R_OFF, 3);
                mark_block(C2T_OFF, 3, C2T_OFF, 3);
                mark_block(C2F_OFF, 1, C2F_OFF, 1);
            }
        }
        mark_block(kf_pose_off(anchor_kf), 6, kf_pose_off(anchor_kf), 6);
        if (marg_prior.active) {
            vector<pair<int, int>> mlist;
            for (int a = 0; a < marg_prior.n_kf; a++) {
                mlist.emplace_back(kf_pose_off(marg_prior.kf_idx[a]), 6);
                mlist.emplace_back(kf_vel_off(marg_prior.kf_idx[a]), 3);
            }
            mlist.emplace_back(ch_bg_off(0), 3);
            mlist.emplace_back(ch_ba_off(0), 3);
            if (!freeze_calib) {
                mlist.emplace_back(ch_r01_off(0), 3);
                mlist.emplace_back(ch_t01_off(0), 3);
                mlist.emplace_back(ch_foc_off(0), 2);
                mlist.emplace_back(MG_OFF, 9);
                mlist.emplace_back(AR_OFF, 3);
                mlist.emplace_back(SC_OFF, 6);
                mlist.emplace_back(TM_OFF, 2);
            }
            for (size_t a = 0; a < mlist.size(); a++)
                for (size_t b = 0; b <= a; b++)
                    mark_block(mlist[a].first, mlist[a].second, mlist[b].first, mlist[b].second);
        }

        // Deduplicate block coordinates FIRST (in parallel), then expand unique blocks into CSC!
        int nt_p = max(1, cfg.threads);
        auto dedup_worker = [&](int tid) {
            int c0 = (DIM_RED * tid) / nt_p;
            int c1 = (DIM_RED * (tid + 1)) / nt_p;
            for (int c = c0; c < c1; c++) {
                auto &bv = blk_entries[c];
                if (bv.size() > 1) {
                    sort(bv.begin(), bv.end());
                    bv.erase(unique(bv.begin(), bv.end()), bv.end());
                }
            }
        };
        if (nt_p == 1) dedup_worker(0);
        else {
            vector<thread> pool;
            for (int t = 0; t < nt_p; t++) pool.emplace_back(dedup_worker, t);
            for (auto &th : pool) th.join();
        }

        vector<vector<int>> col_rows(DIM_RED);
        for (int d = 0; d < DIM_RED; d++) col_rows[d].push_back(d);
        if (uniq_blocks_out) uniq_blocks_out->clear();
        for (int c0 = 0; c0 < DIM_RED; c0++) {
            int prev_r0 = -1;
            for (uint64_t code : blk_entries[c0]) {
                int r0 = (int)(code >> 16);
                int nr = (int)((code >> 8) & 0xFF);
                int nc = (int)(code & 0xFF);
                if (uniq_blocks_out && nc <= 6 && r0 != prev_r0) {
                    uniq_blocks_out->emplace_back(r0, c0);
                    prev_r0 = r0;
                }
                if (r0 == c0) {
                    for (int j = 0; j < nc; j++) {
                        auto &v = col_rows[c0 + j];
                        for (int i = j; i < nr; i++) v.push_back(r0 + i);
                    }
                } else {
                    for (int j = 0; j < nc; j++) {
                        auto &v = col_rows[c0 + j];
                        for (int i = 0; i < nr; i++) v.push_back(r0 + i);
                    }
                }
            }
        }
        Eigen::SparseMatrix<double> M(DIM_RED, DIM_RED);
        vector<int> nnz_per_col(DIM_RED);
        auto sort_col_worker = [&](int tid) {
            int c0 = (DIM_RED * tid) / nt_p;
            int c1 = (DIM_RED * (tid + 1)) / nt_p;
            for (int c = c0; c < c1; c++) {
                auto &v = col_rows[c];
                sort(v.begin(), v.end());
                v.erase(unique(v.begin(), v.end()), v.end());
                nnz_per_col[c] = (int)v.size();
            }
        };
        if (nt_p == 1) sort_col_worker(0);
        else {
            vector<thread> pool;
            for (int t = 0; t < nt_p; t++) pool.emplace_back(sort_col_worker, t);
            for (auto &th : pool) th.join();
        }
        M.reserve(nnz_per_col);
        for (int c = 0; c < DIM_RED; c++)
            for (int r : col_rows[c])
                M.insert(r, c) = 0.0;
        M.makeCompressed();
        return M;
    };

    // Helper: precompute 9x9 Forster IMU whitening matrices once per pass (eliminates 10,000 LLT inversions/eval!)
    auto build_imu_weights = [&](const vector<Preint> &preints, double sg, double sa) -> vector<M9> {
        vector<M9> Ws(preints.size(), M9::Zero());
        for (size_t i = 0; i < preints.size(); i++) {
            const Preint &z = preints[i];
            double dt = z.dt;
            if (dt <= 1e-6) continue;
            if (cfg.diag_imu_cov) {
                Ws[i].block<3, 3>(0, 0) = M3::Identity() / (sg * sqrt(dt));
                Ws[i].block<3, 3>(3, 3) = M3::Identity() / (sa * sqrt(dt));
                Ws[i].block<3, 3>(6, 6) = M3::Identity() / (sa * dt * sqrt(dt / 3.0));
            } else {
                M9 Sig = (sg * sg) * z.cov_g + (sa * sa) * z.cov_a;
                Sig = 0.5 * (Sig + Sig.transpose());
                Sig.diagonal().array() += 1e-18;
                Eigen::LLT<M9> llt(Sig);
                if (llt.info() == Eigen::Success) {
                    Ws[i] = llt.matrixL().solve(M9::Identity());
                } else {
                    Ws[i].block<3, 3>(0, 0) = M3::Identity() / (sg * sqrt(dt));
                    Ws[i].block<3, 3>(3, 3) = M3::Identity() / (sa * sqrt(dt));
                    Ws[i].block<3, 3>(6, 6) = M3::Identity() / (sa * dt * sqrt(dt / 3.0));
                }
            }
        }
        return Ws;
    };

    // Helper: evaluate total cost & optionally fill FastCSC values directly (zero heap allocs, O(1) block scatter!)
    int last_imu_acc_dw = 0, last_imu_gyr_dw = 0;
    double last_imu0_cost = 0.0, last_imu1_cost = 0.0;
    double last_imu0_g = 0.0, last_imu0_a = 0.0, last_imu1_g = 0.0, last_imu1_a = 0.0;
    double last_pri_bias = 0.0, last_pri_extr = 0.0, last_pri_foc = 0.0, last_pri_gl = 0.0;
    // Work-balanced landmark split for the thread pools: equal-count slices left one thread with
    // most of the work (early landmarks have the long tracks). Deterministic for a given thread count.
    // quad=true adds the Schur-complement cost, which grows with the square of the track's keyframes.
    auto lm_split = [&](const vector<Obs> &cur_obs, const vector<vector<int>> &lm_obs, int nt, bool quad) {
        int n_lm = (int)lm_obs.size();
        vector<double> cum(n_lm + 1, 0.0);
        for (int j = 0; j < n_lm; j++) {
            const auto &ol = lm_obs[j];
            double w = 1.0 + LM_SPLIT_OBS_W * (double)ol.size();
            if (quad) {
                int d = 0, prev = -1;
                for (int oidx : ol) { int kf = cur_obs[oidx].kf; d += (kf != prev); prev = kf; }
                w += 0.5 * d * (d + 1);
            }
            cum[j + 1] = cum[j] + w;
        }
        vector<int> b(nt + 1, n_lm);
        b[0] = 0;
        for (int t = 1; t < nt; t++)
            b[t] = (int)(lower_bound(cum.begin(), cum.end(), cum[n_lm] * t / nt) - cum.begin());
        return b;
    };

    auto evaluate_and_linearize = [&](
        const State &S,
        const vector<Obs> &cur_obs,
        const vector<vector<int>> &lm_obs,
        const vector<Preint> &preints,
        const vector<Preint> &preints1,
        const vector<M9> &imu_W,
        const vector<M9> &imu1_W,
        int loss_mode, double loss_scale,
        bool freeze_calib, double lm_lambda,
        bool build_system,
        const FastCSC *csc,
        double *S_vals_out,
        Eigen::VectorXd *rhs_out,
        PassWorkspace *ws,
        double &vis_cost_out, double &imu_cost_out, double &pri_cost_out,
        int imu_end_kf = -1, int ch_rw_end = -1) -> double {

        vis_cost_out = 0.0;
        imu_cost_out = 0.0;
        pri_cost_out = 0.0;

        int n_lm = (int)lm_obs.size();
        int nthreads = (build_system && ws) ? ws->nthreads : max(1, cfg.threads);

        // Precompute per-(kf, cam) world-to-camera transforms ONCE per eval (~0.2ms vs 4 matmuls x 3M obs!)
        const M3 RB0_T = RB0.transpose();
        const M3 Rf2_T = S.R_f2.transpose();
        vector<M3> local_R_cw, local_RBc_T;
        vector<V3> local_p_cam_w;
        M3 *R_iT_p = nullptr, *R01_T_p = nullptr, *R_cw_p = nullptr, *RBc_T_p = nullptr;
        V3 *p_cam_w_p = nullptr;
        if (ws) {
            R_iT_p = ws->R_iT.data();
            R01_T_p = ws->R01_T.data();
            R_cw_p = ws->R_cw.data();
            p_cam_w_p = ws->p_cam_w.data();
            RBc_T_p = ws->RBc_T.data();
        } else {
            local_R_cw.resize(3 * N);
            local_p_cam_w.resize(3 * N);
            R_cw_p = local_R_cw.data();
            p_cam_w_p = local_p_cam_w.data();
        }
        if (R01_T_p) {
            for (int k = 0; k < C; k++) R01_T_p[k] = S.R01[k].transpose();
        }
        for (int i = 0; i < N; i++) {
            int k = ci[i];
            M3 RiT = S.R[i].transpose();
            if (R_iT_p) R_iT_p[i] = RiT;
            M3 RB_flex = RB0 * S.R01[k];
            V3 tB_flex = tB0 + RB0 * S.t01[k];
            // rigid_cam
            int idx_r = 3 * i + rigid_cam;
            R_cw_p[idx_r].noalias() = RB0_T * RiT;
            p_cam_w_p[idx_r].noalias() = S.p[i] + S.R[i] * tB0;
            if (RBc_T_p) RBc_T_p[idx_r] = RB0_T;
            // flex_cam
            int idx_f = 3 * i + flex_cam;
            M3 RBf_T = RB_flex.transpose();
            R_cw_p[idx_f].noalias() = RBf_T * RiT;
            p_cam_w_p[idx_f].noalias() = S.p[i] + S.R[i] * tB_flex;
            if (RBc_T_p) RBc_T_p[idx_f] = RBf_T;
            if (has_cam2) {
                int idx_2 = 3 * i + 2;
                M3 RB2_T;
                RB2_T.noalias() = Rf2_T * RBf_T;
                V3 tB_2 = tB_flex + RB_flex * S.t_f2;
                R_cw_p[idx_2].noalias() = RB2_T * RiT;
                p_cam_w_p[idx_2].noalias() = S.p[i] + S.R[i] * tB_2;
                if (RBc_T_p) RBc_T_p[idx_2] = RB2_T;
            }
        }

        const vector<int> lm_bounds = lm_split(cur_obs, lm_obs, nthreads, build_system);
        vector<double> t_vis_cost(nthreads, 0.0);

        auto vis_worker = [&](int tid) {
            int j0 = lm_bounds[tid];
            int j1 = lm_bounds[tid + 1];
            double local_cost = 0.0;
            double *vals = nullptr;
            double *rhs_t = nullptr;
            vector<HlxEntry> *hlx_out_t = nullptr;
            if (build_system) {
                vals = ws->t_vals[tid].data();
                memset(vals, 0, sizeof(double) * csc->nnz);
                ws->t_rhs[tid].setZero();
                rhs_t = ws->t_rhs[tid].data();
                hlx_out_t = &ws->t_hlx[tid];
                hlx_out_t->clear();
            }

            vector<HlxEntry> hlx_local;
            hlx_local.reserve(32);
            const double z0 = (cam_model == 1) ? 0.02 : 0.05;
            const double z1 = (cam_model == 1) ? 0.10 : 0.20;
            const double dz_c = z1 - z0;

            for (int j = j0; j < j1; j++) {
                const auto &olist = lm_obs[j];
                if (olist.empty()) {
                    if (build_system) {
                        ws->lm_hlx_beg[j] = ws->lm_hlx_end[j] = 0;
                        ws->lm_hlx_tid[j] = tid;
                    }
                    continue;
                }

                if (!build_system) {
                    const V3 &Xj = S.X[j];
                    for (int oidx : olist) {
                        const Obs &o = cur_obs[oidx];
                        int i = o.kf, c = o.cam, k = ci[i];
                        int ic = 3 * i + c;
                        V3 pc = R_cw_p[ic] * (Xj - p_cam_w_p[ic]);
                        double z = pc.z();
                        double f = (c == 2) ? S.foc2 : S.foc[k][c];
                        double fy = f * aspect[c];
                        bool behind = (z < z1);
                        double z_eff = z, zn = 0.0;
                        if (behind) {
                            double t = max((z - z1) / dz_c, -40.0);
                            z_eff = z0 + dz_c * exp(t);
                            double u_z = z1 - z;
                            zn = (u_z * u_z) / (z1 * (dz_c + u_z));
                        }
                        double xn = 0.0, yn = 0.0;
                        project_norm_cam(cam_model, cam_dist[c], pc.x(), pc.y(), z_eff, xn, yn, nullptr);
                        double rx = f * xn + K_fac[c][2] - o.u;
                        double ry = fy * yn + K_fac[c][3] - o.v;
                        double rz = f * zn;
                        double e2 = behind ? (rx * rx + ry * ry + rz * rz) : (rx * rx + ry * ry);
                        double rho, rw;
                        robust_rho_w(e2, loss_mode, loss_scale, rho, rw);
                        local_cost += o.w * rho;
                    }
                    continue;
                }

                M3 Hll = M3::Zero();
                V3 gl = V3::Zero();
                hlx_local.clear();
                auto get_var_idx = [&](int off, int dim) -> int {
                    int n = (int)hlx_local.size();
                    for (int q = 0; q < n; q++)
                        if (hlx_local[q].off == off) return q;
                    hlx_local.push_back({off, dim, Eigen::Matrix<double, 3, 6>::Zero()});
                    return n;
                };

                const V3 &Xj = S.X[j];
                for (int oidx : olist) {
                    const Obs &o = cur_obs[oidx];
                    int i = o.kf, c = o.cam, k = ci[i];
                    int ic = 3 * i + c;
                    V3 pb = R_iT_p[i] * (Xj - S.p[i]);
                    V3 pc = R_cw_p[ic] * (Xj - p_cam_w_p[ic]);
                    double z = pc.z();
                    double f = (c == 2) ? S.foc2 : S.foc[k][c];
                    double fy = f * aspect[c];
                    bool behind = (z < z1);
                    double z_eff = z, dz_eff = 1.0, zn = 0.0, dzn_dz = 0.0;
                    if (behind) {
                        double t = max((z - z1) / dz_c, -40.0);
                        double et = exp(t);
                        z_eff = z0 + dz_c * et;
                        dz_eff = et;
                        double u_z = z1 - z;
                        double denom = dz_c + u_z;
                        zn = (u_z * u_z) / (z1 * denom);
                        dzn_dz = -(u_z * (2.0 * dz_c + u_z)) / (z1 * denom * denom);
                    }
                    double xn = 0.0, yn = 0.0;
                    M23 J_duv_pc;
                    project_norm_cam(cam_model, cam_dist[c], pc.x(), pc.y(), z_eff,
                                     xn, yn, &J_duv_pc);
                    V3 r3(f * xn + K_fac[c][2] - o.u, fy * yn + K_fac[c][3] - o.v, f * zn);
                    double e2 = behind ? r3.squaredNorm() : r3.head<2>().squaredNorm();
                    double rho, rw;
                    robust_rho_w(e2, loss_mode, loss_scale, rho, rw);
                    double w = o.w * rw;
                    local_cost += o.w * rho;

                    const M3 &RBcT = RBc_T_p[ic];
                    bool do_flex = (!freeze_calib && cfg.enable_stereo_flex && (c == flex_cam || c == 2));
                    bool do_c2   = (!freeze_calib && c == 2);
                    bool do_foc  = (!freeze_calib && cfg.enable_focal);
                    V3 p_flex;
                    if (do_flex) {
                        V3 p0 = RB0_T * (pb - tB0);
                        p_flex = R01_T_p[k] * (p0 - S.t01[k]);
                    }
                    if (!behind) {
                        V2 r = r3.head<2>();
                        M23 Dpc;
                        Dpc.row(0) = f * J_duv_pc.row(0);
                        Dpc.row(1) = fy * J_duv_pc.row(1);
                        M23 Jb; Jb.noalias() = Dpc * RBcT;
                        M23 Jl; Jl.noalias() = Jb * R_iT_p[i];

                        Hll.noalias() += w * (Jl.transpose() * Jl);
                        gl.noalias()  += w * (Jl.transpose() * r);

                        M26 Jpose;
                        Jpose.leftCols<3>().noalias() = Jb * skew(pb);
                        Jpose.rightCols<3>().noalias() = -Jl;

                        int ip = get_var_idx(kf_pose_off(i), 6);
                        hlx_local[ip].M.noalias() += w * (Jl.transpose() * Jpose);
                        Eigen::Map<V6>(rhs_t + kf_pose_off(i)).noalias() -= w * (Jpose.transpose() * r);
                        Eigen::Matrix<double, 6, 6> Hpp;
                        Hpp.noalias() = w * (Jpose.transpose() * Jpose);
                        csc->add_sym_block(vals, kf_pose_off(i), kf_pose_off(i), Hpp);

                        M26 Jext;
                        if (do_flex) {
                            M23 Dpf = (c == 2) ? (Dpc * Rf2_T).eval() : Dpc;
                            Jext.leftCols<3>().noalias() = Dpf * skew(p_flex);
                            Jext.rightCols<3>().noalias() = -Dpf * R01_T_p[k];
                            int ie = get_var_idx(ch_r01_off(k), 6);
                            hlx_local[ie].M.noalias() += w * (Jl.transpose() * Jext);
                            Eigen::Map<V6>(rhs_t + ch_r01_off(k)).noalias() -= w * (Jext.transpose() * r);
                            Eigen::Matrix<double, 6, 6> Hee; Hee.noalias() = w * (Jext.transpose() * Jext);
                            csc->add_sym_block(vals, ch_r01_off(k), ch_r01_off(k), Hee);
                            Eigen::Matrix<double, 6, 6> Hep; Hep.noalias() = w * (Jext.transpose() * Jpose);
                            csc->add_sym_block(vals, ch_r01_off(k), kf_pose_off(i), Hep);
                        }

                        M26 Jc2;
                        if (do_c2) {
                            Jc2.leftCols<3>().noalias() = Dpc * skew(pc);
                            Jc2.rightCols<3>().noalias() = -Dpc * Rf2_T;
                            int ic2 = get_var_idx(C2R_OFF, 6);
                            hlx_local[ic2].M.noalias() += w * (Jl.transpose() * Jc2);
                            Eigen::Map<V6>(rhs_t + C2R_OFF).noalias() -= w * (Jc2.transpose() * r);
                            Eigen::Matrix<double, 6, 6> Hcc; Hcc.noalias() = w * (Jc2.transpose() * Jc2);
                            csc->add_sym_block(vals, C2R_OFF, C2R_OFF, Hcc);
                            Eigen::Matrix<double, 6, 6> Hcp; Hcp.noalias() = w * (Jc2.transpose() * Jpose);
                            csc->add_sym_block(vals, C2R_OFF, kf_pose_off(i), Hcp);
                            if (do_flex) {
                                Eigen::Matrix<double, 6, 6> Hce; Hce.noalias() = w * (Jc2.transpose() * Jext);
                                csc->add_sym_block(vals, C2R_OFF, ch_r01_off(k), Hce);
                            }
                        }

                        if (do_foc) {
                            V2 Jf(xn, aspect[c] * yn);
                            int f_off = (c == 2) ? C2F_OFF : (ch_foc_off(k) + c);
                            int ifoc = get_var_idx(f_off, 1);
                            hlx_local[ifoc].M.col(0).noalias() += w * (Jl.transpose() * Jf);
                            rhs_t[f_off] -= w * Jf.dot(r);
                            csc->add_entry(vals, f_off, f_off, w * Jf.squaredNorm());
                            Eigen::Matrix<double, 1, 6> Hfp; Hfp.noalias() = w * (Jf.transpose() * Jpose);
                            csc->add_sym_block(vals, f_off, kf_pose_off(i), Hfp);
                            if (do_flex) {
                                Eigen::Matrix<double, 1, 6> Hfe; Hfe.noalias() = w * (Jf.transpose() * Jext);
                                csc->add_sym_block(vals, f_off, ch_r01_off(k), Hfe);
                            }
                            if (do_c2) {
                                Eigen::Matrix<double, 1, 6> Hfc; Hfc.noalias() = w * (Jf.transpose() * Jc2);
                                csc->add_sym_block(vals, f_off, C2R_OFF, Hfc);
                            }
                        }
                    } else {
                        // C1-smooth positive-depth & cheirality barrier for z < z1
                        M3 Dpc3 = M3::Zero();
                        Dpc3.row(0) = f * J_duv_pc.row(0);
                        Dpc3(0, 2) *= dz_eff;
                        Dpc3.row(1) = fy * J_duv_pc.row(1);
                        Dpc3(1, 2) *= dz_eff;
                        Dpc3(2, 2) = f * dzn_dz;
                        M3 Jb3; Jb3.noalias() = Dpc3 * RBcT;
                        M3 Jl3; Jl3.noalias() = Jb3 * R_iT_p[i];

                        Hll.noalias() += w * (Jl3.transpose() * Jl3);
                        gl.noalias()  += w * (Jl3.transpose() * r3);

                        Eigen::Matrix<double, 3, 6> Jpose3;
                        Jpose3.leftCols<3>().noalias() = Jb3 * skew(pb);
                        Jpose3.rightCols<3>().noalias() = -Jl3;

                        int ip = get_var_idx(kf_pose_off(i), 6);
                        hlx_local[ip].M.noalias() += w * (Jl3.transpose() * Jpose3);
                        Eigen::Map<V6>(rhs_t + kf_pose_off(i)).noalias() -= w * (Jpose3.transpose() * r3);
                        Eigen::Matrix<double, 6, 6> Hpp; Hpp.noalias() = w * (Jpose3.transpose() * Jpose3);
                        csc->add_sym_block(vals, kf_pose_off(i), kf_pose_off(i), Hpp);

                        Eigen::Matrix<double, 3, 6> Jext3;
                        if (do_flex) {
                            M3 Dpf3 = (c == 2) ? (Dpc3 * Rf2_T).eval() : Dpc3;
                            Jext3.leftCols<3>().noalias() = Dpf3 * skew(p_flex);
                            Jext3.rightCols<3>().noalias() = -Dpf3 * R01_T_p[k];
                            int ie = get_var_idx(ch_r01_off(k), 6);
                            hlx_local[ie].M.noalias() += w * (Jl3.transpose() * Jext3);
                            Eigen::Map<V6>(rhs_t + ch_r01_off(k)).noalias() -= w * (Jext3.transpose() * r3);
                            Eigen::Matrix<double, 6, 6> Hee; Hee.noalias() = w * (Jext3.transpose() * Jext3);
                            csc->add_sym_block(vals, ch_r01_off(k), ch_r01_off(k), Hee);
                            Eigen::Matrix<double, 6, 6> Hep; Hep.noalias() = w * (Jext3.transpose() * Jpose3);
                            csc->add_sym_block(vals, ch_r01_off(k), kf_pose_off(i), Hep);
                        }

                        Eigen::Matrix<double, 3, 6> Jc2_3;
                        if (do_c2) {
                            Jc2_3.leftCols<3>().noalias() = Dpc3 * skew(pc);
                            Jc2_3.rightCols<3>().noalias() = -Dpc3 * Rf2_T;
                            int ic2 = get_var_idx(C2R_OFF, 6);
                            hlx_local[ic2].M.noalias() += w * (Jl3.transpose() * Jc2_3);
                            Eigen::Map<V6>(rhs_t + C2R_OFF).noalias() -= w * (Jc2_3.transpose() * r3);
                            Eigen::Matrix<double, 6, 6> Hcc; Hcc.noalias() = w * (Jc2_3.transpose() * Jc2_3);
                            csc->add_sym_block(vals, C2R_OFF, C2R_OFF, Hcc);
                            Eigen::Matrix<double, 6, 6> Hcp; Hcp.noalias() = w * (Jc2_3.transpose() * Jpose3);
                            csc->add_sym_block(vals, C2R_OFF, kf_pose_off(i), Hcp);
                            if (do_flex) {
                                Eigen::Matrix<double, 6, 6> Hce; Hce.noalias() = w * (Jc2_3.transpose() * Jext3);
                                csc->add_sym_block(vals, C2R_OFF, ch_r01_off(k), Hce);
                            }
                        }

                        if (do_foc) {
                            V3 Jf3(xn, aspect[c] * yn, zn);
                            int f_off = (c == 2) ? C2F_OFF : (ch_foc_off(k) + c);
                            int ifoc = get_var_idx(f_off, 1);
                            hlx_local[ifoc].M.col(0).noalias() += w * (Jl3.transpose() * Jf3);
                            rhs_t[f_off] -= w * Jf3.dot(r3);
                            csc->add_entry(vals, f_off, f_off, w * Jf3.squaredNorm());
                            Eigen::Matrix<double, 1, 6> Hfp; Hfp.noalias() = w * (Jf3.transpose() * Jpose3);
                            csc->add_sym_block(vals, f_off, kf_pose_off(i), Hfp);
                            if (do_flex) {
                                Eigen::Matrix<double, 1, 6> Hfe; Hfe.noalias() = w * (Jf3.transpose() * Jext3);
                                csc->add_sym_block(vals, f_off, ch_r01_off(k), Hfe);
                            }
                            if (do_c2) {
                                Eigen::Matrix<double, 1, 6> Hfc; Hfc.noalias() = w * (Jf3.transpose() * Jc2_3);
                                csc->add_sym_block(vals, f_off, C2R_OFF, Hfc);
                            }
                        }
                    }
                }

                for (int q = 0; q < 3; q++)
                    Hll(q, q) += lm_lambda * max(Hll(q, q), 1e-10) + 1e-14;
                Eigen::LDLT<M3> ldlt(Hll);
                if (ldlt.info() != Eigen::Success || ldlt.vectorD().minCoeff() <= 1e-16) {
                    ws->lm_hlx_beg[j] = ws->lm_hlx_end[j] = 0;
                    ws->lm_hlx_tid[j] = tid;
                    continue;
                }
                M3 Hll_inv = ldlt.solve(M3::Identity());
                ws->Hll_inv[j] = Hll_inv;
                ws->gl[j] = gl;

                int nv = (int)hlx_local.size();
                int beg_idx = (int)hlx_out_t->size();
                hlx_out_t->insert(hlx_out_t->end(), hlx_local.begin(), hlx_local.end());
                ws->lm_hlx_beg[j] = beg_idx;
                ws->lm_hlx_end[j] = beg_idx + nv;
                ws->lm_hlx_tid[j] = tid;

                V3 Hll_inv_gl = Hll_inv * gl;
                for (int a = 0; a < nv; a++) {
                    const int oa = hlx_local[a].off;
                    const int da = hlx_local[a].dim;
                    if (da == 6) {
                        const auto &Ha = hlx_local[a].M;
                        Eigen::Map<V6>(rhs_t + oa).noalias() += Ha.transpose() * Hll_inv_gl;
                        Eigen::Matrix<double, 3, 6> Ma;
                        Ma.noalias() = Hll_inv * Ha;
                        for (int b = 0; b <= a; b++) {
                            const int ob = hlx_local[b].off;
                            const int db = hlx_local[b].dim;
                            if (db == 6) {
                                Eigen::Matrix<double, 6, 6> B;
                                B.noalias() = -(Ma.transpose() * hlx_local[b].M);
                                csc->add_sym_block(vals, oa, ob, B);
                            } else {
                                Eigen::Matrix<double, 6, 1> B;
                                B.noalias() = -(Ma.transpose() * hlx_local[b].M.col(0));
                                csc->add_sym_block(vals, oa, ob, B);
                            }
                        }
                    } else {
                        V3 Ha1 = hlx_local[a].M.col(0);
                        rhs_t[oa] += Ha1.dot(Hll_inv_gl);
                        V3 Ma1 = Hll_inv * Ha1;
                        for (int b = 0; b <= a; b++) {
                            const int ob = hlx_local[b].off;
                            const int db = hlx_local[b].dim;
                            if (db == 6) {
                                Eigen::Matrix<double, 1, 6> B;
                                B.noalias() = -(Ma1.transpose() * hlx_local[b].M);
                                csc->add_sym_block(vals, oa, ob, B);
                            } else {
                                double v = -Ma1.dot(hlx_local[b].M.col(0));
                                int r = max(oa, ob), c_ = min(oa, ob);
                                csc->add_entry(vals, r, c_, v);
                            }
                        }
                    }
                }
            }
            t_vis_cost[tid] = local_cost;
        };

        if (nthreads == 1) {
            vis_worker(0);
        } else {
            vector<thread> pool;
            for (int t = 0; t < nthreads; t++) pool.emplace_back(vis_worker, t);
            for (auto &th : pool) th.join();
        }
        for (double c_ : t_vis_cost) vis_cost_out += c_;

        Eigen::VectorXd rhs;
        if (build_system) {
            if (nthreads == 1) {
                memcpy(S_vals_out, ws->t_vals[0].data(), sizeof(double) * csc->nnz);
                rhs = ws->t_rhs[0];
            } else {
                // Parallel reduction of thread-local CSC value buffers
                int red_threads = min(nthreads, 8);
                auto red_worker = [&](int rt) {
                    int q0 = (int)(((int64_t)csc->nnz * rt) / red_threads);
                    int q1 = (int)(((int64_t)csc->nnz * (rt + 1)) / red_threads);
                    const double *src0 = ws->t_vals[0].data();
                    for (int q = q0; q < q1; q++) S_vals_out[q] = src0[q];
                    for (int t = 1; t < nthreads; t++) {
                        const double *src = ws->t_vals[t].data();
                        for (int q = q0; q < q1; q++) S_vals_out[q] += src[q];
                    }
                };
                vector<thread> rpool;
                for (int rt = 0; rt < red_threads; rt++) rpool.emplace_back(red_worker, rt);
                for (auto &th : rpool) th.join();
                rhs = ws->t_rhs[0];
                for (int t = 1; t < nthreads; t++) rhs += ws->t_rhs[t];
            }
        }

        // IMU factors (split robust loss on gyro rR vs accel [rv, rp] for moving-platform resilience)
        int imu_acc_dw_cnt = 0, imu_gyr_dw_cnt = 0;
        double cur_ig0 = 0.0, cur_ia0 = 0.0, cur_ig1 = 0.0, cur_ia1 = 0.0;
        auto eval_imu_robust = [&](const V9 &r, double &w_g, double &w_a, bool is_imu1, bool force_cauchy = false) {
            double e2_g = r.head<3>().squaredNorm();
            double e2_a = r.tail<6>().squaredNorm();
            double rho_g = 0.5 * e2_g;
            double rho_a = 0.5 * e2_a;
            w_g = 1.0;
            w_a = 1.0;
            if (cfg.imu_gyr_huber > 0.0) {
                double dg = (loss_mode == 0) ? (2.0 * cfg.imu_gyr_huber) : cfg.imu_gyr_huber;
                robust_rho_w(e2_g, 0, dg, rho_g, w_g);
                if (w_g < 0.999) imu_gyr_dw_cnt++;
            }
            if (cfg.imu_acc_huber > 0.0) {
                int amode = ((loss_mode == 1 && cfg.imu_cauchy) || force_cauchy) ? 1 : 0;
                double da = (loss_mode == 0 && !force_cauchy) ? (2.0 * cfg.imu_acc_huber) : cfg.imu_acc_huber;
                robust_rho_w(e2_a, amode, da, rho_a, w_a);
                if (w_a < 0.999) imu_acc_dw_cnt++;
            }
            if (is_imu1) { cur_ig1 += rho_g; cur_ia1 += rho_a; }
            else { cur_ig0 += rho_g; cur_ia0 += rho_a; }
            imu_cost_out += rho_g + rho_a;
        };
        auto scale_imu_system = [&](V9 &r, vector<Eigen::MatrixXd> &Js, double w_g, double w_a) {
            if (w_g != 1.0) {
                double sg = sqrt(w_g);
                r.head<3>() *= sg;
                for (auto &J : Js) J.topRows<3>() *= sg;
            }
            if (w_a != 1.0) {
                double sa = sqrt(w_a);
                r.tail<6>() *= sa;
                for (auto &J : Js) J.bottomRows<6>() *= sa;
            }
        };

        const int imu_limit = (imu_end_kf >= 0) ? min(N - 1, imu_end_kf) : (N - 1);
        for (int i = 0; i < imu_limit; i++) {
            const Preint &z = preints[i];
            int k = ci[i];
            double dt = z.dt;
            if (dt <= 1e-6) continue;

            V3 dbg = S.bg[k] - z.bg0;
            V3 dba = S.ba[k] - z.ba0;
            Eigen::Matrix<double, 9, 1> dmg = S.mg - z.mg0;
            V3 dar = S.ar - z.ar0;
            V6 dsc = S.sc - z.sc0;
            V2 dtm = S.tm - z.tm0;

            V3 dphi = z.J_R_bg * dbg + z.J_R_mg * dmg + z.J_R_tm * dtm;
            M3 dR_hat = z.dR * expSO3(dphi);
            V3 dv_hat = z.dv + z.J_v_bg * dbg + z.J_v_ba * dba + z.J_v_mg * dmg
                      + z.J_v_ar * dar + z.J_v_sc * dsc + z.J_v_tm * dtm;
            V3 dp_hat = z.dp + z.J_p_bg * dbg + z.J_p_ba * dba + z.J_p_mg * dmg
                      + z.J_p_ar * dar + z.J_p_sc * dsc + z.J_p_tm * dtm;

            M3 RiT = S.R[i].transpose();
            M3 E_R = dR_hat.transpose() * RiT * S.R[i + 1];
            V3 rR = logSO3(E_R);
            V3 dv_w = S.v[i + 1] - S.v[i] - S.g * dt;
            V3 dp_w = S.p[i + 1] - S.p[i] - S.v[i] * dt - 0.5 * S.g * (dt * dt);
            V3 rv = RiT * dv_w - dv_hat;
            V3 rp = RiT * dp_w - dp_hat;

            // v5.2 Newtonian Moving-Cabin: keep IMU at full 1.0x weight (Newton's 2nd Law holds
            // inside a moving tram/train; only static cabin visual observations are decoupled above).
            const M9 &W = imu_W[i];

            V9 r_raw;
            r_raw.segment<3>(0) = rR;
            r_raw.segment<3>(3) = rv;
            r_raw.segment<3>(6) = rp;
            V9 r = W * r_raw;
            double w_g = 1.0, w_a = 1.0;
            eval_imu_robust(r, w_g, w_a, false, false);

            if (!build_system) continue;

            M3 JrI = JrInvSO3(rR);
            M3 E_RT = E_R.transpose();
            Eigen::Matrix<double, 9, 6> J_xi = Eigen::Matrix<double, 9, 6>::Zero();
            J_xi.block<3, 3>(0, 0) = -JrI * S.R[i + 1].transpose() * S.R[i];
            J_xi.block<3, 3>(3, 0) = skew(RiT * dv_w);
            J_xi.block<3, 3>(6, 0) = skew(RiT * dp_w);
            J_xi.block<3, 3>(6, 3) = -RiT;

            Eigen::Matrix<double, 9, 3> J_vi = Eigen::Matrix<double, 9, 3>::Zero();
            J_vi.block<3, 3>(3, 0) = -RiT;
            J_vi.block<3, 3>(6, 0) = -RiT * dt;

            Eigen::Matrix<double, 9, 6> J_xj = Eigen::Matrix<double, 9, 6>::Zero();
            J_xj.block<3, 3>(0, 0) = JrI;
            J_xj.block<3, 3>(6, 3) = RiT;

            Eigen::Matrix<double, 9, 3> J_vj = Eigen::Matrix<double, 9, 3>::Zero();
            J_vj.block<3, 3>(3, 0) = RiT;

            Eigen::Matrix<double, 9, 3> J_bg = Eigen::Matrix<double, 9, 3>::Zero();
            J_bg.block<3, 3>(0, 0) = -JrI * E_RT * z.J_R_bg;
            J_bg.block<3, 3>(3, 0) = -z.J_v_bg;
            J_bg.block<3, 3>(6, 0) = -z.J_p_bg;

            Eigen::Matrix<double, 9, 3> J_ba = Eigen::Matrix<double, 9, 3>::Zero();
            J_ba.block<3, 3>(3, 0) = -z.J_v_ba;
            J_ba.block<3, 3>(6, 0) = -z.J_p_ba;

            vector<VarSlice> vars = {
                {kf_pose_off(i), 6}, {kf_vel_off(i), 3},
                {kf_pose_off(i + 1), 6}, {kf_vel_off(i + 1), 3},
                {ch_bg_off(k), 3}, {ch_ba_off(k), 3}
            };
            vector<Eigen::MatrixXd> Js = {J_xi, J_vi, J_xj, J_vj, J_bg, J_ba};

            if (!freeze_calib) {
                // Gravity is fixed to [0, 0, -9.8065] (4-DOF VI-BA gauge: roll/pitch fixed globally by gravity)
                if (cfg.enable_gyro_mat) {
                    Eigen::Matrix<double, 9, 9> J_mg = Eigen::Matrix<double, 9, 9>::Zero();
                    J_mg.block<3, 9>(0, 0) = -JrI * E_RT * z.J_R_mg;
                    J_mg.block<3, 9>(3, 0) = -z.J_v_mg;
                    J_mg.block<3, 9>(6, 0) = -z.J_p_mg;
                    vars.push_back({MG_OFF, 9});
                    Js.push_back(J_mg);
                }
                if (cfg.enable_acc_cal) {
                    Eigen::Matrix<double, 9, 3> J_ar = Eigen::Matrix<double, 9, 3>::Zero();
                    J_ar.block<3, 3>(3, 0) = -z.J_v_ar;
                    J_ar.block<3, 3>(6, 0) = -z.J_p_ar;
                    vars.push_back({AR_OFF, 3});
                    Js.push_back(J_ar);

                    Eigen::Matrix<double, 9, 6> J_sc = Eigen::Matrix<double, 9, 6>::Zero();
                    J_sc.block<3, 6>(3, 0) = -z.J_v_sc;
                    J_sc.block<3, 6>(6, 0) = -z.J_p_sc;
                    vars.push_back({SC_OFF, 6});
                    Js.push_back(J_sc);
                }
                if (cfg.enable_time) {
                    Eigen::Matrix<double, 9, 2> J_tm = Eigen::Matrix<double, 9, 2>::Zero();
                    J_tm.block<3, 2>(0, 0) = -JrI * E_RT * z.J_R_tm;
                    J_tm.block<3, 2>(3, 0) = -z.J_v_tm;
                    J_tm.block<3, 2>(6, 0) = -z.J_p_tm;
                    vars.push_back({TM_OFF, 2});
                    Js.push_back(J_tm);
                }
            }
            for (auto &J : Js) J = W * J;
            scale_imu_system(r, Js, w_g, w_a);
            add_factor_fast(*csc, S_vals_out, rhs, vars, Js, r);
        }

        // Secondary IMU (imu-left) factors with exact rigid-body lever-arm kinematics:
        //   R_L = R_B * R_BL_fac,  p_L = p_B + R_B * t_BL,  v_L = v_B + R_B * (omega_B x t_BL)
        //   (Residual inter-IMU misalignment is cleanly absorbed by mg1 skew + ar1, zero gauge overlap!)
        double imu0_c_local = imu_cost_out;
        if (has_imu1 && (int)preints1.size() == N - 1) {
            M3 RBLT = R_BL_fac.transpose();
            const int imu_limit = (imu_end_kf >= 0) ? min(N - 1, imu_end_kf) : (N - 1);
        for (int i = 0; i < imu_limit; i++) {
                const Preint &z = preints1[i];
                int k = ci[i];
                double dt = z.dt;
                if (dt <= 1e-6) continue;

                V3 dbg = S.bg1[k] - z.bg0;
                V3 dba = S.ba1[k] - z.ba0;
                Eigen::Matrix<double, 9, 1> dmg = S.mg1 - z.mg0;
                V3 dar = S.ar1 - z.ar0;
                V6 dsc = S.sc1 - z.sc0;
                V2 dtm = S.tm1 - z.tm0;

                V3 dphi = z.J_R_bg * dbg + z.J_R_mg * dmg + z.J_R_tm * dtm;
                M3 dR_hat = z.dR * expSO3(dphi);
                V3 dv_hat = z.dv + z.J_v_bg * dbg + z.J_v_ba * dba + z.J_v_mg * dmg
                          + z.J_v_ar * dar + z.J_v_sc * dsc + z.J_v_tm * dtm;
                V3 dp_hat = z.dp + z.J_p_bg * dbg + z.J_p_ba * dba + z.J_p_mg * dmg
                          + z.J_p_ar * dar + z.J_p_sc * dsc + z.J_p_tm * dtm;

                M3 RiT = S.R[i].transpose();
                M3 R_Li = S.R[i] * R_BL_fac;
                M3 R_Lj = S.R[i + 1] * R_BL_fac;
                M3 R_LiT = R_Li.transpose();
                M3 E_R = dR_hat.transpose() * R_LiT * R_Lj;
                V3 rR = logSO3(E_R);

                const V3 &ui = arm_v[i];
                const V3 &uj = arm_v[i + 1];
                V3 wv = RiT * (S.v[i + 1] + S.R[i + 1] * uj - S.v[i] - S.g * dt);
                V3 qv = wv - ui;
                V3 rv = RBLT * qv - dv_hat;

                V3 wp = RiT * (S.p[i + 1] + S.R[i + 1] * t_BL - S.p[i] - S.v[i] * dt - 0.5 * S.g * (dt * dt));
                V3 qp = wp - t_BL - ui * dt;
                V3 rp = RBLT * qp - dp_hat;

                const M9 &W1 = imu1_W[i];

                V9 r_raw;
                r_raw.segment<3>(0) = rR;
                r_raw.segment<3>(3) = rv;
                r_raw.segment<3>(6) = rp;
                V9 r = W1 * r_raw;
                double w_g1 = 1.0, w_a1 = 1.0;
                eval_imu_robust(r, w_g1, w_a1, true, false);

                if (!build_system) continue;

                M3 JrI = JrInvSO3(rR);
                M3 E_RT = E_R.transpose();
                M3 R_rel = RiT * S.R[i + 1];

                Eigen::Matrix<double, 9, 6> J_xi = Eigen::Matrix<double, 9, 6>::Zero();
                J_xi.block<3, 3>(0, 0) = -JrI * RBLT * R_rel.transpose();
                J_xi.block<3, 3>(3, 0) = RBLT * skew(wv);
                J_xi.block<3, 3>(6, 0) = RBLT * skew(wp);
                J_xi.block<3, 3>(6, 3) = -R_LiT;

                Eigen::Matrix<double, 9, 3> J_vi = Eigen::Matrix<double, 9, 3>::Zero();
                J_vi.block<3, 3>(3, 0) = -R_LiT;
                J_vi.block<3, 3>(6, 0) = -R_LiT * dt;

                Eigen::Matrix<double, 9, 6> J_xj = Eigen::Matrix<double, 9, 6>::Zero();
                J_xj.block<3, 3>(0, 0) = JrI * RBLT;
                J_xj.block<3, 3>(3, 0) = -RBLT * R_rel * skew(uj);
                J_xj.block<3, 3>(6, 0) = -RBLT * R_rel * skew(t_BL);
                J_xj.block<3, 3>(6, 3) = R_LiT;

                Eigen::Matrix<double, 9, 3> J_vj = Eigen::Matrix<double, 9, 3>::Zero();
                J_vj.block<3, 3>(3, 0) = R_LiT;

                Eigen::Matrix<double, 9, 3> J_bg = Eigen::Matrix<double, 9, 3>::Zero();
                J_bg.block<3, 3>(0, 0) = -JrI * E_RT * z.J_R_bg;
                J_bg.block<3, 3>(3, 0) = -z.J_v_bg;
                J_bg.block<3, 3>(6, 0) = -z.J_p_bg;

                Eigen::Matrix<double, 9, 3> J_ba = Eigen::Matrix<double, 9, 3>::Zero();
                J_ba.block<3, 3>(3, 0) = -z.J_v_ba;
                J_ba.block<3, 3>(6, 0) = -z.J_p_ba;

                vector<VarSlice> vars = {
                    {kf_pose_off(i), 6}, {kf_vel_off(i), 3},
                    {kf_pose_off(i + 1), 6}, {kf_vel_off(i + 1), 3},
                    {ch_bg1_off(k), 3}, {ch_ba1_off(k), 3}
                };
                vector<Eigen::MatrixXd> Js = {J_xi, J_vi, J_xj, J_vj, J_bg, J_ba};

                if (!freeze_calib) {
                    // Gravity fixed to [0, 0, -9.8065] (4-DOF gauge)
                    if (cfg.enable_gyro_mat) {
                        Eigen::Matrix<double, 9, 9> J_mg = Eigen::Matrix<double, 9, 9>::Zero();
                        J_mg.block<3, 9>(0, 0) = -JrI * E_RT * z.J_R_mg;
                        J_mg.block<3, 9>(3, 0) = -z.J_v_mg;
                        J_mg.block<3, 9>(6, 0) = -z.J_p_mg;
                        vars.push_back({MG1_OFF, 9});
                        Js.push_back(J_mg);
                    }
                    if (cfg.enable_acc_cal) {
                        Eigen::Matrix<double, 9, 3> J_ar = Eigen::Matrix<double, 9, 3>::Zero();
                        J_ar.block<3, 3>(3, 0) = -z.J_v_ar;
                        J_ar.block<3, 3>(6, 0) = -z.J_p_ar;
                        vars.push_back({AR1_OFF, 3});
                        Js.push_back(J_ar);

                        Eigen::Matrix<double, 9, 6> J_sc = Eigen::Matrix<double, 9, 6>::Zero();
                        J_sc.block<3, 6>(3, 0) = -z.J_v_sc;
                        J_sc.block<3, 6>(6, 0) = -z.J_p_sc;
                        vars.push_back({SC1_OFF, 6});
                        Js.push_back(J_sc);
                    }
                    if (cfg.enable_time) {
                        Eigen::Matrix<double, 9, 2> J_tm = Eigen::Matrix<double, 9, 2>::Zero();
                        J_tm.block<3, 2>(0, 0) = -JrI * E_RT * z.J_R_tm;
                        J_tm.block<3, 2>(3, 0) = -z.J_v_tm;
                        J_tm.block<3, 2>(6, 0) = -z.J_p_tm;
                        vars.push_back({TM1_OFF, 2});
                        Js.push_back(J_tm);
                    }
                }
                for (auto &J : Js) J = W1 * J;
                scale_imu_system(r, Js, w_g1, w_a1);
                add_factor_fast(*csc, S_vals_out, rhs, vars, Js, r);
            }
        }

        last_imu_acc_dw = imu_acc_dw_cnt;
        last_imu_gyr_dw = imu_gyr_dw_cnt;
        last_imu0_cost = imu0_c_local;
        last_imu1_cost = imu_cost_out - imu0_c_local;
        last_imu0_g = cur_ig0; last_imu0_a = cur_ia0;
        last_imu1_g = cur_ig1; last_imu1_a = cur_ia1;

        // Priors & Random Walks
        auto add_vec_prior = [&](int off, const Eigen::VectorXd &diff, double sig) {
            double invs = 1.0 / sig;
            Eigen::VectorXd r = diff * invs;
            pri_cost_out += 0.5 * r.squaredNorm();
            if (!build_system) return;
            int d = (int)diff.size();
            for (int q = 0; q < d; q++) {
                csc->add_entry(S_vals_out, off + q, off + q, invs * invs);
                rhs[off + q] -= invs * r[q];
            }
        };
        auto add_diff_rw = [&](int off1, int off2, const Eigen::VectorXd &diff, double sig) {
            double invs = 1.0 / sig;
            Eigen::VectorXd r = diff * invs;
            pri_cost_out += 0.5 * r.squaredNorm();
            if (!build_system) return;
            int d = (int)diff.size();
            Eigen::MatrixXd I = Eigen::MatrixXd::Identity(d, d) * invs;
            add_factor_fast(*csc, S_vals_out, rhs, {{off1, d}, {off2, d}}, {-I, I}, r);
        };

        if (!marg_prior.active) {
            // True 4-DOF VI-BA gauge at mid-walk anchor_kf: fixes p[anchor_kf] (3-DOF) + world-Z yaw (1-DOF),
            // leaving roll & pitch 100% free to be observed globally by gravity g = [0, 0, -9.8065]!
            double invs = 1e4;
            V3 rp_anc = S.p[anchor_kf] - p_anc_init;
            double r_yaw = invs * anchor_w.dot(S.R[anchor_kf] * anchor_axis);
            pri_cost_out += 0.5 * (invs * invs * rp_anc.squaredNorm() + r_yaw * r_yaw);
            if (build_system) {
                V3 J_yaw = invs * anchor_axis.cross(S.R[anchor_kf].transpose() * anchor_w);
                Eigen::Matrix<double, 4, 6> J4 = Eigen::Matrix<double, 4, 6>::Zero();
                J4.block<1, 3>(0, 0) = J_yaw.transpose();
                J4.block<3, 3>(1, 3) = M3::Identity() * invs;
                Eigen::Matrix<double, 4, 1> r4;
                r4 << r_yaw, rp_anc * invs;
                add_factor_fast(*csc, S_vals_out, rhs, {{kf_pose_off(anchor_kf), 6}}, {J4}, r4);
            }
            add_vec_prior(kf_vel_off(0), S.v[0] - v0_init, 0.5);
        } else {
            // Exact Schur complement marginalization prior (SO(3) right-tangent boxminus + JrInvSO3)
            struct MSlot { int m_off; int dim; int g_off; bool is_rot; };
            vector<MSlot> slots;
            slots.reserve(3 * marg_prior.n_kf + 9);
            Eigen::VectorXd e = Eigen::VectorXd::Zero(marg_prior.dim);
            vector<M3> Jr_list;
            Jr_list.reserve(marg_prior.n_kf + 1);
            vector<int> slot_jr(3 * marg_prior.n_kf + 9, -1);
            auto push_rot = [&](int mo, int go, const M3 &R0, const M3 &R) {
                V3 er = logSO3(R0.transpose() * R);
                e.segment<3>(mo) = er;
                slot_jr[slots.size()] = (int)Jr_list.size();
                Jr_list.push_back(JrInvSO3(er));
                slots.push_back({mo, 3, go, true});
            };
            auto push_vec = [&](int mo, int dim, int go, const Eigen::VectorXd &diff) {
                e.segment(mo, dim) = diff;
                slots.push_back({mo, dim, go, false});
            };
            for (int a = 0; a < marg_prior.n_kf; a++) {
                int ki = marg_prior.kf_idx[a];
                int mo = 9 * a;
                push_rot(mo, kf_pose_off(ki), marg_prior.R0[a], S.R[ki]);
                push_vec(mo + 3, 3, kf_pose_off(ki) + 3, S.p[ki] - marg_prior.p0[a]);
                push_vec(mo + 6, 3, kf_vel_off(ki), S.v[ki] - marg_prior.v0[a]);
            }
            int moc = 9 * marg_prior.n_kf;
            push_vec(moc, 3, ch_bg_off(0), S.bg[0] - marg_prior.bg0);
            push_vec(moc + 3, 3, ch_ba_off(0), S.ba[0] - marg_prior.ba0);
            if (!freeze_calib) {
                push_rot(moc + 6, ch_r01_off(0), marg_prior.R01_0, S.R01[0]);
                push_vec(moc + 9, 3, ch_t01_off(0), S.t01[0] - marg_prior.t01_0);
                push_vec(moc + 12, 2, ch_foc_off(0), S.foc[0] - marg_prior.foc0);
                int mog = moc + 14;
                push_vec(mog, 9, MG_OFF, S.mg - marg_prior.mg0);
                push_vec(mog + 9, 3, AR_OFF, S.ar - marg_prior.ar0);
                push_vec(mog + 12, 6, SC_OFF, S.sc - marg_prior.sc0);
                push_vec(mog + 18, 2, TM_OFF, S.tm - marg_prior.tm0);
            }
            Eigen::VectorXd He = marg_prior.H * e;
            Eigen::VectorXd grad = He + marg_prior.g;
            double mc = marg_prior.c0 + 0.5 * e.dot(He) + marg_prior.g.dot(e);
            pri_cost_out += max(0.0, mc);
            if (build_system) {
                int ns = (int)slots.size();
                for (int u = 0; u < ns; u++) {
                    const auto &su = slots[u];
                    Eigen::VectorXd gu = grad.segment(su.m_off, su.dim);
                    if (su.is_rot) gu = Jr_list[slot_jr[u]].transpose() * gu;
                    for (int r = 0; r < su.dim; r++) rhs[su.g_off + r] -= gu[r];
                    for (int v = 0; v < ns; v++) {
                        const auto &sv = slots[v];
                        if (su.g_off < sv.g_off) continue;
                        Eigen::MatrixXd Huv = marg_prior.H.block(su.m_off, sv.m_off, su.dim, sv.dim);
                        if (su.is_rot) Huv = Jr_list[slot_jr[u]].transpose() * Huv;
                        if (sv.is_rot) Huv = Huv * Jr_list[slot_jr[v]];
                        if (su.g_off == sv.g_off) {
                            for (int r = 0; r < su.dim; r++)
                                for (int c_ = 0; c_ <= r; c_++)
                                    csc->add_entry(S_vals_out, su.g_off + r, sv.g_off + c_, Huv(r, c_));
                        } else {
                            for (int r = 0; r < su.dim; r++)
                                for (int c_ = 0; c_ < sv.dim; c_++)
                                    csc->add_entry(S_vals_out, su.g_off + r, sv.g_off + c_, Huv(r, c_));
                        }
                    }
                }
            }
        }

        const bool use_abs_ch0 = !marg_prior.active;
        const bool use_abs_all = !marg_mode;
        const double sig_scale = marg_mode ? 1.0 : sqrt((double)C);
        double bg_prior_sig = 0.005 * sig_scale;
        double ba_prior_sig = 0.35 * sig_scale;
        double bg_step_sig = cfg.bg_rw * sqrt(cfg.chunk_dt);
        double ba_step_sig = cfg.ba_rw * sqrt(cfg.chunk_dt);
        double f_prior_sig = 0.6 * sig_scale;
        double r01_prior_sig = 0.025 * sig_scale;
        double t01_prior_sig = 0.005 * sig_scale;

        double pri_bias_acc = 0.0, pri_extr_acc = 0.0, pri_foc_acc = 0.0;
        auto add_bg_therm_rw = [&](int off_prev, int off_cur, int th_off,
                                   const V3 &b_prev, const V3 &b_cur, const V6 &th,
                                   double dp1, double dp2, double sig) {
            double invs = 1.0 / sig;
            V3 diff = (b_cur - b_prev);
            if (cfg.enable_thermal) diff -= dp1 * th.head<3>() + dp2 * th.tail<3>();
            V3 r = diff * invs;
            pri_cost_out += 0.5 * r.squaredNorm();
            if (!build_system) return;
            M3 I_s = M3::Identity() * invs;
            if (!freeze_calib && cfg.enable_thermal) {
                M36 J_th = M36::Zero();
                J_th.leftCols<3>() = -dp1 * I_s;
                J_th.rightCols<3>() = -dp2 * I_s;
                add_factor_fast(*csc, S_vals_out, rhs,
                                {{off_prev, 3}, {off_cur, 3}, {th_off, 6}},
                                {-I_s, I_s, J_th}, r);
            } else {
                add_factor_fast(*csc, S_vals_out, rhs,
                                {{off_prev, 3}, {off_cur, 3}},
                                {-I_s, I_s}, r);
            }
        };
        vector<uint8_t> cabin_ch(C, 0);
        if (n_cabin_kfs > 0) {
            for (int i = 0; i < N; i++) if (cabin_kf[i]) cabin_ch[ci[i]] = 1;
        }
        auto add_bg_curv = [&](int off0, int off1, int off2,
                               const V3 &b0, const V3 &b1, const V3 &b2, double sig) {
            double invs = 1.0 / sig;
            V3 r = (b2 - 2.0 * b1 + b0) * invs;
            pri_cost_out += 0.5 * r.squaredNorm();
            if (!build_system) return;
            M3 I_s = M3::Identity() * invs;
            add_factor_fast(*csc, S_vals_out, rhs,
                            {{off0, 3}, {off1, 3}, {off2, 3}},
                            {I_s, -2.0 * I_s, I_s}, r);
        };
        const int ch_limit = (ch_rw_end >= 0) ? min(C, ch_rw_end + 1) : C;
        for (int k = 0; k < ch_limit; k++) {
            double pb_s = pri_cost_out;
            bool add_abs_k = use_abs_all || (use_abs_ch0 && k == 0);
            if (cfg.enable_thermal) {
                if (k == 0 && use_abs_ch0) add_vec_prior(ch_bg_off(0), S.bg[0], 0.008);
            } else if (add_abs_k) {
                add_vec_prior(ch_bg_off(k), S.bg[k], bg_prior_sig);
            }
            if (add_abs_k) add_vec_prior(ch_ba_off(k), S.ba[k], ba_prior_sig);
            if (k > 0) {
                add_bg_therm_rw(ch_bg_off(k - 1), ch_bg_off(k), TH0_OFF,
                                S.bg[k - 1], S.bg[k], S.th0, dphi1[k], dphi2[k], bg_step_sig);
                double ba_sig_k = ba_step_sig;
                add_diff_rw(ch_ba_off(k - 1), ch_ba_off(k), S.ba[k] - S.ba[k - 1], ba_sig_k);
                if (k > 1 && cfg.bg_curv > 0.0) {
                    add_bg_curv(ch_bg_off(k - 2), ch_bg_off(k - 1), ch_bg_off(k),
                                S.bg[k - 2], S.bg[k - 1], S.bg[k], cfg.bg_curv);
                }
            }
            if (has_imu1) {
                if (cfg.enable_thermal) {
                    if (k == 0) add_vec_prior(ch_bg1_off(0), S.bg1[0], 0.008);
                } else {
                    add_vec_prior(ch_bg1_off(k), S.bg1[k], bg_prior_sig);
                }
                add_vec_prior(ch_ba1_off(k), S.ba1[k], ba_prior_sig);
                if (k > 0) {
                    add_bg_therm_rw(ch_bg1_off(k - 1), ch_bg1_off(k), TH1_OFF,
                                    S.bg1[k - 1], S.bg1[k], S.th1, dphi1[k], dphi2[k], bg_step_sig);
                    double ba1_sig_k = ba_step_sig;
                    add_diff_rw(ch_ba1_off(k - 1), ch_ba1_off(k), S.ba1[k] - S.ba1[k - 1], ba1_sig_k);
                    if (k > 1 && cfg.bg_curv > 0.0) {
                        add_bg_curv(ch_bg1_off(k - 2), ch_bg1_off(k - 1), ch_bg1_off(k),
                                    S.bg1[k - 2], S.bg1[k - 1], S.bg1[k], cfg.bg_curv);
                    }
                }
            }
            pri_bias_acc += (pri_cost_out - pb_s);

            double pe_s = pri_cost_out;
            if (!freeze_calib && cfg.enable_stereo_flex) {
                if (add_abs_k) {
                    V3 er = logSO3(R01_fac.transpose() * S.R01[k]);
                    double invsr = 1.0 / r01_prior_sig;
                    pri_cost_out += 0.5 * (er * invsr).squaredNorm();
                    if (build_system) {
                        M3 J = JrInvSO3(er) * invsr;
                        add_factor_fast(*csc, S_vals_out, rhs, {{ch_r01_off(k), 3}}, {J}, er * invsr);
                    }
                    add_vec_prior(ch_t01_off(k), S.t01[k] - t01_fac, t01_prior_sig);
                }

                if (!marg_prior.active || k > 0) {
                    double nrm = max(S.t01[k].norm(), 1e-6);
                    double invsb = 1.0 / 0.0005;
                    double rb = (nrm - B_fac) * invsb;
                    pri_cost_out += 0.5 * rb * rb;
                    if (build_system) {
                        Eigen::Matrix<double, 1, 3> Jb = (S.t01[k].transpose() / nrm) * invsb;
                        Eigen::Matrix<double, 1, 1> rv; rv << rb;
                        add_factor_fast(*csc, S_vals_out, rhs, {{ch_t01_off(k), 3}}, {Jb}, rv);
                    }
                }

                if (k > 0) {
                    M3 E = S.R01[k - 1].transpose() * S.R01[k];
                    V3 dr = logSO3(E);
                    double invs = 1.0 / cfg.extr_r_rw;
                    pri_cost_out += 0.5 * (dr * invs).squaredNorm();
                    if (build_system) {
                        M3 JrI = JrInvSO3(dr);
                        M3 J1 = -JrI * E.transpose() * invs;
                        M3 J2 = JrI * invs;
                        add_factor_fast(*csc, S_vals_out, rhs, {{ch_r01_off(k - 1), 3}, {ch_r01_off(k), 3}},
                                        {J1, J2}, dr * invs);
                    }
                    add_diff_rw(ch_t01_off(k - 1), ch_t01_off(k), S.t01[k] - S.t01[k - 1], cfg.extr_t_rw);
                }
            }
            pri_extr_acc += (pri_cost_out - pe_s);

            double pf_s = pri_cost_out;
            if (!freeze_calib && cfg.enable_focal) {
                V2 df(S.foc[k][0] - K_fac[0][0], S.foc[k][1] - K_fac[1][0]);
                if (add_abs_k) add_vec_prior(ch_foc_off(k), df, f_prior_sig);
                if (cfg.focal_eq_sig > 0.0 && (!marg_prior.active || k > 0)) {
                    double inv_eq = 1.0 / (cfg.focal_eq_sig * sig_scale);
                    double r_eq = (df[0] - df[1]) * inv_eq;
                    pri_cost_out += 0.5 * r_eq * r_eq;
                    if (build_system) {
                        int f0_off = ch_foc_off(k), f1_off = ch_foc_off(k) + 1;
                        double w_eq = inv_eq * inv_eq;
                        rhs[f0_off] -= inv_eq * r_eq;
                        rhs[f1_off] += inv_eq * r_eq;
                        csc->add_entry(S_vals_out, f0_off, f0_off, w_eq);
                        csc->add_entry(S_vals_out, f1_off, f1_off, w_eq);
                        csc->add_entry(S_vals_out, f1_off, f0_off, -w_eq);
                    }
                }
                if (k > 0) {
                    add_diff_rw(ch_foc_off(k - 1), ch_foc_off(k), S.foc[k] - S.foc[k - 1], cfg.focal_rw);
                }
            }
            pri_foc_acc += (pri_cost_out - pf_s);
        }
        double pgl_s = pri_cost_out;

        if (!freeze_calib && !marg_prior.active) {
            // Gravity G_OFF is frozen at [0, 0, -9.8065] in 4-DOF gauge -> add identity diag below
            if (cfg.enable_gyro_mat) {
                // Physically split M_g into symmetric part (MEMS scale & non-orthogonality, tight sigma=0.002)
                // and skew-symmetric part (IMU<-cam0 misalignment rotation, looser sigma=0.008 ~ 0.45 deg).
                double inv_sym = 1.0 / cfg.mg_sym_sig;
                double inv_skw = 1.0 / 0.012;
                // Diagonal entries: pure scale (indices 0, 4, 8)
                for (int d : {0, 4, 8}) {
                    double r = S.mg[d] * inv_sym;
                    pri_cost_out += 0.5 * r * r;
                    if (build_system) {
                        csc->add_entry(S_vals_out, MG_OFF + d, MG_OFF + d, inv_sym * inv_sym);
                        rhs[MG_OFF + d] -= inv_sym * r;
                    }
                }
                // Off-diagonal pairs (i,j) and (j,i):
                const int pairs[3][2] = {{1, 3}, {2, 6}, {5, 7}};
                double w_sym = 1.0 / (cfg.mg_sym_sig * 0.70710678);
                double w_skw = 1.0 / (0.012 * 0.70710678);
                for (int p = 0; p < 3; p++) {
                    int a = pairs[p][0], b = pairs[p][1];
                    double r_sym = 0.5 * (S.mg[a] + S.mg[b]) * w_sym;
                    double r_skw = 0.5 * (S.mg[a] - S.mg[b]) * w_skw;
                    pri_cost_out += 0.5 * (r_sym * r_sym + r_skw * r_skw);
                    if (build_system) {
                        Eigen::Matrix<double, 2, 2> J;
                        J << 0.5 * w_sym,  0.5 * w_sym,
                             0.5 * w_skw, -0.5 * w_skw;
                        V2 rv(r_sym, r_skw);
                        Eigen::Matrix<double, 2, 2> H = J.transpose() * J;
                        V2 g_ab = J.transpose() * rv;
                        rhs[MG_OFF + a] -= g_ab[0];
                        rhs[MG_OFF + b] -= g_ab[1];
                        csc->add_entry(S_vals_out, MG_OFF + a, MG_OFF + a, H(0, 0));
                        csc->add_entry(S_vals_out, MG_OFF + b, MG_OFF + b, H(1, 1));
                        // b > a always in pairs {{1,3},{2,6},{5,7}} -> lower triangle (b, a)
                        csc->add_entry(S_vals_out, MG_OFF + b, MG_OFF + a, H(1, 0));
                    }
                }
            }
            if (cfg.enable_acc_cal) {
                add_vec_prior(AR_OFF, S.ar, 0.015);
                add_vec_prior(SC_OFF, S.sc.head<3>(), cfg.sc_diag_sig);
                add_vec_prior(SC_OFF + 3, S.sc.tail<3>(), 0.003);
            }
            if (cfg.enable_time) add_vec_prior(TM_OFF, S.tm, 0.015);
            if (has_imu1) {
                if (cfg.enable_gyro_mat) {
                    double inv_sym = 1.0 / cfg.mg_sym_sig;
                    for (int d : {0, 4, 8}) {
                        double r = S.mg1[d] * inv_sym;
                        pri_cost_out += 0.5 * r * r;
                        if (build_system) {
                            csc->add_entry(S_vals_out, MG1_OFF + d, MG1_OFF + d, inv_sym * inv_sym);
                            rhs[MG1_OFF + d] -= inv_sym * r;
                        }
                    }
                    const int pairs[3][2] = {{1, 3}, {2, 6}, {5, 7}};
                    double w_sym = 1.0 / (cfg.mg_sym_sig * 0.70710678);
                    double w_skw = 1.0 / (0.012 * 0.70710678);
                    for (int p = 0; p < 3; p++) {
                        int a = pairs[p][0], b = pairs[p][1];
                        double r_sym = 0.5 * (S.mg1[a] + S.mg1[b]) * w_sym;
                        double r_skw = 0.5 * (S.mg1[a] - S.mg1[b]) * w_skw;
                        pri_cost_out += 0.5 * (r_sym * r_sym + r_skw * r_skw);
                        if (build_system) {
                            Eigen::Matrix<double, 2, 2> J;
                            J << 0.5 * w_sym,  0.5 * w_sym,
                                 0.5 * w_skw, -0.5 * w_skw;
                            V2 rv(r_sym, r_skw);
                            Eigen::Matrix<double, 2, 2> H = J.transpose() * J;
                            V2 g_ab = J.transpose() * rv;
                            rhs[MG1_OFF + a] -= g_ab[0];
                            rhs[MG1_OFF + b] -= g_ab[1];
                            csc->add_entry(S_vals_out, MG1_OFF + a, MG1_OFF + a, H(0, 0));
                            csc->add_entry(S_vals_out, MG1_OFF + b, MG1_OFF + b, H(1, 1));
                            csc->add_entry(S_vals_out, MG1_OFF + b, MG1_OFF + a, H(1, 0));
                        }
                    }
                }
                if (cfg.enable_acc_cal) {
                    add_vec_prior(AR1_OFF, S.ar1, 0.015);
                    add_vec_prior(SC1_OFF, S.sc1.head<3>(), cfg.sc_diag_sig);
                    add_vec_prior(SC1_OFF + 3, S.sc1.tail<3>(), 0.003);
                }
                if (cfg.enable_time) add_vec_prior(TM1_OFF, S.tm1, 0.015);
            }
            if (cfg.enable_thermal) {
                add_vec_prior(TH0_OFF, S.th0, 0.006);
                if (has_imu1) add_vec_prior(TH1_OFF, S.th1, 0.006);
            }
            if (has_cam2) {
                // Static left-pod extrinsic & focal prior for cam2 (camera-rgb)
                V3 er2 = logSO3(R_f2_fac.transpose() * S.R_f2);
                double inv_r2 = 1.0 / 0.008;
                pri_cost_out += 0.5 * (er2 * inv_r2).squaredNorm();
                if (build_system) {
                    M3 Jr2 = JrInvSO3(er2) * inv_r2;
                    add_factor_fast(*csc, S_vals_out, rhs, {{C2R_OFF, 3}}, {Jr2}, er2 * inv_r2);
                }
                add_vec_prior(C2T_OFF, S.t_f2 - t_f2_fac, 0.003);
                if (cfg.enable_focal) {
                    double inv_f2 = 1.0 / max(4.0, 0.01 * K_fac[2][0]);
                    double rf2 = (S.foc2 - K_fac[2][0]) * inv_f2;
                    pri_cost_out += 0.5 * rf2 * rf2;
                    if (build_system) {
                        csc->add_entry(S_vals_out, C2F_OFF, C2F_OFF, inv_f2 * inv_f2);
                        rhs[C2F_OFF] -= inv_f2 * rf2;
                    }
                }
            }
        }
        last_pri_bias = pri_bias_acc;
        last_pri_extr = pri_extr_acc;
        last_pri_foc  = pri_foc_acc;
        last_pri_gl   = pri_cost_out - pgl_s;

        if (build_system) {
            for (int k = 0; k < C; k++) {
                if (freeze_calib || !cfg.enable_stereo_flex)
                    for (int q = 0; q < 6; q++) csc->add_entry(S_vals_out, ch_r01_off(k) + q, ch_r01_off(k) + q, 1.0);
                if (freeze_calib || !cfg.enable_focal)
                    for (int q = 0; q < 2; q++) csc->add_entry(S_vals_out, ch_foc_off(k) + q, ch_foc_off(k) + q, 1.0);
            }
            if (freeze_calib) {
                for (int q = 0; q < DIM_GL; q++) csc->add_entry(S_vals_out, OFF_GL + q, OFF_GL + q, 1.0);
            } else {
                for (int q = 0; q < 3; q++) csc->add_entry(S_vals_out, G_OFF + q, G_OFF + q, 1.0);
                if (has_cam2 && !cfg.enable_focal) csc->add_entry(S_vals_out, C2F_OFF, C2F_OFF, 1.0);
                if (!cfg.enable_gyro_mat) {
                    for (int q = 0; q < 9; q++) csc->add_entry(S_vals_out, MG_OFF + q, MG_OFF + q, 1.0);
                    if (has_imu1) for (int q = 0; q < 9; q++) csc->add_entry(S_vals_out, MG1_OFF + q, MG1_OFF + q, 1.0);
                }
                if (!cfg.enable_acc_cal) {
                    for (int q = 0; q < 9; q++) csc->add_entry(S_vals_out, AR_OFF + q, AR_OFF + q, 1.0);
                    if (has_imu1) for (int q = 0; q < 9; q++) csc->add_entry(S_vals_out, AR1_OFF + q, AR1_OFF + q, 1.0);
                }
                if (!cfg.enable_time) {
                    for (int q = 0; q < 2; q++) csc->add_entry(S_vals_out, TM_OFF + q, TM_OFF + q, 1.0);
                    if (has_imu1) for (int q = 0; q < 2; q++) csc->add_entry(S_vals_out, TM1_OFF + q, TM1_OFF + q, 1.0);
                }
                if (!cfg.enable_thermal) {
                    for (int q = 0; q < 6; q++) csc->add_entry(S_vals_out, TH0_OFF + q, TH0_OFF + q, 1.0);
                    if (has_imu1) for (int q = 0; q < 6; q++) csc->add_entry(S_vals_out, TH1_OFF + q, TH1_OFF + q, 1.0);
                }
            }
            *rhs_out = std::move(rhs);
        }

        return vis_cost_out + imu_cost_out + pri_cost_out;
    };

    // Helper: parallel full back-substituted landmark deltas for a reduced step dx
    auto compute_lm_step = [&](const Eigen::VectorXd &dx, const PassWorkspace &ws,
                               vector<V3> &dl_full) {
        int n_lm = ws.n_lm;
        if ((int)dl_full.size() != n_lm) dl_full.resize(n_lm);
        int nt = max(1, ws.nthreads);
        auto worker = [&](int tid) {
            int j0 = (n_lm * tid) / nt;
            int j1 = (n_lm * (tid + 1)) / nt;
            for (int j = j0; j < j1; j++) {
                int beg = ws.lm_hlx_beg[j], end = ws.lm_hlx_end[j];
                if (beg == end) {
                    dl_full[j].setZero();
                    continue;
                }
                const auto &pool = ws.t_hlx[ws.lm_hlx_tid[j]];
                V3 rhs_l = ws.gl[j];
                for (int e = beg; e < end; e++) {
                    const HlxEntry &he = pool[e];
                    if (he.dim == 6) rhs_l.noalias() += he.M * dx.segment<6>(he.off);
                    else rhs_l.noalias() += he.M.col(0) * dx[he.off];
                }
                dl_full[j].noalias() = -(ws.Hll_inv[j] * rhs_l);
            }
        };
        if (nt == 1) worker(0);
        else {
            vector<thread> pool;
            for (int t = 0; t < nt; t++) pool.emplace_back(worker, t);
            for (auto &th : pool) th.join();
        }
    };

    // Helper: retract state into pre-allocated target T (zero heap churn across line-search alphas!)
    auto apply_step_into = [&](const State &S, const Eigen::VectorXd &dx,
                               const vector<V3> &dl_full,
                               bool freeze_calib, double alpha, State &T) {
        if (T.N != S.N || T.P != S.P || T.C != S.C) T = S;
        for (int i = 0; i < N; i++) {
            T.R[i] = S.R[i] * expSO3(alpha * dx.segment<3>(kf_pose_off(i)));
            T.p[i] = S.p[i] + alpha * dx.segment<3>(kf_pose_off(i) + 3);
            T.v[i] = S.v[i] + alpha * dx.segment<3>(kf_vel_off(i));
        }
        for (int k = 0; k < C; k++) {
            T.bg[k] = S.bg[k] + alpha * dx.segment<3>(ch_bg_off(k));
            T.ba[k] = S.ba[k] + alpha * dx.segment<3>(ch_ba_off(k));
            if (!freeze_calib && cfg.enable_stereo_flex) {
                T.R01[k] = S.R01[k] * expSO3(alpha * dx.segment<3>(ch_r01_off(k)));
                T.t01[k] = S.t01[k] + alpha * dx.segment<3>(ch_t01_off(k));
            } else {
                T.R01[k] = S.R01[k];
                T.t01[k] = S.t01[k];
            }
            if (!freeze_calib && cfg.enable_focal) {
                T.foc[k] = S.foc[k] + alpha * dx.segment<2>(ch_foc_off(k));
            } else {
                T.foc[k] = S.foc[k];
            }
            if (has_imu1) {
                T.bg1[k] = S.bg1[k] + alpha * dx.segment<3>(ch_bg1_off(k));
                T.ba1[k] = S.ba1[k] + alpha * dx.segment<3>(ch_ba1_off(k));
            }
        }
        T.g = S.g;
        T.mg = S.mg; T.ar = S.ar; T.sc = S.sc; T.tm = S.tm; T.th0 = S.th0;
        T.mg1 = S.mg1; T.ar1 = S.ar1; T.sc1 = S.sc1; T.tm1 = S.tm1; T.th1 = S.th1;
        T.R_f2 = S.R_f2; T.t_f2 = S.t_f2; T.foc2 = S.foc2;
        if (!freeze_calib) {
            if (cfg.enable_gyro_mat) T.mg = S.mg + alpha * dx.segment<9>(MG_OFF);
            if (cfg.enable_acc_cal) {
                T.ar = S.ar + alpha * dx.segment<3>(AR_OFF);
                T.sc = S.sc + alpha * dx.segment<6>(SC_OFF);
            }
            if (cfg.enable_time) {
                T.tm = S.tm + alpha * dx.segment<2>(TM_OFF);
                T.tm[0] = clamp(T.tm[0], -0.05, 0.05);
                T.tm[1] = clamp(T.tm[1], -0.05, 0.05);
            }
            if (has_imu1) {
                if (cfg.enable_gyro_mat) T.mg1 = S.mg1 + alpha * dx.segment<9>(MG1_OFF);
                if (cfg.enable_acc_cal) {
                    T.ar1 = S.ar1 + alpha * dx.segment<3>(AR1_OFF);
                    T.sc1 = S.sc1 + alpha * dx.segment<6>(SC1_OFF);
                }
                if (cfg.enable_time) {
                    T.tm1 = S.tm1 + alpha * dx.segment<2>(TM1_OFF);
                    T.tm1[0] = clamp(T.tm1[0], -0.05, 0.05);
                    T.tm1[1] = clamp(T.tm1[1], -0.05, 0.05);
                }
            }
            if (cfg.enable_thermal) {
                T.th0 = S.th0 + alpha * dx.segment<6>(TH0_OFF);
                if (has_imu1) T.th1 = S.th1 + alpha * dx.segment<6>(TH1_OFF);
            }
            if (has_cam2) {
                T.R_f2 = S.R_f2 * expSO3(alpha * dx.segment<3>(C2R_OFF));
                T.t_f2 = S.t_f2 + alpha * dx.segment<3>(C2T_OFF);
                if (cfg.enable_focal) T.foc2 = S.foc2 + alpha * dx[C2F_OFF];
            }
        }
        int n_lm = (int)S.X.size();
        for (int j = 0; j < n_lm; j++) {
            V3 dl = alpha * dl_full[j];
            double dn2 = dl.squaredNorm();
            if (dn2 > 2500.0) dl *= (50.0 / sqrt(dn2));
            T.X[j] = S.X[j] + dl;
        }
    };

    // Helper: parallel IMU preintegration across all N-1 intervals
    auto build_preints = [&](const State &S) -> vector<Preint> {
        vector<Preint> pre(N - 1);
        int nt = max(1, cfg.threads);
        auto worker = [&](int tid) {
            int i0 = ((N - 1) * tid) / nt;
            int i1 = ((N - 1) * (tid + 1)) / nt;
            for (int i = i0; i < i1; i++) {
                int k = ci[i];
                pre[i] = compute_preint(imu, times[i], times[i + 1],
                                        S.bg[k], S.ba[k], S.mg, S.ar, S.sc, S.tm);
            }
        };
        if (nt == 1) worker(0);
        else {
            vector<thread> pool;
            for (int t = 0; t < nt; t++) pool.emplace_back(worker, t);
            for (auto &th : pool) th.join();
        }
        return pre;
    };

    auto build_preints1 = [&](const State &S) -> vector<Preint> {
        if (!has_imu1) return {};
        update_arm_v(S);
        vector<Preint> pre(N - 1);
        int nt = max(1, cfg.threads);
        auto worker = [&](int tid) {
            int i0 = ((N - 1) * tid) / nt;
            int i1 = ((N - 1) * (tid + 1)) / nt;
            for (int i = i0; i < i1; i++) {
                int k = ci[i];
                pre[i] = compute_preint(imu1, times[i], times[i + 1],
                                        S.bg1[k], S.ba1[k], S.mg1, S.ar1, S.sc1, S.tm1);
            }
        };
        if (nt == 1) worker(0);
        else {
            vector<thread> pool;
            for (int t = 0; t < nt; t++) pool.emplace_back(worker, t);
            for (auto &th : pool) th.join();
        }
        return pre;
    };

    // Optional finite-difference gradient verification (--check_grad)
    if (cfg.check_grad) {
        auto pre = build_preints(st);
        auto pre1 = build_preints1(st);
        auto imu_W = build_imu_weights(pre, cfg.sigma_g, cfg.sigma_a);
        auto imu1_W = build_imu_weights(pre1, cfg.sigma_g1, cfg.sigma_a1);
        auto lm_obs = build_lm_obs(st.P, obs);
        vector<pair<int, int>> uniq_blocks;
        Eigen::SparseMatrix<double> Smat = build_pattern(obs, lm_obs, false, &uniq_blocks);
        FastCSC csc; csc.bind(Smat); csc.build_block_cache(uniq_blocks);
        PassWorkspace ws;
        ws.init(max(1, cfg.threads), csc.nnz, DIM_RED, (int)lm_obs.size(), N, C);
        Eigen::VectorXd rhs;
        double vc, ic, pc;
        auto eval_only = [&](const State &S_) {
            double v_, i_, p_;
            return evaluate_and_linearize(S_, obs, lm_obs, pre, pre1, imu_W, imu1_W,
                                          0, cfg.huber_px, false, 0.0, false,
                                          nullptr, nullptr, nullptr, &ws, v_, i_, p_);
        };
        auto check_var = [&](const char *name, int off, int dim, auto perturb_fn) {
            double max_rel = 0.0;
            for (int q = 0; q < dim; q++) {
                double eps = 1e-6;
                State sp = st, sm = st;
                perturb_fn(sp, q, +eps);
                perturb_fn(sm, q, -eps);
                double fd = (eval_only(sp) - eval_only(sm)) / (2.0 * eps);
                double an = -rhs[off + q];
                double rel = fabs(fd - an) / max({1.0, fabs(fd), fabs(an)});
                max_rel = max(max_rel, rel);
            }
            cerr << "GRAD_CHECK " << name << ": max_rel_err=" << scientific << max_rel << fixed << endl;
        };
        evaluate_and_linearize(st, obs, lm_obs, pre, pre1, imu_W, imu1_W,
                               0, cfg.huber_px, false, 1e30, true,
                               &csc, Smat.valuePtr(), &rhs, &ws, vc, ic, pc);
        check_var("R[5]", kf_pose_off(5), 3, [](State &s, int q, double e) {
            V3 d = V3::Zero(); d[q] = e; s.R[5] = s.R[5] * expSO3(d);
        });
        check_var("p[5]", kf_pose_off(5) + 3, 3, [](State &s, int q, double e) { s.p[5][q] += e; });
        check_var("R01[1]", ch_r01_off(1), 3, [](State &s, int q, double e) {
            V3 d = V3::Zero(); d[q] = e; s.R01[1] = s.R01[1] * expSO3(d);
        });
        check_var("t01[1]", ch_t01_off(1), 3, [](State &s, int q, double e) { s.t01[1][q] += e; });
        check_var("foc[1]", ch_foc_off(1), 2, [](State &s, int q, double e) { s.foc[1][q] += e; });
        check_var("v[1]", kf_vel_off(1), 3, [](State &s, int q, double e) { s.v[1][q] += e; });
        check_var("bg[0]", ch_bg_off(0), 3, [](State &s, int q, double e) { s.bg[0][q] += e; });
        check_var("ba[0]", ch_ba_off(0), 3, [](State &s, int q, double e) { s.ba[0][q] += e; });
        check_var("R[anc]", kf_pose_off(anchor_kf), 3, [&](State &s, int q, double e) {
            V3 d = V3::Zero(); d[q] = e; s.R[anchor_kf] = s.R[anchor_kf] * expSO3(d);
        });
        check_var("p[anc]", kf_pose_off(anchor_kf) + 3, 3, [&](State &s, int q, double e) { s.p[anchor_kf][q] += e; });
        check_var("mg", MG_OFF, 9, [](State &s, int q, double e) { s.mg[q] += e; });
        check_var("ar", AR_OFF, 3, [](State &s, int q, double e) { s.ar[q] += e; });
        check_var("sc", SC_OFF, 6, [](State &s, int q, double e) { s.sc[q] += e; });
        check_var("tm", TM_OFF, 2, [](State &s, int q, double e) { s.tm[q] += e; });
        if (cfg.enable_thermal) check_var("th0", TH0_OFF, 6, [](State &s, int q, double e) { s.th0[q] += e; });
        if (has_imu1) {
            check_var("bg1[0]", ch_bg1_off(0), 3, [](State &s, int q, double e) { s.bg1[0][q] += e; });
            check_var("ba1[0]", ch_ba1_off(0), 3, [](State &s, int q, double e) { s.ba1[0][q] += e; });
            check_var("mg1", MG1_OFF, 9, [](State &s, int q, double e) { s.mg1[q] += e; });
            check_var("ar1", AR1_OFF, 3, [](State &s, int q, double e) { s.ar1[q] += e; });
            check_var("sc1", SC1_OFF, 6, [](State &s, int q, double e) { s.sc1[q] += e; });
            check_var("tm1", TM1_OFF, 2, [](State &s, int q, double e) { s.tm1[q] += e; });
            if (cfg.enable_thermal) check_var("th1", TH1_OFF, 6, [](State &s, int q, double e) { s.th1[q] += e; });
        }
        if (has_cam2) {
            check_var("R_f2", C2R_OFF, 3, [](State &s, int q, double e) {
                V3 d = V3::Zero(); d[q] = e; s.R_f2 = s.R_f2 * expSO3(d);
            });
            check_var("t_f2", C2T_OFF, 3, [](State &s, int q, double e) { s.t_f2[q] += e; });
            if (cfg.enable_focal) check_var("foc2", C2F_OFF, 1, [](State &s, int q, double e) { (void)q; s.foc2 += e; });
        }
        return 0;
    }

    // Variable-Projection (VarPro) inner landmark polish:
    // After nonlinear SO(3) pose retraction on long walks, linear Schur dX falls off the curved
    // manifold by O(||dtheta||^2 * depth), causing raw alpha=1.0 to overshoot and backtrack to
    // alpha=0.125. Two parallel 3x3 per-landmark GN steps (~0.2s) snap X_j strictly monotonically
    // onto the retracted poses, unlocking full alpha=1.0 steps along curved global yaw valleys!
    auto polish_landmarks = [&](State &S, const vector<Obs> &cur_obs,
                                const vector<vector<int>> &lm_obs,
                                int loss_mode, double loss_scale, PassWorkspace &ws, int inner_iters = 2) {
        int n_lm = (int)lm_obs.size();
        int nthreads = max(1, cfg.threads);
        const vector<int> lm_bounds = lm_split(cur_obs, lm_obs, nthreads, false);
        const M3 RB0_T = RB0.transpose();
        const M3 Rf2_T = S.R_f2.transpose();
        M3 *R_cw_p = ws.R_cw.data();
        V3 *p_cam_w_p = ws.p_cam_w.data();
        for (int i = 0; i < N; i++) {
            int k = ci[i];
            M3 RiT = S.R[i].transpose();
            M3 RB_flex = RB0 * S.R01[k];
            V3 tB_flex = tB0 + RB0 * S.t01[k];
            int idx_r = 3 * i + rigid_cam;
            R_cw_p[idx_r].noalias() = RB0_T * RiT;
            p_cam_w_p[idx_r].noalias() = S.p[i] + S.R[i] * tB0;
            int idx_f = 3 * i + flex_cam;
            M3 RBf_T = RB_flex.transpose();
            R_cw_p[idx_f].noalias() = RBf_T * RiT;
            p_cam_w_p[idx_f].noalias() = S.p[i] + S.R[i] * tB_flex;
            if (has_cam2) {
                int idx_2 = 3 * i + 2;
                M3 RB2_T; RB2_T.noalias() = Rf2_T * RBf_T;
                V3 tB_2 = tB_flex + RB_flex * S.t_f2;
                R_cw_p[idx_2].noalias() = RB2_T * RiT;
                p_cam_w_p[idx_2].noalias() = S.p[i] + S.R[i] * tB_2;
            }
        }
        auto worker = [&](int tid) {
            int j0 = lm_bounds[tid];
            int j1 = lm_bounds[tid + 1];
            const double z0 = (cam_model == 1) ? 0.02 : 0.05;
            const double z1 = (cam_model == 1) ? 0.10 : 0.20;
            const double dz_c = z1 - z0;
            auto eval_lm_cost = [&](int j, const V3 &Xj) -> double {
                double c_sum = 0.0;
                for (int oidx : lm_obs[j]) {
                    const Obs &o = cur_obs[oidx];
                    int i = o.kf, c = o.cam, k = ci[i];
                    int ic = 3 * i + c;
                    V3 pc = R_cw_p[ic] * (Xj - p_cam_w_p[ic]);
                    double z = pc.z();
                    double f = (c == 2) ? S.foc2 : S.foc[k][c], fy = f * aspect[c];
                    bool behind = (z < z1);
                    double z_eff = z, zn = 0.0;
                    if (behind) {
                        double t = max((z - z1) / dz_c, -40.0);
                        z_eff = z0 + dz_c * exp(t);
                        double u_z = z1 - z;
                        zn = (u_z * u_z) / (z1 * (dz_c + u_z));
                    }
                    double xn = 0.0, yn = 0.0;
                    project_norm_cam(cam_model, cam_dist[c], pc.x(), pc.y(), z_eff, xn, yn);
                    double rx = f * xn + K_fac[c][2] - o.u;
                    double ry = fy * yn + K_fac[c][3] - o.v;
                    double rz = f * zn;
                    double e2 = behind ? (rx * rx + ry * ry + rz * rz) : (rx * rx + ry * ry);
                    double rho, rw;
                    robust_rho_w(e2, loss_mode, loss_scale, rho, rw);
                    c_sum += o.w * rho;
                }
                return c_sum;
            };
            for (int j = j0; j < j1; j++) {
                const auto &olist = lm_obs[j];
                if (olist.size() < 2) continue;
                V3 Xj = S.X[j];
                double c_cur = eval_lm_cost(j, Xj);
                for (int it_in = 0; it_in < inner_iters; it_in++) {
                    M3 Hll = M3::Zero();
                    V3 gl = V3::Zero();
                    for (int oidx : olist) {
                        const Obs &o = cur_obs[oidx];
                        int i = o.kf, c = o.cam, k = ci[i];
                        int ic = 3 * i + c;
                        V3 pc = R_cw_p[ic] * (Xj - p_cam_w_p[ic]);
                        double z = pc.z();
                        double f = (c == 2) ? S.foc2 : S.foc[k][c], fy = f * aspect[c];
                        bool behind = (z < z1);
                        double z_eff = z, dz_eff = 1.0, zn = 0.0, dzn_dz = 0.0;
                        if (behind) {
                            double t = max((z - z1) / dz_c, -40.0);
                            double et = exp(t);
                            z_eff = z0 + dz_c * et;
                            dz_eff = et;
                            double u_z = z1 - z;
                            double denom = dz_c + u_z;
                            zn = (u_z * u_z) / (z1 * denom);
                            dzn_dz = -(u_z * (2.0 * dz_c + u_z)) / (z1 * denom * denom);
                        }
                        double xn = 0.0, yn = 0.0;
                        M23 J_duv_pc;
                        project_norm_cam(cam_model, cam_dist[c], pc.x(), pc.y(), z_eff, xn, yn, &J_duv_pc);
                        V3 r3(f * xn + K_fac[c][2] - o.u, fy * yn + K_fac[c][3] - o.v, f * zn);
                        double e2 = behind ? r3.squaredNorm() : r3.head<2>().squaredNorm();
                        double rho, rw;
                        robust_rho_w(e2, loss_mode, loss_scale, rho, rw);
                        double w = o.w * rw;
                        if (!behind) {
                            M23 Dpc;
                            Dpc.row(0) = f * J_duv_pc.row(0);
                            Dpc.row(1) = fy * J_duv_pc.row(1);
                            M23 Jl; Jl.noalias() = Dpc * R_cw_p[ic];
                            Hll.noalias() += w * (Jl.transpose() * Jl);
                            gl.noalias()  += w * (Jl.transpose() * r3.head<2>());
                        } else {
                            M3 Dpc3 = M3::Zero();
                            Dpc3.row(0) = f * J_duv_pc.row(0); Dpc3(0, 2) *= dz_eff;
                            Dpc3.row(1) = fy * J_duv_pc.row(1); Dpc3(1, 2) *= dz_eff;
                            Dpc3(2, 2) = f * dzn_dz;
                            M3 Jl3; Jl3.noalias() = Dpc3 * R_cw_p[ic];
                            Hll.noalias() += w * (Jl3.transpose() * Jl3);
                            gl.noalias()  += w * (Jl3.transpose() * r3);
                        }
                    }
                    for (int q = 0; q < 3; q++)
                        Hll(q, q) += 1e-6 * max(Hll(q, q), 1e-10) + 1e-12;
                    Eigen::LDLT<M3> ldlt(Hll);
                    if (ldlt.info() != Eigen::Success || ldlt.vectorD().minCoeff() <= 1e-16) break;
                    V3 dX = -ldlt.solve(gl);
                    double dn = dX.norm();
                    if (!dX.allFinite() || dn < 1e-7) break;
                    if (dn > 20.0) dX *= (20.0 / dn);
                    V3 X_try = Xj + dX;
                    double c_try = eval_lm_cost(j, X_try);
                    if (isfinite(c_try) && c_try < c_cur) {
                        Xj = X_try;
                        c_cur = c_try;
                    } else {
                        break;
                    }
                }
                S.X[j] = Xj;
            }
        };
        if (nthreads == 1) worker(0);
        else {
            vector<thread> pool;
            for (int t = 0; t < nthreads; t++) pool.emplace_back(worker, t);
            for (auto &th : pool) th.join();
        }
    };

    // LM Pass Runner (fixed-pattern CSC + O(1) BlockSlotCache + persistent workspace + single symbolic fac!)
    auto run_lm_pass = [&](int pass_id, int max_iters, int loss_mode, double loss_scale,
                           bool freeze_calib, vector<Obs> &cur_obs, bool *converged_out = nullptr) {
        if (converged_out) *converged_out = false;
        auto tp0 = chrono::steady_clock::now();
        auto pre = build_preints(st);
        auto pre1 = build_preints1(st);
        auto imu_W = build_imu_weights(pre, cfg.sigma_g, cfg.sigma_a);
        auto imu1_W = build_imu_weights(pre1, cfg.sigma_g1, cfg.sigma_a1);
        auto lm_obs = build_lm_obs(st.P, cur_obs);
        double t_pre = chrono::duration<double>(chrono::steady_clock::now() - tp0).count();

        auto t_pat0 = chrono::steady_clock::now();
        vector<pair<int, int>> uniq_blocks;
        Eigen::SparseMatrix<double> Smat = build_pattern(cur_obs, lm_obs, freeze_calib, &uniq_blocks);
        FastCSC csc;
        csc.bind(Smat);
        csc.build_block_cache(uniq_blocks);
        vector<int> diag_slots(DIM_RED, -1);
        for (int d = 0; d < DIM_RED; d++) diag_slots[d] = csc.find_slot(d, d);
        int lin_threads = (csc.nnz > 12000000) ? min(max(1, cfg.threads), 6) : max(1, cfg.threads);
        PassWorkspace ws;
        ws.init(lin_threads, csc.nnz, DIM_RED, (int)lm_obs.size(), N, C);
        double t_pat = chrono::duration<double>(chrono::steady_clock::now() - t_pat0).count();

        auto t_sym0 = chrono::steady_clock::now();
#ifdef __APPLE__
        vector<long> col_starts(DIM_RED + 1);
        for (int c = 0; c <= DIM_RED; c++) col_starts[c] = (long)Smat.outerIndexPtr()[c];
        SparseMatrixStructure sp_struct;
        sp_struct.rowCount = DIM_RED;
        sp_struct.columnCount = DIM_RED;
        sp_struct.columnStarts = col_starts.data();
        sp_struct.rowIndices = const_cast<int *>(Smat.innerIndexPtr());
        sp_struct.attributes.kind = SparseSymmetric;
        sp_struct.attributes.triangle = SparseLowerTriangle;
        sp_struct.attributes.transpose = false;
        sp_struct.blockSize = 1;
        SparseSymbolicFactorOptions sym_opts = _SparseDefaultSymbolicFactorOptions;
        sym_opts.orderMethod = SparseOrderAMD;
        SparseOpaqueSymbolicFactorization sym_fac =
            SparseFactor(SparseFactorizationLDLT, sp_struct, sym_opts);
#elif defined(USE_CHOLMOD)
        Eigen::CholmodSupernodalLLT<Eigen::SparseMatrix<double>, Eigen::Lower> solver;
        solver.analyzePattern(Smat);
#else
        Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>, Eigen::Lower, Eigen::AMDOrdering<int>> solver;
        solver.analyzePattern(Smat);
#endif
        double t_sym = chrono::duration<double>(chrono::steady_clock::now() - t_sym0).count();

        double vc = 0, ic = 0, pc = 0;
        double cost = evaluate_and_linearize(st, cur_obs, lm_obs, pre, pre1, imu_W, imu1_W,
                                             loss_mode, loss_scale, freeze_calib, 1e-4, false,
                                             nullptr, nullptr, nullptr, &ws, vc, ic, pc);
        cerr << "PASS " << pass_id << " start: cost=" << fixed << setprecision(1) << cost
             << " (vis=" << vc << " imu=" << ic << " pri=" << pc << ") nnz=" << csc.nnz
             << " blks=" << uniq_blocks.size() << " thr=" << lin_threads
             << " setup=(" << setprecision(2) << t_pre << "+" << t_pat << "+" << t_sym << "s)"
             << " loss=" << (loss_mode == 0 ? "Huber" : "Cauchy") << "(" << setprecision(3) << loss_scale << ")"
             << (freeze_calib ? " [CALIB FROZEN]" : "") << endl;

        double lam = (pass_id >= 2) ? 1e-6 : 1e-4;
        int conv_streak = 0;
        int half_streak = 0;
        bool prev_backtrack = false;
        bool reached_gn = false;
        vector<V3> dl_full(st.P, V3::Zero());
        State cand = st;
        State best_cand = st;
        vector<double> lam_diag(DIM_RED, 0.0);
        for (int it = 0; it < max_iters; it++) {
            // Mid-Pass-0 re-linearization once tm/bg move away from cold-start 0 so lever-arm
            // omega_B(t - tm[0]) and IMU preintegrations are exact to <0.1ms during Pass 0!
            if (pass_id == 0 && !freeze_calib && it == 12 && has_imu1) {
                pre = build_preints(st);
                pre1 = build_preints1(st);
                imu_W = build_imu_weights(pre, cfg.sigma_g, cfg.sigma_a);
                imu1_W = build_imu_weights(pre1, cfg.sigma_g1, cfg.sigma_a1);
                cost = evaluate_and_linearize(st, cur_obs, lm_obs, pre, pre1, imu_W, imu1_W,
                                              loss_mode, loss_scale, freeze_calib, lam, false,
                                              nullptr, nullptr, nullptr, &ws, vc, ic, pc);
                cerr << "  [mid-pass0 preint/arm_v refresh: cost=" << fixed << setprecision(1) << cost
                     << " (vis=" << vc << " imu=" << ic << " [i0=" << last_imu0_cost << " i1=" << last_imu1_cost
                     << "] pri=" << pc << ") tm0=" << setprecision(5) << st.tm[0] << "]" << endl;
            }
            // Empirical-Bayes secondary-IMU (imu1) variance scaling (v4.3):
            if (pass_id == 0 && !freeze_calib && it == 16 && has_imu1) {
                evaluate_and_linearize(st, cur_obs, lm_obs, pre, pre1, imu_W, imu1_W,
                                       loss_mode, loss_scale, freeze_calib, lam, false,
                                       nullptr, nullptr, nullptr, &ws, vc, ic, pc);
                double c0 = last_imu0_cost / max(N - 1, 1);
                double c1 = last_imu1_cost / max(N - 1, 1);
                double ratio = c1 / max(c0, 0.5);
                if (ratio > 1.8) {
                    double sc = clamp(sqrt(ratio), 1.0, 4.0);
                    cfg.sigma_g1 *= sc;
                    cfg.sigma_a1 *= sc;
                    imu1_W = build_imu_weights(pre1, cfg.sigma_g1, cfg.sigma_a1);
                    cost = evaluate_and_linearize(st, cur_obs, lm_obs, pre, pre1, imu_W, imu1_W,
                                                  loss_mode, loss_scale, freeze_calib, lam, false,
                                                  nullptr, nullptr, nullptr, &ws, vc, ic, pc);
                    cerr << "  [IMU1-EB] c0=" << fixed << setprecision(2) << c0
                         << " c1=" << c1 << " ratio=" << ratio
                         << " -> inflated sigma_g1,sigma_a1 by " << sc << "x (new imu=" << setprecision(1) << ic << ")" << endl;
                }
            }
            bool accepted = false;
            double max_pos_step = 0.0;

            for (int tries = 0; tries < 20; tries++) {
                Eigen::VectorXd rhs;
                double vc0, ic0, pc0;
                auto t_l0 = chrono::steady_clock::now();
                cost = evaluate_and_linearize(st, cur_obs, lm_obs, pre, pre1, imu_W, imu1_W,
                                              loss_mode, loss_scale, freeze_calib, lam, true,
                                              &csc, Smat.valuePtr(), &rhs, &ws, vc0, ic0, pc0);
                double t_lin = chrono::duration<double>(chrono::steady_clock::now() - t_l0).count();

                double *vp = Smat.valuePtr();
                for (int d = 0; d < DIM_RED; d++) {
                    int sl = diag_slots[d];
                    double dm = max(vp[sl], 1e-10);
                    double add = lam * dm + 1e-14;
                    lam_diag[d] = add;
                    vp[sl] += add;
                }
                auto t_f0 = chrono::steady_clock::now();
                Eigen::VectorXd dx(DIM_RED);
                bool fac_ok = false;
#ifdef __APPLE__
                SparseMatrix_Double sp_mat = {sp_struct, vp};
                SparseOpaqueFactorization_Double num_fac = SparseFactor(sym_fac, sp_mat);
                if (num_fac.status == SparseStatusOK) {
                    DenseVector_Double b_vec = {DIM_RED, rhs.data()};
                    DenseVector_Double x_vec = {DIM_RED, dx.data()};
                    SparseSolve(num_fac, b_vec, x_vec);
                    fac_ok = dx.allFinite();
                }
                SparseCleanup(num_fac);
#else
                solver.factorize(Smat);
                if (solver.info() == Eigen::Success) {
                    dx = solver.solve(rhs);
                    fac_ok = dx.allFinite();
                }
#endif
                double t_fac = chrono::duration<double>(chrono::steady_clock::now() - t_f0).count();
                if (!fac_ok) {
                    if (cfg.diag) cerr << "    [diag it=" << it << " try=" << tries << " fac_FAIL lam=" << lam << "]\n";
                    lam = min(lam * 10.0, 1e8);
                    continue;
                }

                // Reduced pose/calib quadratic model reduction (excludes clipped far-landmark lm_pred
                // which previously depressed tr_rho and caused lam to bounce up mid-convergence)
                double dx_lam_dx = 0.0;
                for (int d = 0; d < DIM_RED; d++) dx_lam_dx += lam_diag[d] * dx[d] * dx[d];
                double pred_red = 0.5 * (rhs.dot(dx) + dx_lam_dx);
                double lin_res = -1.0;
                if (cfg.diag) {
                    Eigen::VectorXd Sdx = Eigen::VectorXd::Zero(DIM_RED);
                    const int *op = Smat.outerIndexPtr();
                    const int *ip = Smat.innerIndexPtr();
                    for (int c = 0; c < DIM_RED; c++) {
                        double xc = dx[c];
                        for (int k = op[c]; k < op[c + 1]; k++) {
                            int r = ip[k];
                            double v = vp[k];
                            Sdx[r] += v * xc;
                            if (r != c) Sdx[c] += v * dx[r];
                        }
                    }
                    lin_res = (Sdx - rhs).norm() / max(1.0, rhs.norm());
                }

                if (rhs.dot(dx) <= 0.0) {
                    if (cfg.diag) cerr << "    [diag it=" << it << " try=" << tries << " non_descent lam=" << lam << "]\n";
                    lam = min(lam * 5.0, 1e8);
                    continue;
                }

                auto t_ls0 = chrono::steady_clock::now();
                compute_lm_step(dx, ws, dl_full);

                // Backtracking line search along exact Gauss-Newton/LM direction (dx, dl_full)
                static constexpr double ALPHAS[] = {1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125};
                double best_cost = cost, best_vc = vc0, best_ic = ic0, best_pc = pc0;
                double best_alpha = 0.0;
                bool found_step = false;
                for (double alpha : ALPHAS) {
                    apply_step_into(st, dx, dl_full, freeze_calib, alpha, cand);
                    double vc1, ic1, pc1;
                    double new_cost = evaluate_and_linearize(cand, cur_obs, lm_obs, pre, pre1, imu_W, imu1_W,
                                                             loss_mode, loss_scale, freeze_calib, lam,
                                                             false, nullptr, nullptr, nullptr, &ws,
                                                             vc1, ic1, pc1);
                    bool needs_vp = (!isfinite(new_cost) || new_cost >= best_cost ||
                                     (alpha == 1.0 && (cost - new_cost) / max(pred_red, 1e-12) < 0.20));
                    if (alpha >= 0.25 && needs_vp) {
                        polish_landmarks(cand, cur_obs, lm_obs, loss_mode, loss_scale, ws, 2);
                        new_cost = evaluate_and_linearize(cand, cur_obs, lm_obs, pre, pre1, imu_W, imu1_W,
                                                          loss_mode, loss_scale, freeze_calib, lam,
                                                          false, nullptr, nullptr, nullptr, &ws,
                                                          vc1, ic1, pc1);
                    }
                    if (cfg.diag && alpha == 1.0 && (it < 15 || !(isfinite(new_cost) && new_cost < cost))) {
                        double max_dl = 0.0; int n_clip = 0;
                        for (int j = 0; j < st.P; j++) {
                            double dl = (cand.X[j] - st.X[j]).norm();
                            if (dl > max_dl) max_dl = dl;
                            if (dl > 49.9) n_clip++;
                        }
                        double mdp = 0.0;
                        for (int i = 0; i < N; i++) mdp = max(mdp, (cand.p[i] - st.p[i]).norm());
                        cerr << "    [diag it=" << it << " try=" << tries
                             << " lam=" << scientific << setprecision(2) << lam
                             << " lin_res=" << lin_res << " pred=" << pred_red
                             << " act=" << (cost - new_cost)
                             << " dvis=" << (vc1 - vc0) << " dimu=" << (ic1 - ic0) << " dpri=" << (pc1 - pc0)
                             << fixed << setprecision(4) << " mdp=" << mdp << " mdl=" << max_dl
                             << " clip=" << n_clip << "]\n";
                    }
                    if (isfinite(new_cost) && new_cost < best_cost) {
                        best_cost = new_cost;
                        best_vc = vc1; best_ic = ic1; best_pc = pc1;
                        std::swap(best_cand, cand);
                        best_alpha = alpha;
                        found_step = true;
                        double act_red_a = cost - new_cost;
                        double tr_rho_a = act_red_a / max(alpha * pred_red, 1e-12);
                        if (alpha == 1.0 && tr_rho_a < 0.05) continue;
                        break;
                    } else if (found_step) {
                        break;
                    }
                }
                double t_ls = chrono::duration<double>(chrono::steady_clock::now() - t_ls0).count();
                if (it == 0 && tries == 0) {
                    cerr << "  [timing it0: lin=" << fixed << setprecision(2) << t_lin
                         << "s fac=" << t_fac << "s ls=" << t_ls << "s]" << endl;
                }
                if (found_step) {
                    double act_red = cost - best_cost;
                    double rel = act_red / max(cost, 1.0);
                    double tr_rho = act_red / max(best_alpha * pred_red, 1e-12);
                    max_pos_step = 0.0;
                    for (int i = 0; i < N; i++)
                        max_pos_step = max(max_pos_step, (best_cand.p[i] - st.p[i]).norm());
                    std::swap(st, best_cand);
                    cost = best_cost;
                    vc = best_vc; ic = best_ic; pc = best_pc;
                    // Standard LM damping on full step; nudge lam up on deep backtracks (a <= 0.25)
                    // or sustained a == 0.50 stalls (prevents 260-iter frozen-lam plateaus on 2_1/2_2/3_3).
                    if (best_alpha == 1.0) {
                        half_streak = 0;
                        double shrink = prev_backtrack ? 0.50 : 0.25;
                        if (tr_rho > 0.20) lam = max(lam * shrink, 1e-14);
                        else if (tr_rho > 0.02) lam = max(lam * 0.65, 1e-14);
                        prev_backtrack = false;
                    } else if (best_alpha <= 0.25) {
                        half_streak = 0;
                        prev_backtrack = true;
                        lam = min(lam * 2.0, 1e8);
                    } else {
                        half_streak++;
                        prev_backtrack = true;
                        if (half_streak >= 3) {
                            lam = min(max(lam * 4.0, 1e-8), 1e8);
                            half_streak = 0;
                        }
                    }
                    accepted = true;
                    if (it % 10 == 0 || rel < 5e-6 || best_alpha < 1.0 || it == max_iters - 1) {
                        cerr << "  it " << setw(2) << it << " cost=" << fixed << setprecision(1) << cost
                             << " (vis=" << vc << " imu=" << ic << " pri=" << pc << ")"
                             << " max_dp=" << setprecision(4) << max_pos_step
                             << " rel=" << scientific << setprecision(2) << rel
                             << " rho=" << fixed << setprecision(2) << tr_rho
                             << " lam=" << scientific << lam << fixed;
                        if (best_alpha < 1.0) cerr << " a=" << setprecision(4) << best_alpha;
                        cerr << endl;
                    }
                    if (lam <= 1e-10 || (it >= 15 && lam <= 1e-7) || (pass_id >= 2 && it >= 4 && lam <= 1e-8)) reached_gn = true;
                    double dp_tol = (pass_id == 0) ? 2.0e-3 : 5e-4;
                    bool small_step = (reached_gn && lam <= 1e-4 && (it >= 12 || (pass_id >= 2 && it >= 6)) &&
                                       ((best_alpha == 1.0 && ((max_pos_step < dp_tol && rel < 3e-5) ||
                                                               (pass_id == 0 && lam <= 1e-12 && max_pos_step < 2.0e-3 && rel < 3.0e-4) ||
                                                               (pass_id >= 2 && max_pos_step < 5.0e-4 && rel < 1.0e-5) ||
                                                               (rel < 3e-6 && max_pos_step < 1.5e-3))) ||
                                        (pass_id == 0 && it >= 15 && max_pos_step < 5.0e-3 && rel < 4.0e-4) ||
                                        (pass_id == 0 && it >= 25 && max_pos_step < 5.0e-2 && rel < 2.0e-4) ||
                                        (pass_id == 0 && it >= 25 && rel < 1.5e-5) ||
                                        (pass_id == 0 && it >= 55 && max_pos_step < 5.0e-2 && rel < 8.0e-5) ||
                                        (pass_id >= 1 && it >= 25 && rel < 3.0e-6 && max_pos_step < 5.0e-3) ||
                                        (rel < 5e-7 && max_pos_step < 1.0e-2)));
                    conv_streak = small_step ? (conv_streak + 1) : 0;
                    int req_streak = (pass_id == 0 || pass_id >= 2) ? 2 : 3;
                    if (conv_streak >= req_streak) {
                        cerr << "  converged at it " << it << " max_dp=" << fixed << setprecision(4)
                             << max_pos_step << " rel=" << scientific << setprecision(2) << rel << fixed << endl;
                        if (converged_out) *converged_out = true;
                        it = max_iters;
                    }
                    if (lam > 1e3 && rel < 1e-8) {
                        cerr << "  settled(damped) at it " << it << " rel=" << scientific << setprecision(2) << rel << fixed << endl;
                        it = max_iters;
                    }
                    break;
                } else {
                    lam = min(lam * 5.0, 1e8);
                }
            }
            if (!accepted) {
                cerr << "  it " << it << " LM stalled at cost=" << fixed << setprecision(1) << cost << endl;
                break;
            }
        }
#ifdef __APPLE__
        SparseCleanup(sym_fac);
#endif
        double sec = chrono::duration<double>(chrono::steady_clock::now() - tp0).count();
        cerr << "PASS " << pass_id << " done in " << fixed << setprecision(1) << sec << "s"
             << " | tm=[" << setprecision(5) << st.tm[0] << "," << st.tm[1] << "]"
             << " | mg_diag=[" << st.mg[0] << "," << st.mg[4] << "," << st.mg[8] << "]"
             << " | f0_mean=" << setprecision(2) << ([&]() {
                    double s = 0; for (auto &v : st.foc) s += v[0]; return s / C;
                })()
             << " f1_mean=" << ([&]() {
                    double s = 0; for (auto &v : st.foc) s += v[1]; return s / C;
                })()
             << " | imu_dw=(a:" << last_imu_acc_dw << ",g:" << last_imu_gyr_dw << ")";
        if (has_imu1) {
            cerr << " | imu0=" << fixed << setprecision(1) << last_imu0_cost
                 << "(g:" << last_imu0_g << ",a:" << last_imu0_a << ")"
                 << " imu1=" << last_imu1_cost
                 << "(g:" << last_imu1_g << ",a:" << last_imu1_a << ")";
        } else {
            cerr << " | imu0=" << fixed << setprecision(1) << last_imu0_cost
                 << "(g:" << last_imu0_g << ",a:" << last_imu0_a << ")";
        }
        cerr << " | pri=(b:" << setprecision(1) << last_pri_bias
             << ",e:" << last_pri_extr << ",f:" << last_pri_foc << ",gl:" << last_pri_gl << ")" << endl;
        return ic;
    };

    // ==================== PASS 0: Full Joint Huber Optimization ====================
    // Never freeze calibration prematurely before joint pose+calib convergence!
    run_lm_pass(0, cfg.max_iters_p0, 0, cfg.huber_px, false, obs);
    // NOTE (v5.1): Disabled global AUTO_NI_CAUCHY here — with exact 9x9 Forster covariance,
    // switching ALL intervals to Cauchy accel downweighted 99.8% of walking accel factors and
    // destroyed global gravity/scale on 1_4, 5_5, 5_6, 5_7. Per-interval CABIN_MASK still
    // applies relaxed Cauchy accel strictly inside detected moving-cabin segments!

    // ==================== Outlier Pruning & Adaptive Cauchy Scale ====================
    double cauchy_scale = 1.0;
    {
        vector<double> errs;
        errs.reserve(obs.size());
        vector<Obs> kept;
        kept.reserve(obs.size());
        vector<int> cnt(st.P, 0);
        for (const auto &o : obs) {
            int i = o.kf, c = o.cam, k = ci[i];
            V3 pb = st.R[i].transpose() * (st.X[o.lm] - st.p[i]);
            V3 p0 = RB0.transpose() * (pb - tB0);
            V3 p_flex = (c == rigid_cam) ? p0 : (st.R01[k].transpose() * (p0 - st.t01[k]));
            V3 pc = (c == 2) ? (st.R_f2.transpose() * (p_flex - st.t_f2)) : p_flex;
            double z_min = (cam_model == 1) ? 0.05 : 0.1;
            if (pc.z() <= z_min || pc.norm() > 500.0) continue;
            if (cam_model == 1 && atan2(hypot(pc.x(), pc.y()), pc.z()) > 1.48) continue;
            double f = (c == 2) ? st.foc2 : st.foc[k][c], fy = f * aspect[c];
            double xn = 0.0, yn = 0.0;
            project_norm_cam(cam_model, cam_dist[c], pc.x(), pc.y(), pc.z(), xn, yn);
            double e = hypot(f * xn + K_fac[c][2] - o.u,
                             fy * yn + K_fac[c][3] - o.v);
            if (isfinite(e)) errs.push_back(e);
            if (isfinite(e) && e <= cfg.outlier_px) {
                kept.push_back(o);
                cnt[o.lm]++;
            }
        }
        if (errs.size() > 100) {
            size_t mid = errs.size() / 2;
            nth_element(errs.begin(), errs.begin() + mid, errs.end());
            double med = errs[mid];
            cauchy_scale = clamp(2.3849 * med / sqrt(2.0 * log(2.0)), 0.50, 1.50);
            cerr << "PRUNE median_err=" << fixed << setprecision(3) << med
                 << "px -> adaptive Cauchy=" << cauchy_scale << "px";
        }
        vector<Obs> final_obs;
        final_obs.reserve(kept.size());
        for (const auto &o : kept) {
            if (cnt[o.lm] >= 2) final_obs.push_back(o);
        }
        cerr << " | removed " << (obs.size() - final_obs.size())
             << ", remaining " << final_obs.size() << endl;
        obs = std::move(final_obs);
    }

    // ==================== PASS 1: Adaptive Cauchy + Reintegrated IMU ====================
    int p1_iters = min(cfg.max_iters_p1, (n_cabin_kfs > 0) ? 70 : 40);
    if (p1_iters > 0) run_lm_pass(1, p1_iters, 1, cauchy_scale, false, obs);

    // ==================== Exact Schur Complement Marginalization Save ====================
    if (!cfg.marg_save_path.empty() && cfg.marg_drop_kfs > 0 && cfg.marg_drop_kfs < N) {
        if (has_imu1 || has_cam2) { cerr << "marg_save unsupported with imu1/cam2\n"; return 8; }
        const int D_drop = cfg.marg_drop_kfs;
        const int k_hi = min(N, D_drop + cfg.marg_keep_max);
        const int c_keep = ci[D_drop];
        vector<uint8_t> lm_has_drop(st.P, 0);
        for (const auto &o : obs) {
            if (o.kf < D_drop) lm_has_drop[o.lm] = 1;
        }
        vector<Obs> m_obs;
        m_obs.reserve(obs.size() / 4);
        vector<int> m_cnt(st.P, 0);
        for (const auto &o : obs) {
            if (lm_has_drop[o.lm] && o.kf < k_hi) {
                m_obs.push_back(o);
                m_cnt[o.lm]++;
            }
        }
        vector<Obs> m_obs_clean;
        m_obs_clean.reserve(m_obs.size());
        for (const auto &o : m_obs) {
            if (m_cnt[o.lm] >= 2) m_obs_clean.push_back(o);
        }
        auto m_lm_obs = build_lm_obs(st.P, m_obs_clean);
        auto pre_m = build_preints(st);
        auto pre1_m = build_preints1(st);
        auto imu_Wm = build_imu_weights(pre_m, cfg.sigma_g, cfg.sigma_a);
        auto imu1_Wm = build_imu_weights(pre1_m, cfg.sigma_g1, cfg.sigma_a1);
        vector<pair<int, int>> uniq_m;
        Eigen::SparseMatrix<double> Sm = build_pattern(m_obs_clean, m_lm_obs, false, &uniq_m);
        FastCSC csc_m; csc_m.bind(Sm); csc_m.build_block_cache(uniq_m);
        PassWorkspace ws_m;
        ws_m.init(max(1, cfg.threads), csc_m.nnz, DIM_RED, (int)m_lm_obs.size(), N, C);
        Eigen::VectorXd rhs_m;
        double vcm, icm, pcm;
        int m_loss = (p1_iters > 0) ? 1 : 0;
        double m_scale = (p1_iters > 0) ? max(cauchy_scale, 0.75) : cfg.huber_px;
        evaluate_and_linearize(st, m_obs_clean, m_lm_obs, pre_m, pre1_m, imu_Wm, imu1_Wm,
                               m_loss, m_scale, false, 1e-12, true,
                               &csc_m, Sm.valuePtr(), &rhs_m, &ws_m, vcm, icm, pcm,
                               D_drop, c_keep);
        // Identify kept KFs >= D_drop actually touched by old prior, IMU[D_drop-1->D_drop], or m_obs_clean
        vector<uint8_t> kf_touched(N, 0);
        kf_touched[D_drop] = 1;
        for (const auto &o : m_obs_clean) if (o.kf >= D_drop) kf_touched[o.kf] = 1;
        if (marg_prior.active) {
            for (int ki : marg_prior.kf_idx) if (ki >= D_drop) kf_touched[ki] = 1;
        }
        vector<int> m_idx, r_idx;
        for (int i = 0; i < D_drop; i++)
            for (int q = 0; q < 9; q++) m_idx.push_back(kf_pose_off(i) + q);
        for (int k = 0; k < c_keep; k++)
            for (int q = 0; q < 14; q++) m_idx.push_back(ch_bg_off(k) + q);
        vector<int> kept_kfs;
        for (int i = D_drop; i < N; i++) {
            if (kf_touched[i]) {
                kept_kfs.push_back(i);
                for (int q = 0; q < 9; q++) r_idx.push_back(kf_pose_off(i) + q);
            }
        }
        for (int q = 0; q < 14; q++) r_idx.push_back(ch_bg_off(c_keep) + q);
        for (int q = 0; q < 20; q++) r_idx.push_back(MG_OFF + q);
        const int dm = (int)m_idx.size();
        const int dr = (int)r_idx.size();
        vector<int> g2pos(DIM_RED, -1);
        for (int a = 0; a < dm; a++) g2pos[m_idx[a]] = a;
        for (int a = 0; a < dr; a++) g2pos[r_idx[a]] = dm + a;
        Eigen::MatrixXd H_full = Eigen::MatrixXd::Zero(dm + dr, dm + dr);
        Eigen::VectorXd g_full = Eigen::VectorXd::Zero(dm + dr);
        for (int a = 0; a < dm; a++) g_full[a] = -rhs_m[m_idx[a]];
        for (int a = 0; a < dr; a++) g_full[dm + a] = -rhs_m[r_idx[a]];
        const int *op = Sm.outerIndexPtr();
        const int *ip = Sm.innerIndexPtr();
        const double *vp = Sm.valuePtr();
        for (int c_ = 0; c_ < DIM_RED; c_++) {
            int pc_ = g2pos[c_];
            if (pc_ < 0) continue;
            for (int kk = op[c_]; kk < op[c_ + 1]; kk++) {
                int r_ = ip[kk];
                int pr_ = g2pos[r_];
                if (pr_ < 0) continue;
                double val = vp[kk];
                H_full(pr_, pc_) = val;
                if (pr_ != pc_) H_full(pc_, pr_) = val;
            }
        }
        auto zero_r = [&](int local_off, int dim_b) {
            int pos = dm + local_off;
            for (int q = 0; q < dim_b; q++) {
                H_full.row(pos + q).setZero();
                H_full.col(pos + q).setZero();
                g_full[pos + q] = 0.0;
            }
        };
        const int r_ch0 = 9 * (int)kept_kfs.size();
        if (!cfg.enable_stereo_flex) zero_r(r_ch0 + 6, 6);
        if (!cfg.enable_focal) zero_r(r_ch0 + 12, 2);
        const int r_gl0 = r_ch0 + 14;
        if (!cfg.enable_gyro_mat) zero_r(r_gl0, 9);
        if (!cfg.enable_acc_cal) zero_r(r_gl0 + 9, 9);
        if (!cfg.enable_time) zero_r(r_gl0 + 18, 2);

        Eigen::MatrixXd Hmm = 0.5 * (H_full.topLeftCorner(dm, dm) + H_full.topLeftCorner(dm, dm).transpose());
        Eigen::MatrixXd Hrm = H_full.bottomLeftCorner(dr, dm);
        Eigen::MatrixXd Hrr = 0.5 * (H_full.bottomRightCorner(dr, dr) + H_full.bottomRightCorner(dr, dr).transpose());
        Eigen::VectorXd gm = g_full.head(dm);
        Eigen::VectorXd gr = g_full.tail(dr);

        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es_m(Hmm);
        double max_ev_m = max(1e-12, es_m.eigenvalues().maxCoeff());
        double tol_m = 1e-12 * max_ev_m;
        Eigen::VectorXd inv_ev_m = Eigen::VectorXd::Zero(dm);
        for (int a = 0; a < dm; a++) {
            if (es_m.eigenvalues()[a] > tol_m) inv_ev_m[a] = 1.0 / es_m.eigenvalues()[a];
        }
        Eigen::MatrixXd Vm = es_m.eigenvectors();
        Eigen::MatrixXd Hmm_pinv = Vm * inv_ev_m.asDiagonal() * Vm.transpose();
        Eigen::MatrixXd Hp = Hrr - Hrm * Hmm_pinv * Hrm.transpose();
        Hp = 0.5 * (Hp + Hp.transpose());
        Eigen::VectorXd gp = gr - Hrm * (Hmm_pinv * gm);

        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es_p(Hp);
        double max_ev_p = max(1e-12, es_p.eigenvalues().maxCoeff());
        double tol_p = 1e-12 * max_ev_p;
        Eigen::VectorXd ev_p = Eigen::VectorXd::Zero(dr);
        Eigen::VectorXd b_p = es_p.eigenvectors().transpose() * gp;
        double c0_p = 0.0;
        for (int a = 0; a < dr; a++) {
            double ev = es_p.eigenvalues()[a];
            if (ev > tol_p) {
                ev_p[a] = ev;
                c0_p += 0.5 * (b_p[a] * b_p[a]) / ev;
            } else {
                b_p[a] = 0.0;
            }
        }
        Hp = es_p.eigenvectors() * ev_p.asDiagonal() * es_p.eigenvectors().transpose();
        Hp = 0.5 * (Hp + Hp.transpose());
        gp = es_p.eigenvectors() * b_p;

        MargPrior out_mp;
        out_mp.active = true;
        out_mp.n_kf = (int)kept_kfs.size();
        out_mp.kf_idx = kept_kfs;
        out_mp.R0.resize(out_mp.n_kf);
        out_mp.p0.resize(out_mp.n_kf);
        out_mp.v0.resize(out_mp.n_kf);
        for (int a = 0; a < out_mp.n_kf; a++) {
            int ki = kept_kfs[a];
            out_mp.R0[a] = st.R[ki];
            out_mp.p0[a] = st.p[ki];
            out_mp.v0[a] = st.v[ki];
        }
        out_mp.bg0 = st.bg[c_keep];
        out_mp.ba0 = st.ba[c_keep];
        out_mp.R01_0 = st.R01[c_keep];
        out_mp.t01_0 = st.t01[c_keep];
        out_mp.foc0 = st.foc[c_keep];
        out_mp.mg0 = st.mg;
        out_mp.ar0 = st.ar;
        out_mp.sc0 = st.sc;
        out_mp.tm0 = st.tm;
        out_mp.dim = dr;
        out_mp.c0 = c0_p;
        out_mp.H = Hp;
        out_mp.g = gp;
        if (!save_marg_prior(cfg.marg_save_path, out_mp)) return 9;
        cerr << "MARG_SAVE drop=" << D_drop << " keep_kfs=" << out_mp.n_kf
             << " dim=" << dr << " m_obs=" << m_obs_clean.size()
             << " c_keep=" << c_keep << " ev_max=" << scientific << setprecision(2) << max_ev_p
             << fixed << " -> " << cfg.marg_save_path << endl;
    }

    // ==================== Track Recovery for Pass 2 ====================
    if (!cands.empty() && cfg.max_iters_p2 > 0) {
        // Group candidate observations by cand_tid
        unordered_map<int, vector<int>> groups;
        for (int idx = 0; idx < (int)cands.size(); idx++)
            groups[cands[idx].tid].push_back(idx);
        int added_lm = 0, added_obs = 0;
        for (const auto &kv : groups) {
            const auto &idxs = kv.second;
            if (idxs.size() < 2) continue;
            // Triangulate via least-squares ray intersection in converged calibrated poses
            M3 A = M3::Zero();
            V3 b = V3::Zero();
            for (int idx : idxs) {
                const auto &co = cands[idx];
                if (n_cabin_kfs > 0 && cabin_kf[co.kf]) continue;
                int i = co.kf, c = co.cam, k = ci[i];
                double f = (c == 2) ? st.foc2 : st.foc[k][c], fy = f * aspect[c];
                V3 ray_c = unproject_cam(cam_model, cam_dist[c], co.u, co.v,
                                         f, fy, K_fac[c][2], K_fac[c][3]);
                M3 RBc = (c == rigid_cam) ? RB0 : ((c == 2) ? M3(RB0 * st.R01[k] * st.R_f2) : M3(RB0 * st.R01[k]));
                V3 tBc = (c == rigid_cam) ? tB0 : ((c == 2) ? V3(tB0 + RB0 * (st.t01[k] + st.R01[k] * st.t_f2)) : V3(tB0 + RB0 * st.t01[k]));
                V3 orig = st.p[i] + st.R[i] * tBc;
                V3 dir = (st.R[i] * RBc * ray_c).normalized();
                M3 Pm = M3::Identity() - dir * dir.transpose();
                A += Pm;
                b += Pm * orig;
            }
            Eigen::SelfAdjointEigenSolver<M3> eig(A);
            if (eig.eigenvalues()[0] < 1e-4 * max(eig.eigenvalues()[2], 1e-9)) continue;
            V3 X = A.ldlt().solve(b);
            if (!X.allFinite()) continue;

            vector<int> good;
            for (int idx : idxs) {
                const auto &co = cands[idx];
                if (n_cabin_kfs > 0 && cabin_kf[co.kf]) continue;
                int i = co.kf, c = co.cam, k = ci[i];
                V3 pb = st.R[i].transpose() * (X - st.p[i]);
                V3 p0 = RB0.transpose() * (pb - tB0);
                V3 p_flex = (c == rigid_cam) ? p0 : (st.R01[k].transpose() * (p0 - st.t01[k]));
                V3 pc = (c == 2) ? (st.R_f2.transpose() * (p_flex - st.t_f2)) : p_flex;
                double z_min = (cam_model == 1) ? 0.08 : 0.2;
                if (pc.z() <= z_min || pc.norm() > 200.0) continue;
                if (cam_model == 1 && atan2(hypot(pc.x(), pc.y()), pc.z()) > 1.48) continue;
                double f = (c == 2) ? st.foc2 : st.foc[k][c], fy = f * aspect[c];
                double xn = 0.0, yn = 0.0;
                project_norm_cam(cam_model, cam_dist[c], pc.x(), pc.y(), pc.z(), xn, yn);
                double e = hypot(f * xn + K_fac[c][2] - co.u,
                                 fy * yn + K_fac[c][3] - co.v);
                if (isfinite(e) && e <= cfg.recover_px) good.push_back(idx);
            }
            if ((int)good.size() >= 2) {
                int lm_id = st.P++;
                st.X.push_back(X);
                for (int idx : good) {
                    const auto &co = cands[idx];
                    obs.push_back({co.kf, co.cam, lm_id, co.u, co.v, kf_vis_scale[co.kf]});
                }
                added_lm++;
                added_obs += (int)good.size();
            }
        }
        cerr << "RECOVER added " << added_lm << " landmarks (" << added_obs << " obs)" << endl;
    }

    // ==================== PASS 2: Frozen-Calib Precision Refinement ====================
    if (cfg.max_iters_p2 > 0) {
        run_lm_pass(2, cfg.max_iters_p2, 1, cauchy_scale, true, obs);
    }

    // ==================== Export Converged Keyframes + Calibration Diagnostics ====================
    // Rotate converged poses/velocities back into original VIO world frame (R_grav_align^T)
    {
        M3 R_un = R_grav_align.transpose();
        ofstream os(out_prefix + "_kf.txt");
        os << setprecision(12);
        for (int i = 0; i < N; i++) {
            M3 R_out = R_un * st.R[i];
            V3 p_out = R_un * st.p[i];
            Q q(R_out);
            q.normalize();
            os << llround(times[i] * 1e9) << " "
               << p_out.x() << " " << p_out.y() << " " << p_out.z() << " "
               << q.x() << " " << q.y() << " " << q.z() << " " << q.w() << "\n";
        }
    }
    {
        M3 R_un = R_grav_align.transpose();
        ofstream os(out_prefix + "_vel.txt");
        os << setprecision(12);
        for (int i = 0; i < N; i++)
            os << llround(times[i] * 1e9) << " " << (R_un * st.v[i]).transpose() << "\n";
    }
    {
        ofstream os(out_prefix + "_calib.txt");
        os << setprecision(10);
        os << "g " << st.g.transpose() << "\n";
        os << "tm " << st.tm.transpose() << "\n";
        os << "mg " << st.mg.transpose() << "\n";
        os << "ar " << st.ar.transpose() << "\n";
        os << "sc " << st.sc.transpose() << "\n";
        if (has_imu1) {
            os << "tm1 " << st.tm1.transpose() << "\n";
            os << "mg1 " << st.mg1.transpose() << "\n";
            os << "ar1 " << st.ar1.transpose() << "\n";
            os << "sc1 " << st.sc1.transpose() << "\n";
        }
        for (int k = 0; k < C; k++) {
            V3 dr01_deg = logSO3(R01_fac.transpose() * st.R01[k]) * (180.0 / M_PI);
            os << "chunk " << k << " bg " << st.bg[k].transpose()
               << " ba " << st.ba[k].transpose()
               << " dr01_deg " << dr01_deg.transpose()
               << " B " << st.t01[k].norm()
               << " f " << st.foc[k].transpose() << "\n";
        }
    }

    if (!cfg.save_calib_path.empty()) {
        ofstream sc(cfg.save_calib_path);
        sc << setprecision(15);
        for (int q = 0; q < 9; q++) sc << st.mg[q] << " ";
        for (int q = 0; q < 3; q++) sc << st.ar[q] << " ";
        for (int q = 0; q < 6; q++) sc << st.sc[q] << " ";
        for (int q = 0; q < 2; q++) sc << st.tm[q] << " ";
        for (int q = 0; q < 3; q++) sc << st.bg[C - 1][q] << " ";
        for (int q = 0; q < 3; q++) sc << st.ba[C - 1][q] << " ";
        for (int r = 0; r < 3; r++) for (int c_ = 0; c_ < 3; c_++) sc << st.R01[C - 1](r, c_) << " ";
        for (int q = 0; q < 3; q++) sc << st.t01[C - 1][q] << " ";
        sc << st.foc[C - 1][0] << " " << st.foc[C - 1][1] << "\n";
    }

    double total_s = chrono::duration<double>(chrono::steady_clock::now() - t_prog0).count();
    cerr << "FLEX_VIBA finished in " << fixed << setprecision(1) << total_s << "s -> "
         << out_prefix << "_kf.txt" << endl;
    return 0;
}
