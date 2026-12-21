// Scan in training priority order. NumPy still projects the selected points.
// Build without fast-math or contraction (see r3_depth_fast.py).
#include <cfenv>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

#ifdef __FAST_MATH__
#error "Projection requires strict IEEE arithmetic"
#endif
#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT __attribute__((visibility("default")))
#endif

namespace {
constexpr int target = 1024;
constexpr int first = 65536;

// BLAS may use fused multiply-add in R @ corrected. Near a strict ROI
// boundary, defer to the original matrix operation with its original shape.
inline bool ambiguous(double distance, double scale, const double* row) {
    constexpr double guard = 32 * std::numeric_limits<double>::epsilon();
    return std::abs(distance) <= guard * scale &&
           ((row[0] != 0) + (row[1] != 0) + (row[2] != 0) > 1);
}

inline bool in_image(double p, double size) {
    // np.rint(-.5) is zero. At the far tie the even neighbour is in
    // bounds exactly when the dimension is odd.
    return p >= -.5 && (p < size - .5 ||
                         (p == size - .5 && (static_cast<int64_t>(size) & 1)));
}

// Clip a metric depth interval to a linear half-space m*d + b >= 0.
struct Range {
    double lo, hi;
    void clip(double m, double b) {
        if (m > 0) lo = std::max(lo, -b/m);
        else if (m < 0) hi = std::min(hi, -b/m);
        else if (b < 0) hi = -1;
    }
};
}

// Set conservative inner and outer intervals once per calibration. The exact
// scan below handles the gap. Only apply this shortcut in the well-scaled
// camera domain, with a large guard relative to double arithmetic error.
extern "C" EXPORT void r3_ranges_v1(
        int n, uint16_t* lo, uint16_t* hi, uint16_t* yeslo, uint16_t* yeshi,
        const double* rays, const double* params) {
    const double* t = params;
    const double* abc = t + 3;
    const double* rot = abc + 3;
    const double* offset = rot + 9;
    const double* roi = offset + 3;
    const double* zlim = roi + 3;
    const double* k = zlim + 2;
    for (int j = 0; j < 23; ++j) if (std::abs(params[j]) > 10) return;
    for (int j = 0; j < 6; ++j) if (std::abs(k[j]) > 1e5) return;
    for (int i = 0; i < n; ++i) {
        if (hi[i] > 10000 || lo[i] > hi[i] || !hi[i]) continue;
        const double r[] = {rays[i], rays[1LL*n+i], rays[2LL*n+i]};
        if (std::max({std::abs(r[0]), std::abs(r[1]), std::abs(r[2])}) > 10) continue;
        Range outer{.001*std::max<int>(lo[i], 1), .001*hi[i]};
        Range inner = outer;
        if (std::min(r[2]*outer.lo, r[2]*outer.hi) + t[2] < .01) continue;
        // f(d) = a + (b*x(d)+c*y(d))/z(d) is a ratio of affine
        // functions. With positive z its extrema occur at the endpoints.
        auto factor = [&](double d) {
            return abc[0] + (abc[1]*(r[0]*d+t[0]) + abc[2]*(r[1]*d+t[1]))
                             / (r[2]*d+t[2]);
        };
        const double f0 = factor(outer.lo), f1 = factor(outer.hi);
        const double low = std::min(f0, f1), high = std::max(f0, f1);
        if (low < .5 || high > 2.) continue;
        // A necessary bound uses the least restrictive threshold. A
        // sufficient bound uses the most restrictive, with strict margins.
        auto above = [&](double m, double b, double a, double c) {
            constexpr double eps = 1e-6;
            outer.clip(m, b - std::min(a,c) + eps);
            inner.clip(m, b - std::max(a,c) - eps);
        };
        auto within = [&](double m, double b, double lower, double upper) {
            above(m, b, lower*low, lower*high);
            above(-m, -b, -upper*low, -upper*high);
        };
        within(r[2], t[2], zlim[0], zlim[1]);
        for (int j = 0; j < 3; ++j) {
            const double* row = rot + 3*j;
            auto dot = [&](const double* v) {
                return row[0]*v[0] + row[1]*v[1] + row[2]*v[2];
            };
            within(dot(r), dot(t), -roi[j]-offset[j], roi[j]-offset[j]);
        }
        for (int j = 0; j < 2; ++j) {
            // -0.5 < focal*x/z + center < size-0.5. Defer pixel ties.
            const double a = k[2+j] + .5, b = k[4+j] - a;
            above(k[j]*r[j]+a*r[2], k[j]*t[j]+a*t[2], 0, 0);
            above(-k[j]*r[j]+b*r[2], -k[j]*t[j]+b*t[2], 0, 0);
        }
        if (outer.lo > outer.hi) { hi[i] = 0; continue; }
        lo[i] = std::max(lo[i], static_cast<uint16_t>(std::floor(1000*outer.lo)));
        hi[i] = std::min(hi[i], static_cast<uint16_t>(std::ceil(1000*outer.hi)));
        if (inner.lo <= inner.hi) {
            yeslo[i] = static_cast<uint16_t>(std::ceil(1000*inner.lo));
            yeshi[i] = static_cast<uint16_t>(std::floor(1000*inner.hi));
        }
    }
}

extern "C" EXPORT int r3_scan_v2(
        int n, const uint16_t* depth, const int32_t* order,
        const uint16_t* lo, const uint16_t* hi,
        const uint16_t* yeslo, const uint16_t* yeshi, const double* rays,
        const double* params, int32_t* selected, int32_t* scanned) {
    // See _params in the adapter. The rays are three consecutive rows.
    const double* t = params;
    const double* abc = t + 3;
    const double* rot = abc + 3;
    const double* offset = rot + 9;
    const double* roi = offset + 3;
    const double* zlim = roi + 3;
    const double* k = zlim + 2;  // fx, fy, cx, cy, width, height
    int count = 0;
    constexpr int errors = FE_OVERFLOW | FE_INVALID | FE_DIVBYZERO;
    std::feclearexcept(errors);
    int i = 0;
    for (; i < n; ++i) {
        // If the prefix fails, continue it exactly once. Never stop at the
        // 1024th hit: both valid_count and late errors are observable.
        if (i == first && count >= target) break;
        const uint16_t raw = depth[order[i]];
        if (raw == 0 || raw < lo[i] || raw > hi[i]) continue;
        if (raw >= yeslo[i] && raw <= yeshi[i]) {
            if (count < target) selected[count] = i;
            ++count;
            continue;
        }
        const double d = raw * .001;
        const double z = rays[2LL*n+i] * d + t[2];
        if (z <= 0) continue;
        const double x = rays[i] * d + t[0];
        const double y = rays[1LL*n+i] * d + t[1];
        const double factor = abc[0] + (abc[1]*x + abc[2]*y) / z;
        // Negative result codes ask Python to reproduce exception precedence.
        if (!(factor > 0) || !std::isfinite(factor)) return -1;
        const double cz = z / factor;
        if (!(cz > zlim[0] && cz < zlim[1])) continue;
        const double cx = x / factor, cy = y / factor;
        const double scale = std::abs(cx) + std::abs(cy) + cz;
        bool inside = true;
        for (int j = 0; j < 3; ++j) {
            const double* r = rot + 3*j;
            const double coord = r[0]*cx + r[1]*cy + r[2]*cz + offset[j];
            const double margin = roi[j] - std::abs(coord);
            if (ambiguous(margin, scale + std::abs(offset[j]), r)) return -1;
            if (!(margin > 0)) {
                inside = false;
                break;
            }
        }
        if (!inside) continue;
        if (!in_image(x*k[0]/z + k[2], k[4]) ||
            !in_image(y*k[1]/z + k[3], k[5])) continue;
        if (count < target) selected[count] = i;
        ++count;
    }
    *scanned = i;
    if (std::fetestexcept(errors)) return -1;
    return count;
}
