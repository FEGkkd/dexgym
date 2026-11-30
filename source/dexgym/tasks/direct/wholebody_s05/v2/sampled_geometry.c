/* Exact native MuJoCo distances for a batch of integrated or proposed poses. */
#include <math.h>
#include <mujoco/mujoco.h>
#include <omp.h>
#include <stddef.h>

typedef struct {
    const mjModel *model;
    mjData **workers;
    int count;
} S05Sampler;

static void sample_geometry(const S05Sampler *sampler, const int *address, const int *pair,
                            const double *radius, int pair_count, int joints, int rows,
                            const float *pose, int static_check, int bounded_penetration,
                            double minimum_gap, float *result) {
    const mjModel *model = sampler->model;
    const double cap = .005;
    #pragma omp parallel for num_threads(sampler->count) schedule(static)
    for (int row = 0; row < rows; ++row) {
        mjData *data = sampler->workers[omp_get_thread_num()];
        double min_gap = cap;
        double valid = 1;
        for (int axis = 0; axis < joints; ++axis) {
            const float value = pose[(size_t)row * joints + axis];
            if (!isfinite(value)) valid = 0;
            data->qpos[address[axis]] = value;
        }
        if (!valid) {
            result[2 * row] = NAN;
            result[2 * row + 1] = 0;
            continue;
        }
        mj_kinematics(model, data);
        mj_comPos(model, data);
        for (int i = 0; i < pair_count; ++i) {
            const int a = pair[2*i], b = pair[2*i+1];
            const mjtNum *x = data->geom_xpos + 3*a;
            const mjtNum *y = data->geom_xpos + 3*b;
            const double dx = x[0]-y[0], dy = x[1]-y[1], dz = x[2]-y[2];
            const double norm_sq = dx*dx + dy*dy + dz*dz;
            if (!isfinite(norm_sq) || !isfinite(radius[i])) {
                min_gap = NAN;
                break;
            }
            const double reach = cap + radius[i];
            const int is_plane = model->geom_type[a] == mjGEOM_PLANE ||
                                 model->geom_type[b] == mjGEOM_PLANE;
            if (!is_plane && norm_sq > reach * reach) continue;
            const double gap = mj_geomDistance(model, data, a, b, cap, NULL);
            if (!isfinite(gap)) {
                min_gap = NAN;
                break;
            }
            min_gap = fmin(min_gap, gap);
        }
        if (isfinite(min_gap)) {
            mj_collision(model, data);
            for (int i = 0; i < data->ncon; ++i) {
                const mjContact *contact = data->contact + i;
                if (!isfinite(contact->dist)) {
                    min_gap = NAN;
                    valid = 0;
                    break;
                }
                if (bounded_penetration) {
                    min_gap = fmin(min_gap, contact->dist);
                    continue;
                }
                if (static_check && contact->dist < -1e-9) {
                    valid = 0;
                    break;
                }
                if (!static_check && contact->dist <= -.001) {
                    const double gap = mj_geomDistance(model, data, contact->geom[0],
                                                       contact->geom[1], cap, NULL);
                    if (!isfinite(gap) || fmin(gap, (float)gap) <= -.001) {
                        valid = 0;
                        break;
                    }
                }
            }
        } else {
            valid = 0;
        }
        if (bounded_penetration && min_gap < minimum_gap) valid = 0;
        result[2 * row] = (float)min_gap;
        result[2 * row + 1] = (float)valid;
    }
}

void s05_geometry(const S05Sampler *sampler, const int *address, const int *pair,
                  const double *radius, int pair_count, int joints, int rows,
                  const float *pose, int static_check, float *result) {
    sample_geometry(sampler, address, pair, radius, pair_count, joints, rows,
                    pose, static_check, 0, 0., result);
}

void s05_geometry_bounded(const S05Sampler *sampler, const int *address, const int *pair,
                          const double *radius, int pair_count, int joints, int rows,
                          const float *pose, double minimum_gap, float *result) {
    sample_geometry(sampler, address, pair, radius, pair_count, joints, rows,
                    pose, 0, 1, minimum_gap, result);
}
