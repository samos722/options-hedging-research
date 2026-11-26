// All lanes in a warp represent one book and the same policy.
template <int S> struct BetaLimit {
  static constexpr int pad = S * 32;
  double weight[S], threshold, target;
  double triggers = 0., total_abs_gap = 0., total_sq_gap = 0.;

  __device__ BetaLimit(const double *beta, int stocks, int lane, int variant) {
    double fraction = variant == 24 ? 0.0075 : variant == 25 ? 0.03 : 0.015;
    threshold = variant == 28 ? 1e100 : stocks * fraction;
    target = threshold * (variant == 26 ? 0. : variant == 27 ? 1. : 0.5);
    for (int s = 0; s < S; ++s) {
      int i = lane + 32 * s;
      weight[s] = i < stocks ? beta[i] : 0.;
    }
  }

  __device__ double gap(const double *p, double position, int s) {
    int f = (int)p[FLAGS * pad];
    return (f & 2) && !(f & 4)
               ? (p[DELTA * pad] - position) * p[MID * pad] * weight[s]
               : 0.;
  }
  __device__ void adjust(const double *row, const double (&held)[S],
                         double (&order)[S]) {
    double x[S], up = 0., down = 0.;
    for (int s = 0; s < S; ++s) {
      x[s] = gap(row + 32 * s, held[s] + order[s], s);
      up += fmax(x[s], 0.);
      down += fmax(-x[s], 0.);
    }
    up = sumwarp(up);
    down = sumwarp(down);
    double net = up - down;
    if (fabs(net) <= threshold)
      return;
    triggers += 1.;
    double fraction = fmin(1., (fabs(net) - target) / (net > 0. ? up : down));
    for (int s = 0; s < S; ++s) {
      if (x[s] * net <= 0.)
        continue;
      const double *p = row + 32 * s;
      double planned = held[s] + order[s];
      order[s] = rounded(order[s] + fraction * (p[DELTA * pad] - planned),
                         held[s], p[UNITS * pad]);
    }
  }
  __device__ void measure(const double *row, const double (&held)[S], int n) {
    double net = 0.;
    for (int s = 0; s < S; ++s)
      net += gap(row + 32 * s, held[s], s);
    net = sumwarp(net) / n;
    total_abs_gap += fabs(net);
    total_sq_gap += net * net;
  }
  __device__ void save(double *out) {
    out[0] = triggers;
    out[1] = total_abs_gap;
    out[2] = total_sq_gap;
  }
};
