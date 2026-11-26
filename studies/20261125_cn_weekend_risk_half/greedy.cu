// Each warp follows all holdings of one book under one of the 24 policies.
enum {
  PRICE,
  DELTA,
  WIDTH,
  UNITS,
  SD,
  ADV,
  LIMIT,
  MID,
  MOVE,
  CARRY,
  FLAGS,
  COUNT,
  DAILY,
  GAP,
  FIELDS
};
extern "C" __global__ void pack(const double *src, const int *ids, double *dst,
                                int names, int days, int stocks, int padded,
                                int books) {
  int ix = blockIdx.x * blockDim.x + threadIdx.x;
  if (ix >= books * days * FIELDS * padded)
    return;
  int slot = ix % padded, col = ix / padded, book = col / (days * FIELDS);
  dst[ix] =
      slot < stocks
          ? src[(col % (days * FIELDS)) * names + ids[book * stocks + slot]]
          : 0.;
}
extern "C" __global__ void packcov(const double *src, const int *ids,
                                   double *dst, int names, int weeks, int n,
                                   int pad, int books) {
  int ix = blockIdx.x * blockDim.x + threadIdx.x;
  if (ix >= books * weeks * n * pad)
    return;
  int b = ix / (weeks * n * pad), w = ix / (n * pad) % weeks, j = ix / pad % n,
      k = ix % pad;
  dst[ix] =
      k < n ? src[(w * names + ids[b * n + j]) * names + ids[b * n + k]] : 0.;
}
__device__ double sumwarp(double x) {
  for (int d = 16; d; d /= 2)
    x += __shfl_xor_sync(0xffffffff, x, d);
  return x;
}
__device__ double rounded(double q, double h, double units) {
  if (q == 0.)
    return 0.;
  double lots = floor(fabs(q) * units / 100. + 0.5);
  if (q < 0.)
    lots = -fmin(lots, floor(h * units / 100. + 1e-9));
  return 100. * lots / units;
}
#ifdef DAILY_BETA
#include "overlay.cuh"
#define EXTRA_ARGS , const double *beta, double *metrics, int frozen, int live
#define FORWARD_ARGS , beta, metrics, frozen, live
#else
#define EXTRA_ARGS
#define FORWARD_ARGS
#endif
template <int S>
__device__ void simulate(const double *data, const double *cov,
                         const int *phase, const int *week, double *cash,
                         float *overnight, int days, int n, int nw EXTRA_ARGS) {
  constexpr int pad = 32 * S;
  int lane = threadIdx.x & 31,
      r = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, b = blockIdx.y;
#ifdef MODULE96
#ifdef SIZE_LIMIT_GRID
  constexpr int policies = 36;
  const int max_pct[] = {0, 10, 25, 50, 75, 100};
  const int variants[] = {28, 24, 0, 25, 26, 27};
  int cell = frozen;
  int max_orders = n * max_pct[r / 6] / 100;
  bool weekend_check = max_orders > 0, beta_on = r % 6 != 0;
  BetaLimit<S> limit(beta + b*n,n,lane,variants[r % 6]);
  int selected_total = 0, filled_local = 0, cap_hits = 0;
#elif defined(MARKET_BETA_ONLY)
  constexpr int policies = 48;
  int cell = 2 * r + 1;
#else
  constexpr int policies = 96;
  int cell = r;
#endif
  int a = (cell / 4) % 3, period = 5 * (1 + cell / 24);
  bool stagger = (cell / 12) % 2;
#ifndef SIZE_LIMIT_GRID
  bool weekend_check = (cell / 2) % 2, beta_on = cell % 2;
  BetaLimit<S> limit(beta + b*n,n,lane,0);
#endif
#else
#ifdef DAILY_BETA
  constexpr int policies = 29;
  if (r >= policies) return;
  int rule = r < 24 ? r : frozen;
  BetaLimit<S> limit(beta + b*n,n,lane,r);
#else
  constexpr int policies = 24;
  int rule = r;
#endif
  int a = rule / 2 % 3, pi = rule / 6, period = 5 * (1 + pi), arm = rule % 2;
  constexpr bool weekend_check = true, beta_on = true;
#endif
#ifndef SIZE_LIMIT_GRID
  int max_orders = n / 2;
#endif
  double h[S] = {}, lastpx[S] = {}, lastgoal[S] = {}, cost = 0., impact = 0.,
         fund = 0., stock = 0.;
  bool opened[S] = {}, retry[S] = {};
  int offset[S];
  for (int s = 0; s < S; s++) {
    int i = 32 * s + lane;
#ifdef MODULE96
    offset[s] = stagger && i < n ? phase[b * n + i] % period : 0;
#else
    offset[s] = i < n ? phase[((b * 4 + pi) * 2 + arm) * n + i] : 0;
#endif
  }
  for (int t = 0; t < days; t++) {
    const double *row = data + (b * days + t) * FIELDS * pad + lane;
    int w = week[t];
    double ord[S], extra[S], dx[S], x[S], proj[S], diag[S];
    bool turn[S];
#ifdef SIZE_LIMIT_GRID
    bool selected[S] = {};
    int selected_today = 0;
#endif
    for (int s = 0; s < S; s++) {
      const double *p = row + 32 * s;
      int f = (int)p[FLAGS * pad];
      bool final = f & 4, signal = f & 2;
      double goal = p[DELTA * pad], width = p[WIDTH * pad], mid = p[MID * pad];
      if (isfinite(mid) && mid > 0. && isfinite(goal)) {
        lastpx[s] = mid;
        lastgoal[s] = goal;
      }
      if (final)
        lastgoal[s] = 0.;
      turn[s] = signal && !final && opened[s] &&
                (((int)p[COUNT * pad] + offset[s]) % period == 0 || retry[s]);
      double base = 0., test = 0.;
      if (signal) {
        if (final)
          base = -h[s];
        else if (!opened[s] || turn[s]) {
          double band = !opened[s] || a == 0 ? 0. : (a == 1 ? 0.05 : width);
          base = rounded(fmin(fmax(h[s], goal - band), goal + band) - h[s],
                         h[s], p[UNITS * pad]);
        } else if (w >= 0 && weekend_check) {
#ifdef MODULE96
          width = a == 0 ? 0. : (a == 1 ? 0.05 : width);
#endif
          test = rounded(fmin(fmax(h[s], goal - width), goal + width) - h[s],
                         h[s], p[UNITS * pad]);
        }
      }
      ord[s] = base;
      extra[s] = test;
      dx[s] = test * lastpx[s];
      x[s] = (h[s] + base - lastgoal[s]) * lastpx[s];
    }
    if (w >= 0 && weekend_check) {
      const double *mat = cov + (b * nw + w) * n * pad;
      for (int s = 0; s < S; s++) {
        proj[s] = 0.;
        int i = 32 * s + lane;
        diag[s] = i < n ? mat[i * pad + i] : 0.;
      }
      for (int j = 0; j < n; j++) {
        double xj = __shfl_sync(0xffffffff, x[j / 32], j % 32);
        for (int s = 0; s < S; s++)
          proj[s] += mat[j * pad + lane + 32 * s] * xj;
      }
      for (int round = 0; round < max_orders; round++) {
        double best = 0.;
        int idx = pad;
        for (int s = 0; s < S; s++) {
          double score = -dx[s] * (2. * proj[s] + dx[s] * diag[s]);
          if (score > best) {
            best = score;
            idx = 32 * s + lane;
          }
        }
        for (int d = 16; d; d /= 2) {
          double other = __shfl_xor_sync(0xffffffff, best, d);
          int j = __shfl_xor_sync(0xffffffff, idx, d);
          if (other > best || (other == best && j < idx)) {
            best = other;
            idx = j;
          }
        }
        if (best <= 0.)
          break;
#ifdef SIZE_LIMIT_GRID
        selected_today++;
#endif
        double step = __shfl_sync(0xffffffff, dx[idx / 32], idx % 32);
        for (int s = 0; s < S; s++) {
          int i = 32 * s + lane;
          proj[s] += mat[idx * pad + i] * step;
          if (i == idx) {
            ord[s] = extra[s];
            dx[s] = 0.;
#ifdef SIZE_LIMIT_GRID
            selected[s] = true;
#endif
          }
        }
      }
#ifdef SIZE_LIMIT_GRID
      selected_total += selected_today;
      cap_hits += selected_today == max_orders;
#endif
    }
#ifdef DAILY_BETA
    if (beta_on && t < live) limit.adjust(row,h,ord);
#endif
    double overnight_pnl = 0.;
    for (int s = 0; s < S; s++) {
      const double *p = row + 32 * s;
      int f = (int)p[FLAGS * pad];
      if (f & 2) {
        double q = ord[s];
        bool blocked = q * p[LIMIT * pad] > 0.;
        retry[s] = turn[s] && blocked;
        if (q != 0. && !blocked) {
#ifdef SIZE_LIMIT_GRID
          filled_local += selected[s];
#endif
          double value = fabs(q) * p[PRICE * pad],
                 part = sqrt(value * 3000000. / p[ADV * pad] + 1e-10);
          cost += value * (q > 0. ? 0.0002 : 0.0007);
          impact +=
              value * (0.2 * p[SD * pad] * part * fmin(1., part / sqrt(0.001)));
          h[s] += q;
          opened[s] = true;
        }
      }
      if (f & 1) {
        fund += h[s] * p[CARRY * pad];
        stock += h[s] * p[MOVE * pad];
      }
      if (w >= 0)
        overnight_pnl += (h[s] - p[DAILY * pad]) * p[GAP * pad];
    }
#if defined(DAILY_BETA) && (!defined(MODULE96) || defined(SIZE_LIMIT_GRID))
    if (t < live) limit.measure(row,h,n);
#endif
    if (w >= 0) {
      overnight_pnl = sumwarp(overnight_pnl);
      if (lane == 0)
        overnight[(b * policies + r) * nw + w] =
            (float)(overnight_pnl * (10000. / n));
    }
  }
  double left = 0.;
  for (int s = 0; s < S; s++)
    left += fabs(h[s]);
  cost = sumwarp(cost);
  impact = sumwarp(impact);
  fund = sumwarp(fund);
  stock = sumwarp(stock);
  left = sumwarp(left);
#ifdef SIZE_LIMIT_GRID
  double filled = sumwarp(filled_local);
#endif
  if (lane == 0) {
    double *o = cash + (b * policies + r) * 4;
#if defined(DAILY_BETA) && !defined(MODULE96)
    limit.save(metrics + (b * policies + r) * 3);
#endif
#ifdef SIZE_LIMIT_GRID
    double *outstats = metrics + (b * policies + r) * 5;
    outstats[0] = selected_total;
    outstats[1] = filled;
    outstats[2] = cap_hits;
    outstats[3] = limit.triggers;
    outstats[4] = limit.total_abs_gap;
#endif
    o[0] = cost;
    o[1] = impact;
    o[2] = fund;
    o[3] = left < 1e-8 ? stock : nan("");
  }
}
#define ENTRY(name, s)                                                         \
  extern "C" __global__ void name(const double *t, const double *c,            \
                                  const int *p, const int *w, double *out,     \
                                  float *o, int d, int n, int nw EXTRA_ARGS) { \
    simulate<s>(t, c, p, w, out, o, d, n, nw FORWARD_ARGS);                    \
  }
ENTRY(sim50, 2)
ENTRY(sim100, 4)
