// A warp replays one book and one rule. Each lane keeps up to four stock positions.
enum { PRICE, DELTA, WIDTH, UNITS, SD, ADV, LIMIT, MID, MOVE, CARRY, FLAGS, FIELDS };
extern "C" __global__ void pack(const double *src, const int *ids, double *dst, int names, int days,
                                int stocks, int padded, int books) {
    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    if (ix >= books * days * FIELDS * padded)
        return;
    int slot = ix % padded, col = ix / padded, book = col / (days * FIELDS);
    dst[ix] = slot < stocks ? src[(col % (days * FIELDS)) * names + ids[book * stocks + slot]] : 0.;
}

__device__ double warp_sum(double x) {
    for (int offset = 16; offset; offset /= 2)
        x += __shfl_xor_sync(0xffffffff, x, offset);
    return x;
}

template <int SLOTS>
__device__ void run(const double *tape, const double *beta, const int *masks, double *out, int days,
                    int stocks, int first_rule) {
    int lane = threadIdx.x & 31, rule = first_rule + blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    int book = blockIdx.y, list = rule % 4, weekend = (rule / 4) % 2;
    int action = (rule / 8) % 3, calendar = rule / 24, padded = SLOTS * 32;
    double held[SLOTS] = {}, weight[SLOTS], cost = 0., impact = 0., finance = 0., pnl = 0.;
    bool started[SLOTS] = {}, retry[SLOTS] = {}, member[SLOTS];
#pragma unroll
    for (int s = 0; s < SLOTS; s++) {
        int slot = lane + 32 * s, ix = book * stocks + slot;
        weight[s] = slot < stocks ? beta[ix] : 0.;
        member[s] = slot < stocks && (masks[ix] & (1 << list));
    }
    for (int t = 0; t < days; t++) {
        const double *row = tape + ((book * days + t) * FIELDS * padded) + lane;
        double x[SLOTS], goal[SLOTS], dest[SLOTS], up = 0., down = 0.;
        int flags[SLOTS];
        bool due[SLOTS];
#pragma unroll
        for (int s = 0; s < SLOTS; s++) {
            const double *p = row + 32 * s;
            int f = (int)p[FLAGS * padded];
            flags[s] = f;
            bool final = f & 4, signal = f & 2;
            double g = final ? 0. : p[DELTA * padded], h = held[s], d = h;
            bool turn = signal && !final && started[s] && ((f & (1 << (5 + calendar))) || retry[s]);
            due[s] = turn;
            if (signal) {
                if (final || !started[s])
                    d = g;
                else if (turn || ((f & 8) && member[s])) {
                    if (action == 0)
                        d = g;
                    else {
                        double w = action == 1 ? 0.05 : p[WIDTH * padded];
                        d = fmin(fmax(h, g - w), g + w);
                    }
                } else if (weekend && (f & 16)) {
                    double w = p[WIDTH * padded];
                    d = fmin(fmax(h, g - w), g + w);
                }
            }
            goal[s] = g;
            dest[s] = d;
            x[s] = signal && d != g ? (g - d) * p[MID * padded] * weight[s] : 0.;
            up += fmax(0., x[s]);
            down += fmax(0., -x[s]);
        }
        up = warp_sum(up);
        down = warp_sum(down);
        double net = up - down;
        bool triggered = fabs(net) > 0.015 * stocks;
        double fraction = triggered ? fmin(1., (fabs(net) - 0.0075 * stocks) / (net > 0. ? up : down)) : 0.;
#pragma unroll
        for (int s = 0; s < SLOTS; s++) {
            int f = flags[s];
            if (!(f & 1))
                continue;
            const double *p = row + 32 * s;
            double h = held[s];
            if (f & 2) {
                double d = dest[s];
                if (triggered && x[s] * net > 0.)
                    d += fraction * (goal[s] - d);
                double order = d - h;
                if (order != 0. && !(f & 4)) {
                    double units = p[UNITS * padded];
                    double lots = floor(fabs(order) * units / 100. + 0.5);
                    if (order < 0.)
                        lots = -fmin(lots, floor(h * units / 100. + 1e-9));
                    order = 100. * lots / units;
                }
                bool blocked = order * p[LIMIT * padded] > 0.;
                retry[s] = due[s] && blocked;
                if (order != 0. && !blocked) {
                    double value = fabs(order) * p[PRICE * padded];
                    cost += value * (order > 0. ? 0.0002 : 0.0007);
                    double part = sqrt(value * 3000000. / p[ADV * padded] + 1e-10);
                    impact += value * (0.2 * p[SD * padded] * part * fmin(1., part / sqrt(0.001)));
                    h += order;
                    held[s] = h;
                    started[s] = true;
                }
            }
            pnl += h * p[MOVE * padded];
            finance += h * p[CARRY * padded];
        }
    }
    double left = 0.;
#pragma unroll
    for (int s = 0; s < SLOTS; s++)
        left += fabs(held[s]);
    cost = warp_sum(cost);
    impact = warp_sum(impact);
    finance = warp_sum(finance);
    pnl = warp_sum(pnl);
    left = warp_sum(left);
    if (lane == 0) {
        double *o = out + (book * 144 + rule) * 4;
        o[0] = cost;
        o[1] = impact;
        o[2] = finance;
        o[3] = left < 1e-8 ? pnl : nan("");
    }
}
#define ENTRY(NAME, S)                                                                                       \
    extern "C" __global__ void NAME(const double *t, const double *b, const int *m, double *o, int d, int n, \
                                    int r) {                                                                 \
        run<S>(t, b, m, o, d, n, r);                                                                         \
    }
ENTRY(risk50, 2)
ENTRY(risk100, 4)
