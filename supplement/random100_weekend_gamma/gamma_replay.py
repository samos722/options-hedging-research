"""CPU replay for the paired weekend ranking. Cash flows are in per-contract notional units."""
import numpy as np
from numba import njit, prange


@njit(inline="always")
def rounded(q, held, units):
    if q == 0:
        return 0.
    lots = np.floor(abs(q) * units / 100. + .5)
    if q < 0:
        lots = -min(lots, np.floor(held * units / 100. + 1e-9))
    return 100. * lots / units


@njit(inline="always")
def bottom_three(path):
    a, b, c = -1, -1, -1
    low, mid, high = np.inf, np.inf, np.inf
    for k in range(60):
        v = path[k]
        if v < high:
            if v < mid:
                if v < low:
                    a, b, c = k, a, b
                    low, mid, high = v, low, mid
                else:
                    b, c = k, b
                    mid, high = v, mid
            else:
                c, high = k, v
    return a, b, c, low + mid + high


@njit
def select(path, ret, step, extra, orders, chosen, cap, fee):
    n = len(orders)
    upper = np.empty(n)
    trial = np.empty(60)
    count = 0
    for _ in range(cap):
        a, b, c, old = bottom_three(path)
        # The old tail is one admissible triple. It bounds each new bottom-three sum from above.
        first, largest = -1, 0.
        for j in range(n):
            upper[j] = step[j] * (ret[j,a] + ret[j,b] + ret[j,c]) - 3. * fee[j]
            if upper[j] > largest:
                first, largest = j, upper[j]
        if first < 0:
            break
        best, win = 0., -1
        for q in range(n+1):
            j = first if q == 0 else q-1
            if (q > 0 and j == first) or upper[j] <= best + 1e-15:
                continue
            for k in range(60):
                trial[k] = path[k] + step[j] * ret[j,k]
            _, _, _, new = bottom_three(trial)
            score = new - old - 3. * fee[j]
            if score > best + 1e-15 or (score == best and score > 0 and j < win):
                best, win = score, j
        if win < 0:
            break
        for k in range(60):
            path[k] += step[win] * ret[win,k]
        orders[win], chosen[win] = extra[win], True
        step[win], fee[win] = 0., 0.
        count += 1
    return count


@njit
def select_variance(path, ret, step, extra, orders, chosen, cap):
    # Independent validation against archived delta-variance ranking.
    n, k = ret.shape
    count = 0
    for _ in range(cap):
        best, win = 0., -1
        centered_path = path - path.mean()
        for i in range(n):
            if step[i] == 0:
                continue
            inc = step[i] * ret[i]
            inc -= inc.mean()
            score = -(inc * (2. * centered_path + inc)).sum()
            if score > best:
                best, win = score, i
        if win < 0:
            break
        path += step[win] * ret[win]
        orders[win], chosen[win], step[win] = extra[win], True, 0.
        count += 1
    return count


@njit
def replay(data, rr, gamma_path, option_gap, week, phase, beta, live, cap, mode):
    days, n = data.shape[:2]
    h = np.zeros(n)
    seen = np.zeros(n, np.bool_)
    retry = seen.copy()
    mid = np.zeros(n)
    goal = np.zeros(n)
    orders, extra, step, gap, fee = [np.zeros(n) for _ in range(5)]
    turn, chosen = seen.copy(), seen.copy()
    raw = np.zeros(4)
    we = np.zeros((len(rr),6))
    for t in range(days):
        w = week[t]
        for i in range(n):
            p = data[t,i]
            flags = int(p[10])
            signal, final = (flags & 2) != 0, (flags & 4) != 0
            if np.isfinite(p[7]) and p[7] > 0 and np.isfinite(p[1]):
                mid[i], goal[i] = p[7], p[1]
            if final:
                goal[i] = 0.
            turn[i] = signal and not final and seen[i] and ((int(p[11])+phase[i])%15==0 or retry[i])
            orders[i], extra[i], fee[i], chosen[i] = 0.,0.,0.,False
            if signal:
                if final:
                    orders[i] = -h[i]
                elif not seen[i]:
                    orders[i] = rounded(p[1]-h[i],h[i],p[3])
                else:
                    q = rounded(min(max(h[i],p[1]-p[2]), p[1]+p[2])-h[i],h[i],p[3])
                    if turn[i]:
                        orders[i] = q
                    elif w>=0:
                        extra[i] = q
                        if q != 0.:
                            v = abs(q)*mid[i]
                            part = np.sqrt(v*3e6/p[5]+1e-10)
                            fee[i] = v*((.0002 if q>0 else .0007)+.2*p[4]*part*min(1.,part/np.sqrt(.001)))
            step[i] = extra[i]*mid[i]
        if w>=0:
            path = np.zeros(60) if mode != 1 else gamma_path[w].copy()
            for i in range(n):
                x = (h[i]+orders[i]-goal[i])*mid[i]
                for k in range(60):
                    path[k] += x*rr[w,i,k]
            if mode==2:
                picked = select_variance(path,rr[w],step,extra,orders,chosen,cap)
            else:
                picked = select(path,rr[w],step,extra,orders,chosen,cap,fee)
            we[w,2] = picked
        if t<live:
            up,down = 0.,0.
            for i in range(n):
                p = data[t,i]
                flags = int(p[10])
                gap[i] = (p[1]-h[i]-orders[i])*p[7]*beta[i] if flags&2 and not flags&4 else 0.
                up += max(0.,gap[i])
                down += max(0.,-gap[i])
            net = up-down
            if abs(net)>n*.015:
                frac = min(1.,(abs(net)-n*.0075)/(up if net>0 else down))
                for i in range(n):
                    if gap[i]*net>0:
                        orders[i] = rounded(orders[i]+frac*(data[t,i,1]-(h[i]+orders[i])),h[i],data[t,i,3])
        for i in range(n):
            p = data[t,i]
            f = int(p[10])
            if f&2:
                q=orders[i]
                blocked = q*p[6]>0
                retry[i]=turn[i] and blocked
                if q != 0 and not blocked:
                    v=abs(q)*p[0]
                    part=np.sqrt(v*3e6/p[5]+1e-10)
                    raw[0]+=v*(.0002 if q>0 else .0007)
                    raw[1]+=v*.2*p[4]*part*min(1.,part/np.sqrt(.001))
                    h[i]+=q
                    seen[i]=True
                    if w>=0 and chosen[i]:
                        we[w,3]+=1.
            if f&1:
                raw[2]+=h[i]*p[9]
                raw[3]+=h[i]*p[8]
            if w>=0:
                we[w,0]+=(h[i]-p[12])*p[13]
                we[w,1]+=h[i]*p[13]
        if w>=0:
            we[w,0]*=10000/n
            we[w,1]=(we[w,1]+option_gap[w])*10000/n
    assert np.max(np.abs(h))<1e-8
    return raw,we


@njit(parallel=True)
def batch(data, returns, gamma, marks, week, phase, beta, live, ids, caps, modes):
    B,n=ids.shape
    W,K=len(returns),len(caps)
    raw=np.empty((B,K,4))
    weekly=np.empty((B,K,W,4),np.float32)
    for b in prange(B):
        tape=np.empty((len(data),n,14))
        hist=np.empty((W,n,60))
        gam=np.zeros((W,60))
        mark=np.zeros(W)
        for i in range(n):
            j=ids[b,i]
            tape[:,i,:]=data[:,j,:]
            hist[:,i,:]=returns[:,j,:]
            gam+=gamma[:,j,:]
            mark+=marks[:,j]
        for arm in range(K):
            parts,ws=replay(tape,hist,gam,mark,week,phase[ids[b]],beta[ids[b]],live,caps[arm],modes[arm])
            raw[b,arm]=parts
            weekly[b,arm]=ws[:,:4]
    return raw,weekly
