"""Predicted risk and turnover for an ETF overlay clipped at zero before trading."""
import numpy as np


def moments(cov, cross, funds):
    n = len(cov)
    sigma = np.sqrt(cov.diagonal())
    gamma = np.exp(-.5*(.5*sigma*np.sqrt(30))**2)/(np.sqrt(2*np.pi*30)*n*sigma)
    W = gamma[:,None]*cov*gamma[None,:]
    projection = np.linalg.solve(funds, cross.T)
    omega = projection @ W @ projection.T
    etf_sd = np.sqrt(np.maximum(omega.diagonal(),0.))
    scale = np.outer(etf_sd, etf_sd)
    rho = np.clip(np.divide(omega, scale, out=np.zeros_like(omega), where=scale>0), -1., 1.)
    Q = scale*(np.sqrt(np.maximum(1-rho*rho,0.))+(np.pi-np.arccos(rho))*rho)/(2*np.pi)
    return (np.sum(cov*W), np.sum(funds*omega), np.sum(funds*Q),
            np.dot(gamma,sigma), etf_sd.sum(), projection)


def choose_long_only(cov, cross, funds, n, budget):
    assert len(cov) == n
    a, b, d, stock_move, etf_move, proj = moments(cov, cross, funds)
    candidates = [(0., -1, 0., 0.)]
    for h in [2,5,10]:
        mult = 1e8*10*(h-1)/2
        gap = a-budget**2/mult
        alpha = 0.
        if gap > 0:
            if b <= 0 or d <= 0:
                continue
            minimum = min(1., b/(2*d))
            if gap-b*minimum+d*minimum**2 > 1e-20:
                continue
            alpha = 2*gap/(b+np.sqrt(max(0.,b*b-4*d*gap)))
        var = a-b*alpha+d*alpha**2
        sd = np.sqrt(max(0., mult*var))
        if alpha>1+1e-12 or sd>budget+1e-9:
            continue
        saving = 1e4*(10/h)*np.sqrt(2/np.pi)*(
            .0005*(h-np.sqrt(h))*stock_move
            -.0001*.5*alpha*(h-1+np.sqrt(h-1))*etf_move)
        candidates.append((saving,-h,-alpha,sd))
    saving, neg_h, neg_alpha, sd = max(candidates)
    return -neg_h,-neg_alpha,sd,saving,-neg_alpha*proj


def check():
    rng = np.random.default_rng(173)
    # Three stocks and two correlated funds with unconstrained weights of mixed sign.
    mix = np.array([[1,.4,-.1,.3,.5],[-.2,.5,.4,.1,-.6],[.6,-.3,.7,.3,.2],
                    [.7,.4,.1,.2,.1],[-.3,.8,.05,.2,.3]])*.015
    joint = mix@mix.T
    c, cross, f = joint[:3,:3],joint[:3,3:],joint[3:,3:]
    a,b,d,move,ef,proj = moments(c,cross,f)
    sigma = np.sqrt(c.diagonal())
    gamma = np.exp(-.5*(.5*sigma*np.sqrt(30))**2)/(np.sqrt(2*np.pi*30)*3*sigma)
    shock = rng.multivariate_normal(np.zeros(3),c,size=160000)
    x = shock*gamma
    y = x@proj.T
    alpha = .64
    v = alpha*y.clip(0)
    realized = (x*(x@c)).sum(1)-2*(v*(x@cross)).sum(1)+(v*(v@f)).sum(1)
    forecast = a-b*alpha+d*alpha**2
    z = (realized.mean()-forecast)/(realized.std(ddof=1)/np.sqrt(len(realized)))
    assert abs(z)<4
    y_next = y+(rng.multivariate_normal(np.zeros(3),c,size=len(x))*gamma)@proj.T
    gap = (abs(y_next.clip(0)-y.clip(0))-.5*abs(y_next-y)).sum(1)
    z_turn = gap.mean()/(gap.std(ddof=1)/np.sqrt(len(gap)))
    assert abs(z_turn)<4
    # Independent exhaustive alpha grid to check feasibility, choice, and objective.
    for budget in [.1,1.,5.,10.,25.,50.,100.]:
        h,alpha,sd,saving,_ = choose_long_only(c,cross,f,3,budget)
        assert 0 <= alpha <= 1 and sd <= budget+1e-9
        grid_top = 0.
        for trial_h in [2,5,10]:
            grid = np.linspace(0,1,10001)
            allowed = 1e8*10*(trial_h-1)/2*(a-b*grid+d*grid**2)<=budget**2
            if allowed.any():
                val = 1e4*(10/trial_h)*np.sqrt(2/np.pi)*(
                    .0005*(trial_h-np.sqrt(trial_h))*move
                    -.00005*grid[allowed].min()*(trial_h-1+np.sqrt(trial_h-1))*ef)
                grid_top = max(grid_top,val)
        assert grid_top-1e-10 <= saving <= grid_top+.001
    print(f"160,000 paths; forecast errors in MC standard errors: risk {z:.3f}, turnover {z_turn:.3f}. Grid optimality checks passed.")


if __name__ == "__main__":
    check()
