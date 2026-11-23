"""Postpone opposite stock orders only when their combined common-shock loss is covered."""
import numpy as np


def candidates(full, stock_value, direct_cost, covariance):
    buys = np.flatnonzero(stock_value>0)
    sells = np.flatnonzero(stock_value<0)
    i,j = np.meshgrid(buys,sells,indexing="ij")
    i,j = i.ravel(),j.ravel()
    saved = direct_cost[i]+direct_cost[j]
    ok = (saved>0) & (.10*np.abs(stock_value[i]+stock_value[j])<=saved)
    i,j,saved = i[ok],j[ok],saved[ok]
    x,y = stock_value[i],stock_value[j]
    variance = x*x*covariance[i,i]+y*y*covariance[j,j]+2*x*y*covariance[i,j]
    ratio = np.full(len(i),np.inf)
    np.divide(saved,np.sqrt(np.maximum(variance,0)),out=ratio,where=variance>0)
    used = set()
    orders = [full.copy()]
    for k in np.lexsort((j,i,-ratio)):
        left,right = int(i[k]),int(j[k])
        if left in used or right in used:
            continue
        used.update((left,right))
        next_order = orders[-1].copy()
        next_order[[left,right]]=0.
        orders.append(next_order)
    return np.stack(orders)


def select(risk,budget,tolerance):
    # Every extra prefix removes strictly positive direct costs.
    passing=np.flatnonzero(risk<=budget+tolerance)
    return (int(passing[-1]),False) if len(passing) else (0,True)


def us_policy(m,book,inputs,scene,budget,ref,ref_order):
    from us_joint_hedge import BP,EQUITY_SLIPPAGE,full_order
    spot,_,_,half,_=inputs
    full=full_order(book,inputs)
    q=full[:m.n]
    value=q*spot[:m.n]
    cost=abs(value)*(half[:m.n]+EQUITY_SLIPPAGE)+np.maximum(.005*abs(q),.35*(q!=0))
    orders=candidates(full,value,cost,m.stock_cov)
    risk,_=scene.score(orders,book)
    scale=BP/m.net_notional
    chosen,failed=select(risk,budget,1e-7/scale)
    return orders[chosen],dict(stock="paired",overlay="close",infeasible=failed,
        forecast_excess_usd=risk[chosen]-budget,pairs=chosen,available_pairs=len(orders)-1)
