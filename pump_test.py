# package of utilties for interpreting well tests
from pylab import *
from concurrent.futures import ProcessPoolExecutor
import os
import numpy as np
from math import factorial
from scipy.special import expi, j0, jn_zeros
import lmfit as lm
from scipy.optimize import least_squares, brentq
from scipy.integrate import quad
import pdb


#Thiem
def thiem(Q,r1,r2,h1,h2):
    '''calculate transmissivity for a confined aquifer for steady state conditions. Requires Q in (m3/s), r1 distance to closer well in m, r2 distance to farther well in m, h1 head at closer well and h2 head a farther well in m.  Returns T in m2/s.'''
    T = Q/(2*np.pi*(h2-h1))*np.log(r2/r1)
    return T

# Well function (exponential integral)
def well_func_p(u,res=1e-7):
    '''compute well function to within a given residual'''
    residual = 100
    w_u = -.5772156649 - np.log(u) + u
    i = 1 
    sign = 1

    while residual > res:
        sign = -1*sign
        i += 1
        w_u_new = w_u + sign*(u**i)/(i*factorial(i))
        residual = abs(w_u_new - w_u)
        w_u = w_u_new
#        print i, w_u, residual

    return w_u 

def well_func(u):
    '''calculate the well function using built scipy.special.expi exponential integral function.  Needs u = r^2S/4Tt. returns W(u).'''
    w_u = -1*expi(-1*u)
    return w_u

def _handtush_integrand(y, r, B):
    """Vectorized integrand for the Handtush leaky-aquitard well function."""
    y = np.asarray(y, dtype=float)
    return np.exp(-y - (r**2) / (4 * B**2 * y)) / y


def well_func_handtush(u, r, B):
    '''calculate the jacob, handush leaky aquitard well funciton. Needs u = r^2S/4Tt and B = sqrt(K*b*b_prime/K_prime) where K is the aquifer hydraulic conductivity, b is the aquifer thickness, b_prime is the aquitard thickness and K_prime is the aquitard hydraulic conductivity. Returns W(u,B).'''
    """
    Computes

        ∫_u^∞ exp(-y - r^2/(4 B y)) / y dy

    Parameters
    ----------
    u : float or array-like
        Lower integration limit (u > 0)
    r : float or array-like
        Parameter r
    B : float or array-like
        Parameter B (B > 0)

    Returns
    -------
    float or ndarray
        Numerical value of the integral
    """

    scalar_input = np.isscalar(u) and np.isscalar(r) and np.isscalar(B)
    if scalar_input:
        w_urB, err = quad(lambda y: _handtush_integrand(y, float(r), float(B)), float(u), np.inf)
        return w_urB

    u_arr, r_arr, B_arr = np.broadcast_arrays(np.atleast_1d(np.asarray(u, dtype=float)),
                                              np.atleast_1d(np.asarray(r, dtype=float)),
                                              np.atleast_1d(np.asarray(B, dtype=float)))

    def _evaluate(ui, ri, Bi):
        return quad(lambda y: _handtush_integrand(y, ri, Bi), ui, np.inf)[0]

    return np.vectorize(_evaluate)(u_arr, r_arr, B_arr)


def _neuman_gamma0(g, y, sigma):
    """Root equation for Neuman's hyperbolic eigenvalue gamma_0."""
    if g > 50.0:
        return sigma*g - (y*y - g*g)
    return sigma*g*np.sinh(g) - (y*y - g*g)*np.cosh(g)


def _neuman_gamma_n(g, y, sigma):
    """Root equation for Neuman's trigonometric eigenvalues gamma_n."""
    return sigma*g*np.sin(g) + (y*y + g*g)*np.cos(g)


def _neuman_root_gamma0(y, sigma):
    return brentq(_neuman_gamma0, 0.0, y, args=(y, sigma), maxiter=100, xtol=1e-10)


def _neuman_root_gamma_n(y, sigma, n):
    eps = 1e-9
    lower = (2*n - 1)*np.pi/2.0 + eps
    upper = n*np.pi - eps
    return brentq(_neuman_gamma_n, lower, upper, args=(y, sigma), maxiter=100, xtol=1e-10)


def _neuman_cosh_ratio(g, z_d):
    if g < 1e-8:
        return 1.0
    if g > 50.0:
        return np.exp(g*(z_d - 1.0))
    return np.cosh(g*z_d)/np.cosh(g)


def _neuman_screen_cosh_average(g, z1_d, z2_d):
    if g < 1e-8:
        return 1.0
    if g > 50.0:
        return (np.exp(g*(z2_d - 1.0)) - np.exp(g*(z1_d - 1.0)))/((z2_d - z1_d)*g)
    return (np.sinh(g*z2_d) - np.sinh(g*z1_d))/((z2_d - z1_d)*g*np.cosh(g))


def _neuman_u0(y, sigma, eta, ts, z_d=None, z1_d=0.0, z2_d=1.0):
    g = _neuman_root_gamma0(y, sigma)
    y2 = y*y
    g2 = g*g
    den = y2 + (1.0 + sigma)*g2 - ((y2 - g2)**2)/sigma
    if den == 0.0:
        return 0.0
    storage = -np.expm1(-ts*eta*(y2 - g2))
    if z_d is None:
        vertical = _neuman_screen_cosh_average(g, z1_d, z2_d)
    else:
        vertical = _neuman_cosh_ratio(g, z_d)
    return storage*vertical/den


def _neuman_un(y, sigma, eta, ts, n, z_d=None, z1_d=0.0, z2_d=1.0):
    g = _neuman_root_gamma_n(y, sigma, n)
    y2 = y*y
    g2 = g*g
    den = y2 - (1.0 + sigma)*g2 - ((y2 + g2)**2)/sigma
    if den == 0.0:
        return 0.0
    storage = -np.expm1(-ts*eta*(y2 + g2))
    if z_d is None:
        vertical = (np.sin(g*z2_d) - np.sin(g*z1_d))/((z2_d - z1_d)*g*np.cos(g))
    else:
        vertical = np.cos(g*z_d)/np.cos(g)
    return storage*vertical/den


def _neuman_integrand(y, sigma, eta, sqrt_eta, ts, z_d, z1_d, z2_d, u_n_rtol):
    if y <= 0.0 or ts <= 0.0:
        return 0.0

    total = _neuman_u0(y, sigma, eta, ts, z_d, z1_d, z2_d)
    max_term = 0.0
    for n in range(1, 1000):
        term = _neuman_un(y, sigma, eta, ts, n, z_d, z1_d, z2_d)
        total += term
        abs_term = abs(term)
        if abs_term > max_term:
            max_term = abs_term
        elif max_term > 0.0 and abs_term < max_term*u_n_rtol:
            break

    return 4.0*y*j0(y*sqrt_eta)*total


def neuman1972_well_function(ts, sigma, eta, z=None, z1=0.0, z2=1.0,
                             sumrtol=1e-5, u_n_rtol=1e-5,
                             bessel_roots=96, quad_limit=80):
    '''Evaluate Neuman's dimensionless unconfined well function for a fully penetrating pumping well.

    ts is dimensionless time Tt/(S r^2), sigma is S/Sy, and eta is
    r^2 Kz/(b^2 Kh).  By default the returned value is vertically averaged
    over the full saturated thickness.  Pass z as a dimensionless elevation
    above the aquifer base for point drawdown, or z1/z2 for a screened
    observation interval.
    '''
    ts = float(ts)
    sigma = float(sigma)
    eta = float(eta)

    if ts <= 0.0:
        return 0.0
    if sigma <= 0.0:
        raise ValueError('sigma must be positive.')
    if eta <= 0.0:
        raise ValueError('eta must be positive.')
    if bessel_roots < 2:
        raise ValueError('bessel_roots must be at least 2.')
    if z is not None:
        z_d = float(z)
        if z_d < 0.0 or z_d > 1.0:
            raise ValueError('z must be between 0 and 1.')
        z1_d = 0.0
        z2_d = 1.0
    else:
        z_d = None
        z1_d = float(z1)
        z2_d = float(z2)
        if z1_d < 0.0 or z2_d > 1.0 or z1_d >= z2_d:
            raise ValueError('z1 and z2 must satisfy 0 <= z1 < z2 <= 1.')

    sqrt_eta = np.sqrt(eta)
    roots = jn_zeros(0, int(bessel_roots))/sqrt_eta
    solution = 0.0
    y0 = 0.0
    max_delta = 0.0
    converged = 0
    args = (sigma, eta, sqrt_eta, ts, z_d, z1_d, z2_d, u_n_rtol)

    for root_index in range(0, len(roots) - 1, 2):
        y1 = float(roots[root_index])
        y2 = float(roots[root_index + 1])
        delta = quad(_neuman_integrand, y0, y1, args=args, epsabs=1e-6,
                     epsrel=1e-5, limit=quad_limit)[0]
        delta += quad(_neuman_integrand, y1, y2, args=args, epsabs=1e-6,
                      epsrel=1e-5, limit=quad_limit)[0]

        solution += delta
        y0 = y2

        abs_delta = abs(delta)
        if abs_delta > max_delta:
            max_delta = abs_delta
        elif max_delta > 0.0 and abs_delta < max_delta*sumrtol:
            converged += 1
            if converged >= 3:
                break
        else:
            converged = 0

    return max(0.0, float(solution))

# Theis
def theis(S,T,r,Q,t):
    '''calculates the drawdown time series for a confined aquifer using the theis equation, at distance r (m) from well, given S the storativity (Ss*b) (m3/m3), T transmissivity in m2/s Q dischage in m3/s, and t time desired in seconds. Returns the drawdown at distance r  and time t in meters.'''
    u = (r**2*S)/(4*T*t)
    w_u = well_func(u)
    s = Q/(4*np.pi*T)*w_u
    return s

def handtushLeaky(S,T,r,Q,t,K_prime,b_prime):
    '''calculates the drawdown time series for a leaky aquifer using the handtush jacob leaky aquitard equation, at distance r (m) from well, given S the storativity (Ss*b) (m3/m3), T transmissivity in m2/s Q dischage in m3/s, t time desired in seconds, K_prime the hydraulic conductivity of the aquitard in m/s and b_prime the thickness of the aquitard in m. Returns the drawdown at distance r  and time t in meters.'''
    B = sqrt(T*b_prime/K_prime)
    u = (r**2*S)/(4*T*t)
    w_uB = well_func_handtush(u,r,B)
    s = Q/(4*np.pi*T)*w_uB
    return s


def _neuman_eta(r, T, b, Kz=None, Kh=None, eta=None):
    if eta is not None:
        return float(eta)
    if b is None:
        raise ValueError('Neuman 1972 requires b or eta.')
    if Kh is None:
        Kh = T/b
    if Kz is None:
        Kz = Kh
    return (r*r*Kz)/(b*b*Kh)


def _neuman1972_drawdown_point(task):
    (S, Sy, T, Q, ri, ti, b, Kz, Kh, eta, z, z1, z2,
     sumrtol, u_n_rtol, bessel_roots, quad_limit) = task
    if ti == 0.0:
        return 0.0

    sigma = S/Sy
    etai = _neuman_eta(ri, T, b, Kz, Kh, eta)
    well_value = neuman1972_well_function(
        (T*ti)/(S*ri*ri),
        sigma,
        etai,
        z=z,
        z1=z1,
        z2=z2,
        sumrtol=sumrtol,
        u_n_rtol=u_n_rtol,
        bessel_roots=bessel_roots,
        quad_limit=quad_limit,
    )
    return Q/(4.0*np.pi*T)*well_value


def neuman1972_unconfined(S, Sy, T, r, Q, t, b=None, Kz=None, Kh=None,
                          eta=None, z=None, z1=0.0, z2=1.0,
                          sumrtol=1e-5, u_n_rtol=1e-5,
                          bessel_roots=96, quad_limit=80, workers=None):
    '''Calculate drawdown using Neuman's 1972 unconfined aquifer solution.

    This implementation is for a fully penetrating pumping well in an infinite,
    homogeneous anisotropic aquifer.  The default observation response is
    vertically averaged over the full saturated thickness.  Pass dimensionless
    z for point drawdown, or z1/z2 for a screened observation interval.

    Requires either eta = r^2 Kz/(b^2 Kh), or b with optional Kz/Kh.  If Kz
    and Kh are omitted, isotropic conditions are assumed.  Set workers > 1 to
    evaluate the independent r/t points in a process pool.  Set workers <= 0
    to use all available CPUs.
    '''
    scalar_input = np.isscalar(t) and np.isscalar(r)
    r_arr, t_arr = np.broadcast_arrays(np.atleast_1d(np.asarray(r, dtype=float)),
                                       np.atleast_1d(np.asarray(t, dtype=float)))
    result = np.zeros_like(t_arr, dtype=float)

    if S <= 0 or Sy <= 0 or T <= 0:
        raise ValueError('S, Sy, and T must be positive.')
    if np.any(r_arr <= 0):
        raise ValueError('r must be positive for the Neuman solution.')
    if np.any(t_arr < 0):
        raise ValueError('t must be non-negative.')

    tasks = [
        (S, Sy, T, Q, float(ri), float(ti), b, Kz, Kh, eta, z, z1, z2,
         sumrtol, u_n_rtol, bessel_roots, quad_limit)
        for ri, ti in zip(r_arr.flat, t_arr.flat)
    ]

    if workers is None or int(workers) == 1 or len(tasks) <= 1:
        values = [_neuman1972_drawdown_point(task) for task in tasks]
    else:
        worker_count = int(workers)
        if worker_count <= 0:
            worker_count = os.cpu_count() or 1
        with ProcessPoolExecutor(max_workers=worker_count) as executor:
            values = list(executor.map(_neuman1972_drawdown_point, tasks))

    result.flat[:] = values

    if scalar_input:
        return float(result.flat[0])
    return result


def neuman1972_unconfined_heuristic(S, Sy, T, r, Q, t, b=None, Kz=None,
                                    Kh=None, eta=None,
                                    transition_factor=1.25,
                                    transition_power=0.5):
    '''Fast heuristic approximation to the Neuman 1972 unconfined response.

    The approximation blends the early elastic-storage Theis response into the
    late specific-yield Theis response:

        s = (1 - w) * theis(S) + w * theis(Sy)

    where w = 1 - exp(-transition_factor * tau**transition_power) and
    tau = (T t eta / (S r**2)) * sqrt(S/Sy).  It is intended for quick
    screening plots and radial maps, not as a replacement for the exact
    integral when fitting aquifer properties.
    '''
    scalar_input = np.isscalar(t) and np.isscalar(r)
    r_arr, t_arr = np.broadcast_arrays(np.atleast_1d(np.asarray(r, dtype=float)),
                                       np.atleast_1d(np.asarray(t, dtype=float)))
    result = np.zeros_like(t_arr, dtype=float)

    if S <= 0 or Sy <= 0 or T <= 0:
        raise ValueError('S, Sy, and T must be positive.')
    if transition_factor <= 0 or transition_power <= 0:
        raise ValueError('transition_factor and transition_power must be positive.')
    if np.any(r_arr <= 0):
        raise ValueError('r must be positive for the Neuman heuristic.')
    if np.any(t_arr < 0):
        raise ValueError('t must be non-negative.')

    positive_time = t_arr > 0.0
    if np.any(positive_time):
        ri = r_arr[positive_time]
        ti = t_arr[positive_time]
        etai = _neuman_eta(ri, T, b, Kz, Kh, eta)
        if np.any(etai <= 0.0):
            raise ValueError('eta must be positive.')

        s_elastic = theis(S, T, ri, Q, ti)
        s_late = theis(Sy, T, ri, Q, ti)
        tau = (T*ti*etai/(S*ri*ri))*np.sqrt(S/Sy)
        weight = 1.0 - np.exp(-transition_factor*tau**transition_power)
        weight = np.clip(weight, 0.0, 1.0)
        result[positive_time] = (1.0 - weight)*s_elastic + weight*s_late

    if scalar_input:
        return float(result.flat[0])
    return result


def theis_recovery(S,T,r,Q,t,tp):
    '''calculates the residual drawdown time series for a confined aquifer using the theis recovery equation, at distance r (m) from well, given S the storativity (Ss*b) (m3/m3), T transmissivity in m2/s Q dischage in m3/s, t time since pumping started, and tp times since pumped stopped. Returns the residual drawdown at distance r in meters.'''
    u1 = (r**2*S)/(4*T*t)
    u2 = (r**2*S)/(4*T*(tp))
    w_u1 = well_func(u1)
    w_u2 = well_func(u2)
    s = Q/(4*np.pi*T)*(w_u1 - w_u2)
    return s

def theis_residual(params,s_obs,r,Q,t,error_perc=0.10,show_interim_results=False):
    '''calculate the chi squared residuals given params (S,T) at the location r for pump rate Q and times t.'''
    S = params['Storativity'].value
    T = params['Transmissivity'].value
    s_mod = theis(S,T,r,Q,t)
    residual = (s_obs-s_mod)/(s_obs*error_perc)
    if show_interim_results:
        print('S  = ' + str(S) + ' , T = '+ str(T), 'res = ' + str(np.linalg.norm(residual)))
        figure()
        loglog(t,s_obs,'ro',label='data')
        plot(t,s_mod,label='estimated')
        show()
    return residual

def theis_residual_recovery(params,s_obs,r,Q,t,tp,error_perc=0.10,show_interim_results=False):
    '''calculate the chi squared residuals given params (S,T) at the location r for pump rate Q and times t.'''
    S = params['Storativity'].value
    T = params['Transmissivity'].value
    s_mod = theis_recovery(S,T,r,Q,t,tp)
    residual = (s_obs-s_mod)/(s_obs*error_perc)
    if show_interim_results:
        print('S  = ' + str(S) + ' , T = '+ str(T), 'res = ' + str(np.linalg.norm(residual)))
        figure()
        loglog(t,s_obs,'ro',label='data')
        plot(t,s_mod,label='estimated')
        show()
    return residual

def theis_residual_scipy(x,s_obs,r,Q,t,error_perc=0.10,show_interim_results=False):
    '''calculate the chi squared residuals given params (S,T) at the location r for pump rate Q and times t.'''
    S = x[0]
    T = x[1]
    s_mod = theis(S,T,r,Q,t)
    residual = (s_obs-s_mod)/((s_obs+1e-5)*error_perc)
    if show_interim_results:
        print('S  = ' + str(S) + ' , T = '+ str(T), 'res = ' + str(np.linalg.norm(residual)))
        figure()
        loglog(t,s_obs,'ro',label='data')
        plot(t,s_mod,label='estimated')
        show()
    return residual

def theis_residual_recovery_scipy(x,s_obs,r,Q,t,tp,error_perc=0.10,show_interim_results=False):
    '''calculate the chi squared residuals given params (S,T) at the location r for pump rate Q and times t.'''
    S = x[0]
    T = x[1]
    s_mod = theis_recovery(S,T,r,Q,t,tp)
    residual = (s_obs-s_mod)/((s_obs+1e-5)*error_perc)
    if show_interim_results:
        print('S  = ' + str(S) + ' , T = '+ str(T), 'res = ' + str(np.linalg.norm(residual)))
        figure()
        loglog(t,s_obs,'ro',label='data')
        plot(t,s_mod,label='estimated')
        show()
    return residual

def estimate_theis_params(S,S_high,S_low,T,T_high,T_low,s_obs,r,Q,t_obs,error_perc=0.10,show_interim_results=False):
    '''mimimize the chi sqaured residual to estime S and T for theis solution.'''
    x = lm.Parameters()
    x.add('Storativity',value=S,min=S_low,max=S_high,vary=True)
    x.add('Transmissivity',value=T,min=T_low,max=T_high,vary=True)
    out = lm.minimize(theis_residual,x,args=(s_obs,r,Q,t_obs),kws={'error_perc':error_perc,'show_interim_results':show_interim_results})
    print(lm.fit_report(out))
    return out

def estimate_theis_params_recovery(S,S_high,S_low,T,T_high,T_low,s_obs,r,Q,t_obs,tp_obs,error_perc=0.10,show_interim_results=False):
    '''mimimize the chi sqaured residual to estime S and T for theis solution.'''
    x = lm.Parameters()
    x.add('Storativity',value=S,min=S_low,max=S_high,vary=True)
    x.add('Transmissivity',value=T,min=T_low,max=T_high,vary=True)
    out = lm.minimize(theis_residual_recovery,x,args=(s_obs,r,Q,t_obs,tp_obs),kws={'error_perc':error_perc,'show_interim_results':show_interim_results})
    print(lm.fit_report(out))
    return out

def estimate_theis_params_scipy(S,S_high,S_low,T,T_high,T_low,s_obs,r,Q,t_obs,error_perc=0.10,show_interim_results=False):
    '''mimimize the chi sqaured residual to estime S and T for theis solution.'''
    x = np.array([S,T])
    bounds = (np.array([S_low,T_low]),np.array([S_high,T_high]))
    out = least_squares(theis_residual_scipy,x,bounds=bounds,args=(s_obs,r,Q,t_obs),kwargs={'error_perc':error_perc,'show_interim_results':show_interim_results})
    #pdb.set_trace()
    var_noise = 1./(len(s_obs)-len(out.x))*np.sum(out.fun**2)
    P_covar = var_noise*np.linalg.inv(np.dot(np.transpose(out.jac),out.jac))
    P_95 = 1.96*sqrt(np.diag(P_covar))  #1.96 should be looked up but for now...
    print('Storativity = %3.2g' %out.x[0], ' +/- %3.2g ' %P_95[0])
    print('Transmissivity = %3.2g' %out.x[1], ' +/- %3.2g ' %P_95[1])
    return out

def estimate_theis_params_recovery_scipy(S,S_high,S_low,T,T_high,T_low,s_obs,r,Q,t_obs,tp_obs,error_perc=0.10,show_interim_results=False):
    '''mimimize the chi sqaured residual to estime S and T for theis solution.'''
    x = np.array([S,T])
    bounds = (np.array([S_low,T_low]),np.array([S_high,T_high]))
    out = least_squares(theis_residual_recovery_scipy,x,bounds=bounds,args=(s_obs,r,Q,t_obs,tp_obs),kwargs={'error_perc':error_perc,'show_interim_results':show_interim_results})
    #pdb.set_trace()
    var_noise = 1./(len(s_obs)-len(out.x))*np.sum(out.fun**2)
    P_covar = var_noise*np.linalg.inv(np.dot(np.transpose(out.jac),out.jac))
    P_95 = 1.96*sqrt(np.diag(P_covar))  #1.96 should be looked up but for now...
    print('Storativity = %3.2g' %out.x[0], ' +/- %3.2g ' %P_95[0])
    print('Transmissivity = %3.2g' %out.x[1], ' +/- %3.2g ' %P_95[1])
    return out


#Cooper-Jacob
def cooper_jacob(S,T,r,Q,t):
    '''calculates the drawdown time series for a confined aquifer using the cooper-jacob equation, at distance r (m) from well, given S the storativity (Ss*b) (m3/m3), T transmissivity in m2/s Q dischage in m3/s, and t time desired in seconds. Returns the drawdown at distance r  and time t in meters.'''
    s = (2.303*Q)/(4*np.pi*T)*np.log10((2.25*T*t)/(r**2*S))
    u = (r**2*S)/(4*T*t)
#    if u >= 0.01:
#        print 'Cooper-Jacob conditions not satisfied, use theis'''
    return s

def cooper_jacob_residual(params,s_obs,r,Q,t,t_lin,error_perc=0.10,show_interim_results=False):
    '''calculate the chi squared residuals for the cooper jacob method given params (S,T) at the location r for pump rate Q and times t greater than t_lin - the start of the linear drawdown curve.'''
    S = params['Storativity'].value
    T = params['Transmissivity'].value
    s_obs2 = s_obs[np.where(t>t_lin)]
    s_mod = cooper_jacob(S,T,r,Q,t)
    residual = (s_obs2-s_mod[np.where(t>t_lin)])/(s_obs2*error_perc)
    if show_interim_results:
        print('S  = ' + str(S) + ' , T = '+ str(T), 'res = ' + str(np.linalg.norm(residual)))
        figure()
        semilogx(t,s_obs,'ro',label='data')
        plot(t,s_mod,label='estimated')
        show()
    return residual

def cooper_jacob_residual_scipy(x,s_obs,r,Q,t,t_lin,error_perc=0.10,show_interim_results=False):
    '''calculate the chi squared residuals for the cooper jacob method given params (S,T) at the location r for pump rate Q and times t greater than t_lin - the start of the linear drawdown curve.'''
    S = x[0]
    T = x[1]
    s_obs2 = s_obs[np.where(t>t_lin)]
    s_mod = cooper_jacob(S,T,r,Q,t)
    residual = (s_obs2-s_mod[np.where(t>t_lin)])/(s_obs2*error_perc)
    if show_interim_results:
        print('S  = ' + str(S) + ' , T = '+ str(T), 'res = ' + str(np.linalg.norm(residual)))
        figure()
        semilogx(t,s_obs,'ro',label='data')
        plot(t,s_mod,label='estimated')
        show()
    return residual

def estimate_cooper_jacob_params(S,S_high,S_low,T,T_high,T_low,s_obs,r,Q,t_obs,t_lin,error_perc=0.10,show_interim_results=False):
    '''mimimize the chi sqaured residual to estime S and T for theis solution.'''
    x = lm.Parameters()
    x.add('Storativity',value=S,min=S_low,max=S_high,vary=True)
    x.add('Transmissivity',value=T,min=T_low,max=T_high,vary=True)
    out = lm.minimize(cooper_jacob_residual,x,args=(s_obs,r,Q,t_obs,t_lin),kws={'error_perc':error_perc,'show_interim_results':show_interim_results})
    print(lm.fit_report(out))
    return out

def estimate_cooper_jacob_params_scipy(S,S_high,S_low,T,T_high,T_low,s_obs,r,Q,t_obs,t_lin,error_perc=0.10,show_interim_results=False):
    '''mimimize the chi sqaured residual to estime S and T for theis solution.'''
    x = np.array([S,T])
    bounds = (np.array([S_low,T_low]),np.array([S_high,T_high]))
    out = least_squares(cooper_jacob_residual_scipy,x,bounds=bounds,args=(s_obs,r,Q,t_obs,t_lin),kwargs={'error_perc':error_perc,'show_interim_results':show_interim_results})
    var_noise = 1./(len(s_obs)-len(out.x))*np.sum(out.fun**2)
    P_covar = var_noise*np.linalg.inv(np.dot(np.transpose(out.jac),out.jac))
    P_95 = 1.96*sqrt(np.diag(P_covar))  #1.96 should be looked up but for now...
    print('Storativity = %3.2g' %out.x[0], ' +/- %3.2g ' %P_95[0])
    print('Transmissivity = %3.2g' %out.x[1], ' +/- %3.2g ' %P_95[1])
    return out
