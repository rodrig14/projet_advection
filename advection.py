

#schéma semi-lagrangien

import numpy as np
from scipy.interpolate import griddata
import matplotlib.pyplot as plt
import matplotlib.animation
dx, Nx, Ny, xm, ym = ut.grid_param()
sla = ut.make_sla(xm,ym)
u_geos = - 10/1e-4/1000 * ut.derivative(sla, axis=1)
v_geos =   10/1e-4/1000 * ut.derivative(sla, axis=0)
fig = plt.figure(figsize=(14, 6))
ax1 = fig.add_axes([0, 0, 0.52, 1])    # [left, bottom, width, height] 
ax2 = fig.add_axes([0.57, 0, 0.43, 1])

vmin, vmax = -1, 1
ax1.contour(xm, ym, sla, 20, colors='black', linewidths = 0.2)
pc0=ax1.contourf(xm, ym, sla, 20, vmin=vmin, vmax=vmax, cmap = "magma")
ax1.set_title("Sea Level Anomaly field")
fig.colorbar(pc0, ax=ax1)

ax2.contour(xm, ym, sla, 20, colors='black', linewidths = 0.2)
slsp = 3  
ax2.quiver(xm[::slsp,::slsp], ym[::slsp,::slsp], u_geos[::slsp,::slsp], v_geos[::slsp,::slsp])
ax2.set_title("Champ vectoriel de vitesse ")

# Approche lagrangienne
Initial_location = np.array([250,50])    # position initiale de la particule
dt = 60                                   # pas de temps
Nt = 60                                   # nombre de pas de temps

tracer_pos = Initial_location             # position initiale
pos_series = np.empty((2,Nt+1))           
pos_series[:,0] = tracer_pos

# Evolution du temps
x, y = xm[:,0], ym[0,:]

for it in range(Nt):
    ix, iy = np.searchsorted(x,tracer_pos[0]), np.searchsorted(y,tracer_pos[1])
    ix, iy = np.clip(ix, 0, Nx-2), np.clip(iy, 0, Ny-2)
    ddx, ddy = (tracer_pos[0]-x[ix])/dx[0], (tracer_pos[1]-y[iy])/dx[1]  
    u_int = u_geos[ix,iy] \
          + ddx * (u_geos[ix+1,iy] - u_geos[ix,iy]) \
          + ddy * (u_geos[ix,iy+1] - u_geos[ix,iy]) \
          + ddx*ddy * (u_geos[ix,iy] + u_geos[ix+1,iy+1] - u_geos[ix+1,iy] - u_geos[ix,iy+1])
    v_int = v_geos[ix,iy] \
          + ddx * (v_geos[ix+1,iy] - v_geos[ix,iy]) \
          + ddy * (v_geos[ix,iy+1] - v_geos[ix,iy]) \
          + ddx*ddy * (v_geos[ix,iy] + v_geos[ix+1,iy+1] - v_geos[ix+1,iy] - v_geos[ix,iy+1])
    tracer_pos = tracer_pos + np.array([u_int*dt, v_int*dt])
    pos_series[:,it+1] = tracer_pos
plt.rcParams["animation.html"] = "jshtml"
plt.rcParams['figure.dpi'] = 100  
plt.ioff()
fig, ax = plt.subplots(figsize=(5,4))
slsp = 3  # slicing step
q = ax.quiver(xm[::slsp,::slsp], ym[::slsp,::slsp], u_geos[::slsp,::slsp], v_geos[::slsp,::slsp])

def animate(t):
    ax.scatter(pos_series[0,t], pos_series[1,t], c='r')

matplotlib.animation.FuncAnimation(fig, animate, frames=Nt)


# Approche eulérienne
Initial_location = np.array([250,50])
dt = 180    
Nt = 30   

def make_initial_conc(xq,yq):
    """Création d’un champ de concentration initial """
    a = ( (xq-Initial_location[0])**2 + (yq-Initial_location[1])**2) *0.8e-4
    c = np.exp(-a/2)
    c /= np.max(c)
    return c
conc = make_initial_conc(xm, ym)
conc_series = np.empty((Nx,Ny,Nt+1))
conc_series[:,:,0] = conc

# Calculer l’advection avec un schéma semi-lagrangien
for it in range(Nt):
    xm_, ym_ = xm-u_geos*dt, ym-v_geos*dt
    conc = griddata((xm.flatten(),ym.flatten()), conc.flatten(), (xm_,ym_), method='linear')
    # Manage boundaries (no flux of tracers)
    p, q = np.where(xm_<xm.min()), np.where(xm_>xm.max())
    conc[p] = conc[q] = 0.
    p, q = np.where(ym_<ym.min()), np.where(ym_>ym.max())
    conc[p] = conc[q] = 0.
    
    conc_series[:,:,it+1] = conc
plt.style.use('seaborn-white')
plt.rcParams["animation.html"] = "jshtml"
plt.rcParams['figure.dpi'] = 100  
plt.ioff()
fig, ax = plt.subplots(figsize=(5,4))
slsp = 3  
vmin, vmax = 0, 1

def animate(t):
    ax.pcolormesh(xm,ym,conc_series[:,:,t],cmap ='Greens', vmin = vmin, vmax = vmax)
    q = ax.quiver(xm[::slsp,::slsp], ym[::slsp,::slsp], u_geos[::slsp,::slsp], v_geos[::slsp,::slsp])
    
matplotlib.animation.FuncAnimation(fig, animate, frames=Nt)