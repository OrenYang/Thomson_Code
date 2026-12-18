"""
Compare plasmapy's spectral_density (with units) and spectral_density_lite (plain numbers).
Same plasma, same settings -> the two spectra should be identical.
Change the numbers in the "plasma settings" block and re-run to play around.
"""
import time
import numpy as np
import matplotlib.pyplot as plt
import astropy.units as u
from plasmapy.diagnostics import thomson
from plasmapy.particles import Particle

# ---------------- plasma settings (edit these) ----------------
probe_nm = 526.5          # laser wavelength in nm
n_cm3 = 9e18              # electron density in cm^-3
Te_eV = 500                # electron temperature in eV
Ti_eV = 200               # ion temperature in eV
ion = "H+"                # ion species
ion_speed = 0             # ion drift speed along k in m/s
angle_deg = 90            # scattering angle

# ---------------- geometry (same for both) ----------------
probe_vec = np.array([1, 0, 0])
a = np.deg2rad(angle_deg)
scatter_vec = np.array([np.cos(a), np.sin(a), 0])
k = scatter_vec - probe_vec
k_hat = k / np.linalg.norm(k)       # thomson scattering only sees speed along this direction

# wavelength grid
wl_nm = np.linspace(probe_nm - 3, probe_nm + 3, 500)

# ---------------- 1. regular spectral_density (needs units) ----------------
t0 = time.time()
alpha, S_full = thomson.spectral_density(
    wl_nm * u.nm,
    probe_nm * u.nm,
    n_cm3 * u.cm**-3,
    T_e=Te_eV * u.eV,
    T_i=Ti_eV * u.eV,
    ions=[ion],
    ifract=[1.0],
    electron_vel=np.array([[0, 0, 0]]) * u.m / u.s,
    ion_vel=np.array([ion_speed * k_hat]) * u.m / u.s,
    probe_vec=probe_vec,
    scatter_vec=scatter_vec,
)
t_full = time.time() - t0
S_full = S_full.value
print("alpha =", alpha)

# ---------------- 2. spectral_density_lite (plain numbers, SI units) ----------------
# the lite version wants: meters, m^-3, Kelvin, kg, m/s, and numpy arrays
eV_to_K = 11604.5
particle = Particle(ion)
t0 = time.time()
_, S_lite = thomson.spectral_density_lite(
    wl_nm * 1e-9,                         # wavelengths in m
    probe_nm * 1e-9,                      # probe wavelength in m
    n_cm3 * 1e6,                          # density in m^-3
    np.array([Te_eV * eV_to_K]),          # T_e in K (array: one per electron population)
    np.array([Ti_eV * eV_to_K]),          # T_i in K (array: one per ion species)
    np.array([1.0]),                      # efract
    np.array([1.0]),                      # ifract
    np.array([particle.charge_number]),   # ion charge Z (array)
    np.array([particle.mass.to(u.kg).value]),  # ion mass in kg (array)
    np.array([[0, 0, 0]]),                # electron velocity (m/s)
    np.array([ion_speed * k_hat]),        # ion velocity (m/s)
    probe_vec,
    scatter_vec,
)
t_lite = time.time() - t0

# ---------------- compare ----------------
S_full = S_full / S_full.max()
S_lite = S_lite / S_lite.max()
print("biggest difference between the two:", np.max(np.abs(S_full - S_lite)))
print(f"time  full: {t_full*1000:.1f} ms   lite: {t_lite*1000:.1f} ms")

# time again with 100 calls each (first call includes startup cost)
t0 = time.time()
for i in range(100):
    thomson.spectral_density(wl_nm * u.nm, probe_nm * u.nm, n_cm3 * u.cm**-3, T_e=Te_eV * u.eV,
                             T_i=Ti_eV * u.eV, ions=[ion], ifract=[1.0],
                             electron_vel=np.array([[0, 0, 0]]) * u.m / u.s,
                             ion_vel=np.array([ion_speed * k_hat]) * u.m / u.s,
                             probe_vec=probe_vec, scatter_vec=scatter_vec)
t_full100 = (time.time() - t0) / 100
t0 = time.time()
for i in range(100):
    thomson.spectral_density_lite(wl_nm * 1e-9, probe_nm * 1e-9, n_cm3 * 1e6,
                                  np.array([Te_eV * eV_to_K]), np.array([Ti_eV * eV_to_K]),
                                  np.array([1.0]), np.array([1.0]), np.array([particle.charge_number]),
                                  np.array([particle.mass.to(u.kg).value]), np.array([[0, 0, 0]]),
                                  np.array([ion_speed * k_hat]), probe_vec, scatter_vec)
t_lite100 = (time.time() - t0) / 100
print(f"average over 100 calls  full: {t_full100*1000:.2f} ms   lite: {t_lite100*1000:.2f} ms")

# ---------------- plot ----------------
plt.plot(wl_nm, S_full, label="spectral_density")
plt.plot(wl_nm, S_lite, "--", label="spectral_density_lite")
plt.axvline(probe_nm, color="red")
plt.xlabel("Wavelength (nm)")
plt.ylabel("S(k,w) normalised")
plt.legend()
plt.show()
