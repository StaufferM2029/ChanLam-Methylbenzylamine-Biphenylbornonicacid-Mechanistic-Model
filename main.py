import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import minimize
import matplotlib.pyplot as plt

# ==========================================================
# 1. EXPERIMENTAL DATA (Paste your HPLC values here)
# ==========================================================
# Time in minutes
t_data = np.array([0, 30, 60, 120, 240, 480])

# Molar concentrations: [B_acid, Amine, Product]
# Replace these with your actual values from HPLC
y_data = np.array([
    [0.200, 0.240, 0.000],
    [0.170, 0.225, 0.022],
    [0.142, 0.211, 0.045],
    [0.101, 0.188, 0.082],
    [0.055, 0.166, 0.121],
    [0.022, 0.152, 0.148]
])

# Define your known catalyst loading (M)
CAT_LOADING = 0.02 

# ==========================================================
# 2. MECHANISTIC MODEL DEFINITION
# ==========================================================
def chan_lam_ode(t, y, k1, k2, k3, k_side):
    # y[0]=B_acid, y[1]=Amine, y[2]=Cat_II, y[3]=Int, y[4]=Prod, y[5]=Side
    B_acid, Amine, Cat_II, Int, Prod, Side = y
    
    rate_coupling = k1 * B_acid * Cat_II
    rate_amination = k2 * Int * Amine
    rate_elimination = k3 * Int
    rate_side = k_side * B_acid
    
    return [
        -rate_coupling - rate_side,        # B_acid
        -rate_amination,                   # Amine
        -rate_coupling + rate_elimination, # Cat_II (Catalyst Cycle)
        rate_coupling - rate_elimination,  # Intermediate
        rate_elimination,                  # Product
        rate_side                          # Side Product
    ]

# ==========================================================
# 3. OPTIMIZATION ENGINE
# ==========================================================
def objective(params):
    k1, k2, k3, k_side = params
    init_cond = [y_data[0,0], y_data[0,1], CAT_LOADING, 0.0, 0.0, 0.0]
    
    sol = solve_ivp(chan_lam_ode, (0, t_data[-1]), init_cond, 
                    args=(k1, k2, k3, k_side), t_eval=t_data)
    
    if sol.status != 0: return 1e10 # Penalize failed integrations
    
    # Extract model values for comparison
    model_out = np.vstack((sol.y[0], sol.y[1], sol.y[4])).T
    
    # Return Sum of Squared Errors
    return np.sum((model_out - y_data)**2)

# Run the fit
x0 = [0.2, 1.0, 0.1, 0.01] # Initial guesses for k1, k2, k3, k_side
bounds = [(1e-5, 5.0), (1e-5, 5.0), (1e-5, 5.0), (1e-5, 1.0)]
res = minimize(objective, x0, method='L-BFGS-B', bounds=bounds)
k_fit = res.x

# ==========================================================
# 4. FINAL VISUALIZATION
# ==========================================================
t_fine = np.linspace(0, t_data[-1], 300)
init_opt = [y_data[0,0], y_data[0,1], CAT_LOADING, 0.0, 0.0, 0.0]
sol_fine = solve_ivp(chan_lam_ode, (0, t_data[-1]), init_opt, 
                     args=tuple(k_fit), t_eval=t_fine)

plt.figure(figsize=(9, 6))
# Plot Dots (Experimental)
plt.scatter(t_data, y_data[:, 0], color='blue', label='Exp: Boronic Acid')
plt.scatter(t_data, y_data[:, 1], color='purple', label='Exp: Amine')
plt.scatter(t_data, y_data[:, 2], color='green', label='Exp: Product')

# Plot Lines (Model Fit)
plt.plot(t_fine, sol_fine.y[0], color='blue', alpha=0.5, linestyle='--')
plt.plot(t_fine, sol_fine.y[1], color='purple', alpha=0.5, linestyle='--')
plt.plot(t_fine, sol_fine.y[4], color='green', linewidth=2, label='Mechanistic Fit')
plt.plot(t_fine, sol_fine.y[5], color='red', linestyle=':', label='Predicted Side Product')

plt.title(f"Optimized Chan-Lam Model\nk1={k_fit[0]:.3f}, k2={k_fit[1]:.3f}, k3={k_fit[2]:.3f}, k_side={k_fit[3]:.3f}")
plt.xlabel("Time (min)")
plt.ylabel("Concentration (M)")
plt.legend()
plt.grid(alpha=0.2)
plt.show()