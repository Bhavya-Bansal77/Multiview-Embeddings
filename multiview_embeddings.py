# Assume d observables z^(1)_t, z^(2)_t, ..., z^(d)_t
# A single reconstructed state vector of size E is formed by selecting a subset of variables and delays as follows - 
# x = [z^(i1)_{t-tau1}, ..., z^(iE)_{t-tauE}]

# Given m such embeddings, we rank them on the basis of an in-sample forecast skill metric - correlation coefficient.
# Top k embeddings are chosen from the ranked embeddings, where k ~ root (m)
# For a given target time t, each of the k selected embeddings outputs its own prediction, x^i where i is in range {1,2,...,k}
# x^ = average of all k predictions

# Each prediction is traditionally made using a Simplex approach but we can modify it to utilize S-Maps (or one of its variants) to do the same.


# ---------------------------------------------------------------------------------------------------------------------------------------------
# STEP 0: Importing packages/modules and define CONFIG
# ---------------------------------------------------------------------------------------------------------------------------------------------

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import itertools
import matplotlib.gridspec as gridspec

CONFIG = {
    'dt': 0.01,
    'noise': 0.15,
    'a': 0.2,
    'b': 0.2,
    'c': 5.7,
    'totalTime': 100, # Time to be simulated (in sec)
    'ic': [1.0, 1.0, 1.0] # initial condition defined
}

# ---------------------------------------------------------------------------------------------------------------------------------------------
# STEP 1: Generate data (Rosseler)
# ---------------------------------------------------------------------------------------------------------------------------------------------

def generate_rosseler(CONFIG, state) :
    x, y, z = state
    a = CONFIG['a']
    b = CONFIG['b']
    c = CONFIG['c']
    dxdt = -y - z
    dydt = x + a*y
    dzdt = b + z*(x-c)
    return np.array([dxdt, dydt, dzdt])

def time_series_gen(CONFIG):
    dt = CONFIG['dt']
    totalTime = CONFIG['totalTime']
    state = np.array(CONFIG['ic'], dtype=float)
    noise = CONFIG['noise']
    print(f"Generating Time Series for Rosseler System with {noise * 100:.2f}% noise level \n")
    time_series = []
    total_steps = int(totalTime / dt)
    
    # RK-4 Method of Numerical Integration
    for t in range(total_steps):
        k1 = generate_rosseler(CONFIG, state)
        k2 = generate_rosseler(CONFIG, state + 0.5*dt*k1)
        k3 = generate_rosseler(CONFIG, state + 0.5*dt*k2)
        k4 = generate_rosseler(CONFIG, state + dt*k3)
        state = state + (1/6)*dt*(k1 + 2*k2 + 2*k3 + k4)
        noisy_state = state + noise * np.random.normal(0, 1, size=3)
        time_series.append(noisy_state)

    return np.array(time_series)

E = 3 # Embedding Dimension
tau = 100 # Time Delay


# -----------------------------------------------------------------------------------------
# STEP 2: create m different embeddings using a combination of variables x,y,z and time lags
# -----------------------------------------------------------------------------------------

# m = nl C E - n(l-1) C E, where l = lags, n - number of variables, E = Embedding Dimension
l = 3
m = 64

def generate_views(variables = ['x', 'y', 'z'], l = 3, E = 3):
    '''
    variables: the observables,
    l: lags,
    E: Embedding Dimension
    '''
    all_views = []
    for var in variables:
        for lag in range(l):
            all_views.append((var, lag)) # All possible combinations of the tuple (var, lag). Total Number of such combinations = 3 * 3 = 9
    all_combinations = itertools.combinations(all_views, E) # All possible combinations of the triple [(var1, lag1), (var2, lag2), ..., (varE, lagE)]
    # len(all_combinations) = 9 C E = 9 C 3
    
    valid = []
    # Must contain at least one tuple (var, lag) such that lag = 0 to be considered as valid
    for trio in all_combinations:
        if any(views[1] == 0 for views in trio):
            valid.append(trio)
    
    return valid


def build_X_y(trajectory, view, tau, target_var_idx=0):
    """
    Constructs the feature matrix X and target vector Y for a specific view.
    
    Parameters:
        trajectory: np.array of shape (N, 3) from your time_series_gen
        view: A single view tuple from your generate_views function, e.g., (('x', 0), ('y', 1), ('z', 2))
        tau: int, time delay stride (e.g., 100)
        target_var_idx: int, column index of the variable we want to predict (0 for x)
    """
    var_to_idx = {'x': 0, 'y': 1, 'z': 2}
    n_samples = len(trajectory)
    
    global_max_lag = 2 
    start_idx = global_max_lag * tau
    
    # Calculate how many valid state vectors we can construct
    # We stop at n_samples - 1 because we need t + 1 for the future target value
    X = []
    Y = []
    time_indices = [] # Keep track of the original time index t for each row
    
    for t in range(start_idx, n_samples - 1):
        # Construct the E-dimensional state vector for time t
        state_vector = []
        for var, lag in view:
            col_idx = var_to_idx[var]
            historical_val = trajectory[t - lag * tau, col_idx]
            state_vector.append(historical_val)
            
        X.append(state_vector)
        Y.append(trajectory[t + 1, target_var_idx]) # The true future value at t + 1
        time_indices.append(t)
        
    return np.array(X), np.array(Y), np.array(time_indices)

def find_simplex_prediction(X_library, Y_library, library_time_indices, target_vector, current_t=None, exclusion_radius=0):
    """
    Finds the single nearest neighbor in the library and returns its future outcome.
    """
    # Vectorized Euclidean distance calculation across all library rows
    distances = np.linalg.norm(X_library - target_vector, axis=1)
    
    # If checking in-sample, apply causal masking to prevent cheating
    if current_t is not None:
        # Mask out points that are too temporally close to our target time step
        mask = np.abs(library_time_indices - current_t) <= exclusion_radius
        distances[mask] = np.inf # Set distances to infinity so they are never picked
        
    # Identify the index of the absolute closest neighbor
    nn_idx = np.argmin(distances)
    
    # Return the future outcome associated with that neighbor (Y holds the t + 1 values)
    return Y_library[nn_idx]

# --------------------------------------------------------------------------------------------------------------------------
# STEP 3: Execution & Dual-Column Grid Layout Simulation
# --------------------------------------------------------------------------------------------------------------------------

# Generate full chaotic trajectory
df_trajectory = time_series_gen(CONFIG)
split_idx = int(len(df_trajectory) * 0.7)
train_traj = df_trajectory[:split_idx]
test_traj = df_trajectory[split_idx:]

all_views = generate_views()

# Containers to store out-of-sample forecasts and true targets for each variable
forecasts_out = {}
actuals_out = {}
out_sample_rhos = {}

# We will save the top views optimized for variable 'x' to draw the right-side phase portraits
saved_top_k_views_x = None
saved_scores_x = None

target_variables = ['x', 'y', 'z']

# Run the complete MVE Ranking and Forecasting pipeline for each coordinate channel
for target_idx, target_name in enumerate(target_variables):
    score = []
    print(f"Executing MVE forecasting for variable: {target_name}...")
    
    # --- In-Sample Evaluation & Ranking ---
    for views in all_views:
        X_train, Y_train, time_idx = build_X_y(train_traj, views, tau, target_idx)
        in_sample_pred = []
        for i in range(len(X_train)):
            pred = find_simplex_prediction(X_train, Y_train, time_idx, X_train[i], current_t=time_idx[i], exclusion_radius=30)
            in_sample_pred.append(pred)

        rho = np.corrcoef(in_sample_pred, Y_train)[0, 1]
        score.append((rho, views))
        
    score.sort(key=lambda item: item[0], reverse=True)
    top_k_views_var = [view for s, view in score[:8]]
    
    # Save the 'x' variable's information for the 3D plotting engine downstream
    if target_name == 'x':
        saved_top_k_views_x = top_k_views_var
        saved_scores_x = score

    # --- Out-of-Sample Forecasting ---
    all_view_preds = []
    Y_test_actual = None

    for views in top_k_views_var:
        X_train, Y_train, _ = build_X_y(train_traj, views, tau, target_idx)
        X_test, Y_test, time_idx_test = build_X_y(test_traj, views, tau, target_idx)
        if Y_test_actual is None:
            Y_test_actual = Y_test
            
        out_sample_pred = []
        for i in range(len(X_test)):
            p = find_simplex_prediction(
                X_library=X_train, 
                Y_library=Y_train, 
                library_time_indices=None, 
                target_vector=X_test[i], 
                current_t=None, 
                exclusion_radius=0
            )
            out_sample_pred.append(p)
        all_view_preds.append(out_sample_pred)
        
    all_view_preds = np.array(all_view_preds)
    
    # Save uniform ensemble outputs
    forecasts_out[target_name] = np.mean(all_view_preds, axis=0)
    actuals_out[target_name] = Y_test_actual
    out_sample_rhos[target_name] = np.corrcoef(forecasts_out[target_name], Y_test_actual)[0, 1]

print("\nMVE Pipeline processing complete.")

# --------------------------------------------------------------------------------------------------------------------------
# STEP 4: Dual-Column Stacked Plot Generation
# --------------------------------------------------------------------------------------------------------------------------
fig = plt.figure(figsize=(20, 16))
# Create a 3x2 grid spec (3 Rows vertically, 2 Columns horizontally)
gs = gridspec.GridSpec(3, 2, width_ratios=[1.2, 1.0], hspace=0.35, wspace=0.25)
plt.rcParams.update({'font.size': 10})

# Define a crisp visualization window for the 2D comparisons so details aren't crushed
view_window = slice(0, 600) 

# ==========================================
# LEFT HALF: Predicted vs True Line Plots
# ==========================================
colors_2d = ['crimson', 'royalblue', 'forestgreen']

for idx, var_name in enumerate(target_variables):
    ax_2d = fig.add_subplot(gs[idx, 0])
    
    ax_2d.plot(actuals_out[var_name][view_window], label=f"True {var_name.upper()}(t+1)", color="black", alpha=0.7, linewidth=1.2)
    ax_2d.plot(forecasts_out[var_name][view_window], label=f"MVE Ensemble Forecast", color=colors_2d[idx], linestyle="--", alpha=0.9, linewidth=1.4)
    
    ax_2d.set_xlabel("Out-of-Sample Time Steps")
    ax_2d.set_ylabel(f"Value Profile: {var_name.upper()}")
    ax_2d.set_title(f"Target Variable: {var_name.upper()} | Out-of-Sample Forecast Skill (\u03c1): {out_sample_rhos[var_name]:.4f}", fontweight='bold', fontsize=11)
    ax_2d.legend(loc="upper right", frameon=True, facecolor='white', framealpha=0.8)
    ax_2d.grid(True, linestyle=":", alpha=0.5)

# ==========================================
# RIGHT HALF: Top 3 Views Phase Portraits
# ==========================================
for idx, view in enumerate(saved_top_k_views_x[:3]):
    X_view, _, _ = build_X_y(train_traj, view, tau, 0)
    view_train_rho = saved_scores_x[idx][0]
    
    # Initialize 3D projection explicitly on the right column slots
    ax_3d = fig.add_subplot(gs[idx, 1], projection='3d')
    
    ax_3d.plot(
        X_view[:, 0], 
        X_view[:, 1], 
        X_view[:, 2], 
        linewidth=0.5, 
        color=plt.cm.plasma(idx / 3.5),
        alpha=0.7
    )
    
    # Generate LaTeX style lag tracking strings for coordinate text labels
    axis_labels = []
    for var, lag in view:
        axis_labels.append(f"{var}(t)" if lag == 0 else f"{var}(t - {lag}\u03c4)")
        
    ax_3d.set_xlabel(axis_labels[0], labelpad=5)
    ax_3d.set_ylabel(axis_labels[1], labelpad=5)
    ax_3d.set_zlabel(axis_labels[2], labelpad=5)
    
    ax_3d.set_title(f"Shadow Manifold for X\nIn-Sample Training Skill (\u03c1): {view_train_rho:.4f}", fontsize=11, fontweight='bold', y=1.02)
    ax_3d.grid(True, alpha=0.3)

# Add a comprehensive global title across the entire layout
plt.suptitle("Multiview Embedding (MVE)", fontsize=15, fontweight='bold', y=0.96)

plt.show()