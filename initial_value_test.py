import numpy as np
import matplotlib.pyplot as plt
from multiprocessing import Pool, cpu_count
from functools import partial
from itertools import product
import pandas as pd


def initial_value_function(X1, X2, t):
    n_samples = len(X1)
    Z = np.random.normal(0, 0.5, size=n_samples)
    Y = X1 * np.exp(X2 * t) + Z
    
    return Y

def estimate_sobol_indices_Nest(n_samples, T):

    n_samples_pilot = 10
    n_samples_rest = int((n_samples - n_samples_pilot) / 3)
    
    num1_sum = 0
    num2_sum = 0
    denom_sum = 0

    for t in range(T):
        X1 = np.random.normal(10, 2, size=(n_samples_pilot, 1))
        X2 = np.random.normal(-1, 0.25, size=(n_samples_pilot, 1))

        Y1 = initial_value_function(X1.flatten(), X2.flatten(), t)
        Y2 = initial_value_function(X1.flatten(), X2.flatten(), t)
        rho = np.mean(np.power(Y1-Y2, 2))

        replication = max(int(np.float_power(2 * np.power(rho, 2), 1/3) * np.float_power(n_samples_rest, 1/3)), 2)
        # replication = int(np.float_power(n_samples, 1/3))
        n_samples_per_X = int(n_samples_rest / replication)

        A_X1 = np.random.normal(10, 2, size=(n_samples_per_X, 1))
        A_X2 = np.random.normal(-1, 0.25, size=(n_samples_per_X, 1))
        B_X1 = np.random.normal(10, 2, size=(n_samples_per_X, 1))
        B_X2 = np.random.normal(-1, 0.25, size=(n_samples_per_X, 1))
        
        # Initialize arrays to store replications
        Y_A_all = np.zeros((n_samples_per_X, replication))
        Y_A_B1_all = np.zeros((n_samples_per_X, replication))
        Y_A_B2_all = np.zeros((n_samples_per_X, replication))
        
        # Vectorized computation for all replications
        for j in range(replication):
            Y_A_all[:, j] = initial_value_function(A_X1.flatten(), A_X2.flatten(), t/T)
            Y_A_B1_all[:, j] = initial_value_function(A_X1.flatten(), B_X2.flatten(), t/T)  # X1 from B, X2 from A
            Y_A_B2_all[:, j] = initial_value_function(B_X1.flatten(), A_X2.flatten(), t/T)  # X1 from A, X2 from B
    
        # Calculate means over replications
        Y_A = np.mean(Y_A_all, axis=1)
        Y_A_B1 = np.mean(Y_A_B1_all, axis=1)
        Y_A_B2 = np.mean(Y_A_B2_all, axis=1)

        num1_sum += np.mean(Y_A * Y_A_B1) - np.power(np.mean(Y_A), 2)
        
        # For S2
        num2_sum += np.mean(Y_A * Y_A_B2) - np.power(np.mean(Y_A), 2)
        
        # Denominator (same for both S1 and S2)
        denom_sum += np.mean(Y_A * Y_A) - np.power(np.mean(Y_A), 2)
    
    # Calculate first-order Sobol indices
    S1 = num1_sum / denom_sum  # First-order index for X1
    S2 = num2_sum / denom_sum  # First-order index for X2
    return {
        'S1': S1,
        'S2': S2,
    }


def estimate_sobol_indices_PF(n_samples, T):

    n_samples = int(n_samples / 4)
    # Generate samples from normal distributions
    A_X1 = np.random.normal(10, 2, size=(n_samples, 1))
    A_X2 = np.random.normal(-1, 0.25, size=(n_samples, 1))
    B_X1 = np.random.normal(10, 2, size=(n_samples, 1))
    B_X2 = np.random.normal(-1, 0.25, size=(n_samples, 1))
    
    # Initialize arrays to store values for all time points
    Y_A = np.zeros((n_samples, T))
    Y_A_rep = np.zeros((n_samples, T))
    Y_AB1 = np.zeros((n_samples, T))
    Y_AB2 = np.zeros((n_samples, T))
    
    # Time points
    time_points = np.linspace(0, T-1, T)
    
    # Calculate function values for each time point
    for t_idx, t in enumerate(time_points):
        # Original matrices
        Y_A[:, t_idx] = initial_value_function(A_X1.flatten(), A_X2.flatten(), t/T)
        Y_A_rep[:, t_idx] = initial_value_function(A_X1.flatten(), A_X2.flatten(), t/T)
        
        # Mixed matrices
        Y_AB1[:, t_idx] = initial_value_function(A_X1.flatten(), B_X2.flatten(), t/T)  # X1 from B
        Y_AB2[:, t_idx] = initial_value_function(B_X1.flatten(), A_X2.flatten(), t/T)  # X2 from B
    
    # Initialize sums for numerators and denominators
    num1_sum = 0
    num2_sum = 0
    denom_sum = 0
    
    # Calculate sums across all time points
    for t in range(T):
        # For S1
        num1_sum += np.mean(Y_A[:, t] * Y_AB1[:, t]) - np.mean(Y_A[:, t]) * np.mean(Y_A[:, t])
        
        # For S2
        num2_sum += np.mean(Y_A[:, t] * Y_AB2[:, t]) - np.mean(Y_A[:, t]) * np.mean(Y_A[:, t])
        
        # Denominator (same for both S1 and S2)
        denom_sum += np.mean(Y_A[:, t] * Y_A_rep[:, t]) - np.mean(Y_A[:, t]) * np.mean(Y_A[:, t])
    
    # Calculate final Sobol indices
    S1 = num1_sum / denom_sum
    S2 = num2_sum / denom_sum
    
    return {
        'S1': float(S1),
        'S2': float(S2)
    }

def estimate_sobol_indices_Partition(n_samples, T, partition=15):
    """Estimate Sobol indices using the partition method with equal probability partitions"""
    # Generate all samples at once
    X1 = np.random.normal(10, 2, size=(n_samples, 1))
    X2 = np.random.normal(-1, 0.25, size=(n_samples, 1))
    
    # Pre-allocate arrays
    Y = np.zeros((n_samples, T))
    
    # Vectorized time points
    time_points = np.linspace(0, T-1, T)
    
    # Calculate partition size
    partition = np.max([int(np.power(n_samples, 1/3)), 2])
    
    # Calculate function values for all time points at once
    for t_idx, t in enumerate(time_points):
        Y[:, t_idx] = initial_value_function(X1.flatten(), X2.flatten(), t/T)
    
    # Pre-allocate sums
    num1_sum = 0
    num2_sum = 0
    denom_sum = 0
    
    # Create equal probability partitions using normal distribution quantiles
    # For X1 ~ N(10, 2)
    prob_points = np.linspace(0, 1, partition + 1)
    edges1 = np.quantile(X1, prob_points)
    
    # For X2 ~ N(-1, 0.25)
    edges2 = np.quantile(X2, prob_points)
    
    # Calculate grid indices once and ensure they stay within bounds
    x_grid_idx1 = np.clip(np.digitize(X1[:, 0], edges1) - 1, 0, partition - 1)
    x_grid_idx2 = np.clip(np.digitize(X2[:, 0], edges2) - 1, 0, partition - 1)
    
    # Process each time point
    for t in range(T):
        Y_t = Y[:, t]
        Y_mean = Y_t.mean()
        
        # Calculate grid means efficiently
        unique_grids1, counts1 = np.unique(x_grid_idx1, return_counts=True)
        unique_grids2, counts2 = np.unique(x_grid_idx2, return_counts=True)
        
        # Calculate means for each grid using bincount
        grid_sums1 = np.bincount(x_grid_idx1, weights=Y_t, minlength=partition)
        grid_sums2 = np.bincount(x_grid_idx2, weights=Y_t, minlength=partition)
        grid_counts1 = np.bincount(x_grid_idx1, minlength=partition)
        grid_counts2 = np.bincount(x_grid_idx2, minlength=partition)
        
        # Avoid division by zero
        grid_means1 = np.divide(grid_sums1, grid_counts1, out=np.zeros_like(grid_sums1), where=grid_counts1!=0)
        grid_means2 = np.divide(grid_sums2, grid_counts2, out=np.zeros_like(grid_sums2), where=grid_counts2!=0)
        
        # Calculate YY sums efficiently
        YY_sum1 = np.sum(Y_t * grid_means1[x_grid_idx1])
        YY_sum2 = np.sum(Y_t * grid_means2[x_grid_idx2])
        
        # Calculate joint grid means efficiently
        joint_grid_sums = np.zeros((partition, partition))
        joint_grid_counts = np.zeros((partition, partition))
        
        # Use vectorized operations for joint grid calculations
        for i in range(partition):
            mask1 = (x_grid_idx1 == i)
            for j in range(partition):
                mask2 = (x_grid_idx2 == j)
                joint_mask = mask1 & mask2
                if np.any(joint_mask):
                    joint_grid_sums[i,j] = np.sum(Y_t[joint_mask])
                    joint_grid_counts[i,j] = np.sum(joint_mask)
        
        # Calculate joint means
        joint_means = np.divide(joint_grid_sums, joint_grid_counts, 
                              out=np.zeros_like(joint_grid_sums), 
                              where=joint_grid_counts!=0)
        
        # Calculate YY_sum efficiently
        YY_sum = np.sum(Y_t * joint_means[x_grid_idx1, x_grid_idx2])
        
        # Accumulate sums
        num1_sum += YY_sum1 / n_samples - Y_mean ** 2
        num2_sum += YY_sum2 / n_samples - Y_mean ** 2
        denom_sum += YY_sum / n_samples - Y_mean ** 2
    
    return {
        'S1': float(num1_sum / denom_sum),
        'S2': float(num2_sum / denom_sum)
    }

def run_experiment_with_Budget(params):
    """Run a single experiment with specific T value"""
    Budget, exp_id, method, T = params
    
    # Print progress for every 10th experiment
    if exp_id % 10 == 0:
        print(f"Running experiment {exp_id+1} for budget {Budget} with {method} method...")
    
    if method == 'PF':
        indices = estimate_sobol_indices_PF(Budget, T)
    elif method == 'NPF':
        indices = estimate_sobol_indices_Nest(Budget, T)
    elif method == 'Partition':
        indices = estimate_sobol_indices_Partition(Budget, T)
    return Budget, exp_id, indices['S1'], indices['S2']

def analyze_convergence_rate(method, Budget, n_experiments=100, T=10):
    params = [(B, exp_id, method, T) 
             for B, exp_id in product(Budget, range(n_experiments))]
    
    # Run all experiments in parallel using a single pool
    with Pool(processes=cpu_count()) as pool:
        results = pool.map(run_experiment_with_Budget, params)

    # Theoretical values for MSE calculation
    Numerator1_true = np.zeros(T)
    Numerator2_true = np.zeros(T)
    Denominator_true = np.zeros(T)

    for t in range(T):
        t_normalized = t / T
        Numerator1_true[t] = 4 * np.exp(2*t_normalized*(-1)+np.power(0.25*t_normalized,2)) 
        Numerator2_true[t] = 100 * (np.exp(2*t_normalized*(-1)+2*np.power(0.25*t_normalized,2)) - np.exp(2*t_normalized*(-1)+np.power(0.25*t_normalized,2)))
        Denominator_true[t] = np.exp(-2*t_normalized+np.power(0.25*t_normalized,2)) * (4*np.exp(np.power(0.25*t_normalized,2)) + 100 * (np.exp(np.power(0.25*t_normalized,2))-1))

    S1_true = Numerator1_true.sum() / Denominator_true.sum()
    S2_true = Numerator2_true.sum() / Denominator_true.sum()
    # Process results
    mse_s1 = np.zeros(len(Budget))
    mse_s2 = np.zeros(len(Budget))
    
    # Store raw estimates in a dictionary
    raw_estimates = {B: [] for B in Budget}
    
    # Group results by T value
    for B in Budget:
        B_results = [r for r in results if r[0] == B]
        S1_estimates = np.array([r[2] for r in B_results])
        S2_estimates = np.array([r[3] for r in B_results])
        
        # Store raw estimates
        raw_estimates[B] = {
            'S1': S1_estimates,
            'S2': S2_estimates,
        }
        
        # Calculate MSE for this T value
        idx = np.where(Budget == B)[0][0]
        mse_s1[idx] = np.mean((S1_estimates - S1_true)**2)
        mse_s2[idx] = np.mean((S2_estimates - S2_true)**2)
    
    # Save raw estimates to CSV files
    for B in Budget:
        df = pd.DataFrame({
            'S1': raw_estimates[B]['S1'],
            'S2': raw_estimates[B]['S2'],
        })
        df.to_csv(f'./result/raw_estimates_B{B}_{method}_T_{T}.csv', index=False)
    
    # Calculate convergence rates
    log_B = np.log(Budget)
    rate_s1 = -np.polyfit(log_B, np.log(mse_s1), 1)[0]
    rate_s2 = -np.polyfit(log_B, np.log(mse_s2), 1)[0]
    
    return {
        'Budget': Budget,
        'MSE_S1': mse_s1,
        'MSE_S2': mse_s2,    
        'rate_S1': rate_s1,
        'rate_S2': rate_s2,    
        'raw_estimates': raw_estimates
    }

def plot_convergence_combined(T):
    """Plot the convergence of MSE for both NPF and PF methods using saved CSV data"""
    plt.figure(figsize=(12, 8))
    
    methods = ['NPF', 'PF', 'Partition']
    # methods = ['Partition']
    colors = ['blue', 'red', 'green']
    # colors = ['blue']
    
    # Map method names to display names
    method_display = {
        'NPF': 'NPF',
        'PF': 'PF',
        'Partition': 'PAR'
    }
    
    # Store PAR S2 value at budget 10^3 for reference line
    par_s2_value = None
    # Store PF S1 value at budget 10^3 for reference line
    pf_s1_value = None
    
    for method, color in zip(methods, colors):
        # Read the convergence data
        df = pd.read_csv(f'./result/convergence_data_{method}_T_{T}.csv')
        Budget = df['Budget']
        
        # Plot MSE values with solid lines and consistent markers
        plt.loglog(Budget, df['MSE_S1'], 'o-', color=color, label=f'{method_display[method]} - $S_1$', alpha=0.7, markersize=8)  # circle for S1
        plt.loglog(Budget, df['MSE_S2'], '^-', color=color, label=f'{method_display[method]} - $S_2$', alpha=0.7, markersize=8)  # triangle for S2
        
        # Store PAR S2 value at budget 10^3
        if method == 'Partition':
            # Find the index where Budget is closest to 10^3
            idx = np.argmin(np.abs(Budget - 1000))
            par_s2_value = df['MSE_S2'].iloc[idx]
        
        # Store PF S1 value at budget 10^3
        if method == 'PF':
            # Find the index where Budget is closest to 10^3
            idx = np.argmin(np.abs(Budget - 1000))
            pf_s1_value = df['MSE_S1'].iloc[idx]
    
    # Add reference line with slope -1 starting from PF S1 at budget 10^3
    if pf_s1_value is not None:
        ref_y1 = pf_s1_value * (Budget/1000)**(-1)
        plt.loglog(Budget, ref_y1, '--k', label='Slope -1', alpha=0.5)
    
    # Add reference line with slope -2/3 starting from PAR S2 at budget 10^3
    if par_s2_value is not None:
        ref_y2 = par_s2_value * (Budget/1000)**(-2/3)
        plt.loglog(Budget, ref_y2, '--', color='gray', label='Slope -2/3', alpha=0.5)
    
    plt.grid(True)
    plt.xlabel('Budget')
    # Remove y-axis label
    # plt.ylabel('Mean Square Error')
    # plt.title('MSE Convergence Rate Comparison - NPF vs PF vs Partition Methods')
    plt.legend()
    plt.savefig(f'./result/convergence_rate_comparison_T_{T}.png', dpi=300, bbox_inches='tight')
    plt.close()

def plot_convergence(results, method, T):
    """Plot the convergence of MSE with respect to T"""
    plt.figure(figsize=(10, 6))
    
    Budget = results['Budget']
    
    # Plot MSE values
    plt.loglog(Budget, results['MSE_S1'], 'o-', label=f'S1 (rate: {results["rate_S1"]:.2f})')
    plt.loglog(Budget, results['MSE_S2'], 's-', label=f'S2 (rate: {results["rate_S2"]:.2f})')
    
    # Add reference line with slope -1
    ref_y = results['MSE_S1'][0] * (Budget/Budget[0])**(-1)
    plt.loglog(Budget, ref_y, '--k', label='Reference slope -1')
    
    plt.grid(True)
    plt.xlabel('Sample Size (Budget)')
    plt.ylabel('Mean Square Error')
    plt.title(f'MSE Convergence Rate - {method} Method')
    plt.legend()
    plt.savefig(f'./result/convergence_rate_{method}_T_{T}.png')
    plt.close()

    # Also save the data for the plot
    df_plot = pd.DataFrame({
        'Budget': Budget,
        'MSE_S1': results['MSE_S1'],
        'MSE_S2': results['MSE_S2'],
        'Reference_Slope': ref_y
    })
    df_plot.to_csv(f'./result/convergence_data_{method}_T_{T}.csv', index=False)

def analyze_bias(method, Budget, T=10):
    """Analyze the bias of the estimator under each budget value by reading from existing CSV files"""
    # Theoretical values for bias calculation
    Numerator1_true = np.zeros(T)
    Numerator2_true = np.zeros(T)
    Denominator_true = np.zeros(T)

    for t in range(T):
        t_normalized = t / T
        Numerator1_true[t] = 4 * np.exp(2*t_normalized*(-1)+np.power(0.25*t_normalized,2)) 
        Numerator2_true[t] = 100 * (np.exp(2*t_normalized*(-1)+2*np.power(0.25*t_normalized,2)) - np.exp(2*t_normalized*(-1)+np.power(0.25*t_normalized,2)))
        Denominator_true[t] = np.exp(-2*t_normalized+np.power(0.25*t_normalized,2)) * (4*np.exp(np.power(0.25*t_normalized,2)) + 100 * (np.exp(np.power(0.25*t_normalized,2))-1))

    S1_true = Numerator1_true.sum() / Denominator_true.sum()
    S2_true = Numerator2_true.sum() / Denominator_true.sum()
    
    # Process results
    bias_s1 = np.zeros(len(Budget))
    bias_s2 = np.zeros(len(Budget))
    
    # Read from existing CSV files for each budget value
    for i, B in enumerate(Budget):
        try:
            # Read the raw estimates CSV file
            df = pd.read_csv(f'./result/raw_estimates_B{B}_{method}_T_{T}.csv')
            
            # Calculate bias for this budget value
            bias_s1[i] = np.power(df['S1'].mean() - S1_true, 2)
            bias_s2[i] = np.power(df['S2'].mean() - S2_true, 2)
        except FileNotFoundError:
            print(f"Warning: File for budget {B} not found. Skipping this budget value.")
            bias_s1[i] = np.nan
            bias_s2[i] = np.nan
    
    # Create a DataFrame with the bias results
    df_bias = pd.DataFrame({
        'Budget': Budget,
        'Bias_S1': bias_s1,
        'Bias_S2': bias_s2,
        'True_S1': S1_true,
        'True_S2': S2_true
    })
    
    # Save bias results to CSV
    df_bias.to_csv(f'./result/bias_{method}_T_{T}.csv', index=False)
    
    # Plot bias using log-log scale
    plt.figure(figsize=(10, 6))
    
    # Filter out NaN values for plotting
    valid_budget = Budget[~np.isnan(bias_s1)]
    valid_bias_s1 = bias_s1[~np.isnan(bias_s1)]
    valid_bias_s2 = bias_s2[~np.isnan(bias_s2)]
    
    # Use loglog instead of semilogx for both axes
    plt.loglog(valid_budget, valid_bias_s1, 'o-', label=f'S1 Bias', color='blue')
    plt.loglog(valid_budget, valid_bias_s2, 's-', label=f'S2 Bias', color='red')
    
    # Add reference line with slope -1
    ref_y = valid_bias_s1[0] * (valid_budget/valid_budget[0])**(-1)
    plt.loglog(valid_budget, ref_y, '--k', label='Reference slope -1', alpha=0.5)
    
    plt.grid(True)
    plt.xlabel('Sample Size (Budget)')
    plt.ylabel('Squared Bias')
    plt.title(f'Bias Analysis - {method} Method')
    plt.legend()
    plt.savefig(f'./result/bias_{method}_T_{T}.png')
    plt.close()
    
    return {
        'Budget': Budget,
        'Bias_S1': bias_s1,
        'Bias_S2': bias_s2,
        'True_S1': S1_true,
        'True_S2': S2_true
    }

def plot_partition_loglog(Budget, T=10):
    """Create a log-log plot for the Partition method using existing raw estimates data"""
    plt.figure(figsize=(10, 6))
    
    # Colors for S1 and S2
    colors = ['blue', 'red']
    markers = ['o', 's']
    
    # Theoretical values for true Sobol indices
    Numerator1_true = np.zeros(T)
    Numerator2_true = np.zeros(T)
    Denominator_true = np.zeros(T)

    for t in range(T):
        t_normalized = t / T
        Numerator1_true[t] = 4 * np.exp(2*t_normalized*(-1)+np.power(0.25*t_normalized,2)) 
        Numerator2_true[t] = 100 * (np.exp(2*t_normalized*(-1)+2*np.power(0.25*t_normalized,2)) - np.exp(2*t_normalized*(-1)+np.power(0.25*t_normalized,2)))
        Denominator_true[t] = np.exp(-2*t_normalized+np.power(0.25*t_normalized,2)) * (4*np.exp(np.power(0.25*t_normalized,2)) + 100 * (np.exp(np.power(0.25*t_normalized,2))-1))

    S1_true = Numerator1_true.sum() / Denominator_true.sum()
    S2_true = Numerator2_true.sum() / Denominator_true.sum()
    
    # Arrays to store MSE values
    mse_s1 = np.zeros(len(Budget))
    mse_s2 = np.zeros(len(Budget))
    
    # Read from existing CSV files for each budget value
    for i, B in enumerate(Budget):
        try:
            # Read the raw estimates CSV file
            df = pd.read_csv(f'./result/raw_estimates_B{B}_Partition_T_{T}.csv')
            
            # Calculate MSE for this budget value
            mse_s1[i] = np.mean((df['S1'] - S1_true)**2)
            mse_s2[i] = np.mean((df['S2'] - S2_true)**2)
        except FileNotFoundError:
            print(f"Warning: File for budget {B} not found. Skipping this budget value.")
            mse_s1[i] = np.nan
            mse_s2[i] = np.nan
    
    # Filter out NaN values for plotting
    valid_budget = Budget[~np.isnan(mse_s1)]
    valid_mse_s1 = mse_s1[~np.isnan(mse_s1)]
    valid_mse_s2 = mse_s2[~np.isnan(mse_s2)]
    
    # Plot MSE values with LaTeX-style notation
    plt.loglog(valid_budget, valid_mse_s1, f'{markers[0]}-', color=colors[0], label=f'$S_1$ MSE', markersize=8)
    plt.loglog(valid_budget, valid_mse_s2, f'{markers[1]}-', color=colors[1], label=f'$S_2$ MSE', markersize=8)
    
    # Add reference line with slope -1
    ref_y = valid_mse_s1[0] * (valid_budget/valid_budget[0])**(-1)
    plt.loglog(valid_budget, ref_y, '--k', label='Reference slope -1', alpha=0.5)
    
    plt.grid(True)
    plt.xlabel('Sample Size (Budget)')
    plt.ylabel('Mean Squared Error')
    plt.title(f'MSE Analysis - PAR Method')
    plt.legend()
    plt.savefig(f'./result/partition_mse_loglog_T_{T}.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Calculate and print convergence rates
    if len(valid_budget) > 1:
        log_B = np.log(valid_budget)
        rate_s1 = -np.polyfit(log_B, np.log(valid_mse_s1), 1)[0]
        rate_s2 = -np.polyfit(log_B, np.log(valid_mse_s2), 1)[0]
        print(f"Convergence rate for $S_1$ MSE: {rate_s1:.2f}")
        print(f"Convergence rate for $S_2$ MSE: {rate_s2:.2f}")
    
    return {
        'Budget': valid_budget,
        'MSE_S1': valid_mse_s1,
        'MSE_S2': valid_mse_s2,
        'True_S1': S1_true,
        'True_S2': S2_true
    }

def plot_convergence_separate(T):
    """Plot the convergence of MSE for both NPF and PF methods using saved CSV data, with separate plots for S1 and S2"""
    methods = ['NPF', 'PF', 'Partition']
    colors = ['blue', 'red', 'green']
    
    # Map method names to display names
    method_display = {
        'NPF': 'NPF',
        'PF': 'PF',
        'Partition': 'PAR'
    }
    
    # Store values at first points for reference lines
    pf_first_value_s1 = None
    npf_first_value_s1 = None
    pf_first_value_s2 = None
    npf_first_value_s2 = None
    
    # Read data for all methods
    data = {}
    for method in methods:
        df = pd.read_csv(f'./result/convergence_data_{method}_T_{T}.csv')
        data[method] = df
        
        # Store PF first values
        if method == 'PF':
            pf_first_value_s1 = df['MSE_S1'].iloc[0]
            pf_first_value_s2 = df['MSE_S2'].iloc[0]
        
        # Store NPF first values
        if method == 'NPF':
            npf_first_value_s1 = df['MSE_S1'].iloc[0]
            npf_first_value_s2 = df['MSE_S2'].iloc[0]
    
    # Create figure for S1
    plt.figure(figsize=(10, 6))
    for method, color in zip(methods, colors):
        df = data[method]
        plt.loglog(df['Budget'], df['MSE_S1'], 'o-', color=color, 
                  label=f'{method_display[method]}', alpha=0.7, markersize=8)
    
    # Add reference lines for S1 plot
    if pf_first_value_s1 is not None and npf_first_value_s1 is not None:
        # Slope -1 reference line starting from PF first point
        ref_y1 = pf_first_value_s1 * (df['Budget']/df['Budget'].iloc[0])**(-1)
        plt.loglog(df['Budget'], ref_y1, '--k', label='Slope -1', alpha=0.5)
        
        # Slope -2/3 reference line starting from NPF first point
        ref_y2 = npf_first_value_s1 * (df['Budget']/df['Budget'].iloc[0])**(-2/3)
        plt.loglog(df['Budget'], ref_y2, '--', color='gray', label='Slope -2/3', alpha=0.5)
    
    plt.grid(True)
    plt.xlabel('Budget')
    plt.legend()
    plt.savefig(f'./result/convergence_rate_S1_T_{T}.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Create figure for S2
    plt.figure(figsize=(10, 6))
    for method, color in zip(methods, colors):
        df = data[method]
        plt.loglog(df['Budget'], df['MSE_S2'], '^-', color=color, 
                  label=f'{method_display[method]}', alpha=0.7, markersize=8)
    
    # Add reference lines for S2 plot
    if pf_first_value_s2 is not None and npf_first_value_s2 is not None:
        # Slope -1 reference line starting from PF first point
        ref_y1 = pf_first_value_s2 * (df['Budget']/df['Budget'].iloc[0])**(-1)
        plt.loglog(df['Budget'], ref_y1, '--k', label='Slope -1', alpha=0.5)
        
        # Slope -2/3 reference line starting from NPF first point
        ref_y2 = npf_first_value_s2 * (df['Budget']/df['Budget'].iloc[0])**(-2/3)
        plt.loglog(df['Budget'], ref_y2, '--', color='gray', label='Slope -2/3', alpha=0.5)
    
    plt.grid(True)
    plt.xlabel('Budget')
    plt.legend()
    plt.savefig(f'./result/convergence_rate_S2_T_{T}.png', dpi=300, bbox_inches='tight')
    plt.close()

if __name__ == "__main__":
    # Set random seed for reproducibility
    # np.random.seed(42)
    
    # Analyze convergence rate for different sample sizes
    Budget = np.array([100, 1000, 10000, 100000])

    T = 10

    n_experiments = 100

    # Run for both methods
    # methods = ['Partition']
    methods = ['Partition', 'PF', 'NPF']
    for method in methods:
        print(f"\nAnalyzing {method} method convergence using {cpu_count()} CPU cores...")
        results = analyze_convergence_rate(method, Budget=Budget, n_experiments=n_experiments, T=T)
        plot_convergence(results, method, T)
        
        # Print convergence rates
        print(f"\nConvergence Rates ({method} method):")
        print(f"S1: O(T^{-results['rate_S1']:.2f})")
        print(f"S2: O(T^{-results['rate_S2']:.2f})")
        
        # Analyze bias
        print(f"\nAnalyzing bias for {method} method...")
        bias_results = analyze_bias(method, Budget=Budget, T=T)
        print(f"Bias for S1: {bias_results['Bias_S1']}")
        print(f"Bias for S2: {bias_results['Bias_S2']}")
        pass
    
    # Create combined plot
    # plot_convergence_combined(T)
    
    # # Create separate plots for S1 and S2
    plot_convergence_separate(T)
    
    # Create log-log plot for Partition method
    # print("\nCreating log-log plot for Partition method...")
    # partition_results = plot_partition_loglog(Budget, T)
    # print("Plot saved as './result/partition_mse_loglog_T_1.png'")
