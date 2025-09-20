import numpy as np
import pandas as pd
from model import SobolEstimator
import matplotlib.pyplot as plt
import seaborn as sns
import argparse
import os

def prepare_ENISI_data(dataset):
    # Read the factor information file
    factor_info = pd.read_csv('ENISI/Factor_info.txt', sep='\t', header=None)
    factor_names = factor_info[0].values
    factor_levels = factor_info.iloc[:, 1:].values

    # Read the simulation output file
    data = pd.read_csv(f'ENISI/{dataset}.csv')

    # Get the number of samples and parameters
    n_samples = data.shape[0]
    n_params = 25  # Number of input parameters
    n_timesteps = 250  # Number of output timesteps

    # Initialize X matrix to store actual parameter values
    X = np.zeros((n_samples, n_params))

    # Convert level indices to actual parameter values
    for i in range(n_params):
        # Get the levels for current parameter (1-based index in data, so subtract 1)
        param_levels = data[f'P{i+1}'].values - 1
        # Map levels to actual values using factor_info
        X[:, i] = factor_levels[i, param_levels.astype(int)]

    # Get Y matrix (all output timesteps)
    Y = data.iloc[:, n_params+1:].values  # Skip 'Run' column and input parameters

    return X, Y, factor_names

def calculate_sobol_indices(X, Y, param_names, estimator_type='RANK', k=5):
    n_params = X.shape[1]
    n_timesteps = Y.shape[1]
    
    # Initialize Sobol indices matrix
    sobol_indices = np.zeros((n_params, n_timesteps))
    
    config = {
        'estimator': estimator_type,
        'k': k,
        'budget': X.shape[0]  # Use all samples
    }
    estimator = SobolEstimator.create(config)
    
    # Calculate Sobol indices for each parameter and timestep
    for d in range(n_params):
        print(f"Calculating Sobol indices for parameter {param_names[d]} ({d+1}/{n_params})")
        for t in range(n_timesteps):
            sobol_indices[d, t] = estimator.estimate_index(X, Y[:, t], d)

    return sobol_indices
    

def calculate_aggregated_sobol_indices(X, Y, param_names, estimator_type='PART', k=5):
    if estimator_type == 'PART':
        n_params = X.shape[1]
    
        # Initialize array for Sobol indices
        sobol_indices = np.zeros(n_params)
        
        config = {
            'estimator': 'PART',
            'k': k,
            'budget': X.shape[0]
        }
        estimator = SobolEstimator.create(config)
        
        # Calculate aggregated Sobol indices for each parameter
        for d in range(n_params):
            print(f"Calculating aggregated Sobol index for parameter {param_names[d]} ({d+1}/{n_params})")
            sobol_indices[d] = estimator.estimate_aggregated_index(X, Y, d)
    
        return sobol_indices
    

def calculate_iterative_aggregated_sobol_indices(X, Y, param_names, estimator_type='PART', k=5):
    n_params = X.shape[1]
    n_timesteps = Y.shape[1]
    
    # Initialize matrix to store iterative Sobol indices
    iterative_indices = np.zeros((n_params, n_timesteps))
    
    config = {
        'estimator': estimator_type,
        'k': k,
        'budget': X.shape[0]
    }
    estimator = SobolEstimator.create(config)
    
    # For each timestep t, calculate indices using data up to t
    for t in range(n_timesteps):
        print(f"\nCalculating aggregated indices using timesteps 0 to {t+1}")
        # Get data up to current timestep
        Y_subset = Y[:, :t+1]
        
        # Calculate indices for each parameter
        for d in range(n_params):
            if estimator_type == 'PART':
                iterative_indices[d, t] = estimator.estimate_aggregated_index(X, Y_subset, d)
    
    return iterative_indices

def calculate_windowed_aggregated_sobol_indices(X, Y, param_names, window_size=7, estimator_type='PART', k=5):
    n_params = X.shape[1]
    n_timesteps = Y.shape[1]
    
    # Initialize matrix to store windowed Sobol indices
    windowed_indices = np.zeros((n_params, n_timesteps))
    
    config = {
        'estimator': estimator_type,
        'k': k,
        'budget': X.shape[0]
    }
    estimator = SobolEstimator.create(config)
    
    # For each timestep t, calculate indices using data from max(0,t-6) to t
    for t in range(n_timesteps):
        start_idx = max(0, t - window_size + 1)
        end_idx = t + 1
        print(f"\nCalculating aggregated indices for timestep {t+1} using data from {start_idx+1} to {end_idx}")
        
        # Get data for current window
        Y_window = Y[:, start_idx:end_idx]
        
        # Calculate indices for each parameter
        for d in range(n_params):
            if estimator_type == 'PART':
                windowed_indices[d, t] = estimator.estimate_aggregated_index(X, Y_window, d)
    
    return windowed_indices

def plot_selected_sobol_indices(csv_file, threshold=None, manual_params=None, estimator_type='PART', k_value=4, dataset='', method='timestep', selected_params=None):
    df = pd.read_csv(csv_file, index_col=0)
    # Replace NaN values with 0
    sobol_indices = df.values
    sobol_indices = np.nan_to_num(sobol_indices, nan=0.0)
    
    # Get parameter names from DataFrame index
    param_names = df.index.tolist()
    
    # Calculate max indices for all parameters
    max_indices = np.max(sobol_indices, axis=1)
    
    # Initialize threshold_params
    threshold_params = []
    if threshold is not None:
        # Find parameters that exceed threshold at any timestep
        threshold_params = np.where(max_indices > threshold)[0]
    
    # If selected_params is provided, use it directly
    if selected_params is not None:
        if isinstance(selected_params, list):
            # If list of parameter names is provided, convert to indices
            selected_indices = [param_names.index(param) for param in selected_params]
        else:
            # If list of indices is provided, use directly
            selected_indices = selected_params
    else:
        # Combine threshold-based and manual parameters
        if manual_params is not None:
            selected_indices = np.unique(np.concatenate([threshold_params, manual_params]))
        else:
            selected_indices = threshold_params
    
    if len(selected_indices) == 0:
        print("No parameters selected for plotting")
        return
    
    # Create the plot
    plt.figure(figsize=(12, 8))
    timesteps = range(1, sobol_indices.shape[1] + 1)
    
    # Generate enough colors for all selected parameters
    import matplotlib.cm as cm
    colors = cm.rainbow(np.linspace(0, 1, len(selected_indices)))
    
    # Plot selected parameters
    for i, param_idx in enumerate(selected_indices):
        param_name = param_names[param_idx]
        label = f"{param_name} (max={max_indices[param_idx]:.3f})"
        if threshold is not None and param_idx in threshold_params:
            label += "*"  # Mark parameters that exceed threshold
        plt.plot(timesteps, sobol_indices[param_idx, :], 
                label=label, 
                color=colors[i], 
                alpha=0.8,
                linewidth=2)
    
    # Customize the plot
    plt.xlabel('Time Step')
    plt.ylabel('Sobol Index')
    title = f'Sobol Indices Over Time - {dataset}'
    if threshold is not None:
        title += f' (threshold > {threshold})'
    plt.title(title)
    plt.grid(True, alpha=0.3)
    
    # Add threshold line if applicable
    if threshold is not None:
        plt.axhline(y=threshold, color='r', linestyle='--', alpha=0.3, label='Threshold')
    
    # Add legend inside the plot
    plt.legend(loc='upper right', bbox_to_anchor=(1.15, 1), fontsize=12)
    
    # Adjust layout
    plt.tight_layout()
    
    # Save the plot with comprehensive filename
    save_filename = f'./ENISI/result/sobol_indices_{estimator_type}_k{k_value}_{dataset}_{method}_line_plot.png'
    plt.savefig(save_filename, bbox_inches='tight', dpi=300)
    print(f"Line plot saved as: {save_filename}")
    
    # Display the plot
    # plt.show()
    
    # Print summary
    print("\nSelected parameters:")
    for param_idx in selected_indices:
        param_name = param_names[param_idx]
        status = ""
        if threshold is not None and param_idx in threshold_params:
            status = "(exceeds threshold)"
        print(f"{param_name}: max value = {max_indices[param_idx]:.3f} {status}")

def plot_sobol_heatmap(csv_file, dataset, method, estimator_type='PART', k_value=4):
    # Enable LaTeX rendering
    plt.rcParams['text.usetex'] = True
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.size'] = 14  # Increase base font size
    
    # Read the data
    df = pd.read_csv(csv_file, index_col=0)
    
    # Replace NaN values with 0
    sobol_indices = df.values
    sobol_indices = np.nan_to_num(sobol_indices, nan=0.0)
    
    # Create LaTeX labels for parameters
    latex_labels = []
    for param in df.index:
        # Example: if parameter is 'bd', it will be converted to '$b_d$'
        # You can customize this mapping according to your needs
        if param == 'aT':
            latex_labels.append(r'$\alpha_T$')
        elif param == 'p17':
            latex_labels.append(r'$p_{17}$')
        elif param == 'anTreg':
            latex_labels.append(r'$\alpha_{nTreg}$')
        elif param == 'vT':
            latex_labels.append(r'$v_T$')
        elif param == 'a1':
            latex_labels.append(r'$a_1$')
        elif param == 'i1':
            latex_labels.append(r'$i_1$')
        elif param == 'y1':
            latex_labels.append(r'$y_1$')
        elif param == 'a2':
            latex_labels.append(r'$a_2$')
        elif param == 'i2':
            latex_labels.append(r'$i_2$')
        elif param == 'y2':
            latex_labels.append(r'$y_2$')
        elif param == 'ar':
            latex_labels.append(r'$a_r$')
        elif param == 'ir':
            latex_labels.append(r'$i_r$')
        elif param == 'yr':
            latex_labels.append(r'$y_r$')
        elif param == 'a17':
            latex_labels.append(r'$a_{17}$')
        elif param == 'i17':
            latex_labels.append(r'$i_{17}$')
        elif param == 'y17':
            latex_labels.append(r'$y_{17}$')
        elif param == 'vBM':
            latex_labels.append(r'$v_{BM}$')
        elif param == 'vBD':
            latex_labels.append(r'$v_{BD}$')
        elif param == 'vBs':
            latex_labels.append(r'$v_{Bs}$')
        elif param == 'vEC':
            latex_labels.append(r'$v_{EC}$')
        elif param == 'vEB':
            latex_labels.append(r'$v_{EB}$')
        elif param == 'br':
            latex_labels.append(r'$\beta_r$')
        elif param == 'uCE':
            latex_labels.append(r'$\mu_{ce}$')
        elif param == 'bd':
            latex_labels.append(r'$\beta_d$')
        elif param == 'uM1':
            latex_labels.append(r'$\mu_{M1}$')
        else:
            latex_labels.append(f'${param}$')  # Default: wrap in $...$
    
    # Create figure with larger size for better visibility
    plt.figure(figsize=(15, 8))
    
    # Create heatmap using seaborn
    heatmap = sns.heatmap(sobol_indices, 
                         cmap='YlOrRd',  # Yellow-Orange-Red colormap
                         xticklabels=50,  # Show every 50th timestep
                         yticklabels=latex_labels,  # Use LaTeX labels
                         cbar_kws={'label': 'generalized Sobol\' index'})
    
    # Customize the plot
    # plt.xlabel(r'$t$')  # LaTeX label for x-axis
    plt.xlabel('t')  # LaTeX label for y-axis
    # plt.title(f'Sobol Indices Heatmap - {dataset} ({estimator_type}, k={k_value}, {method})')
    
    # Rotate x-axis labels for better readability
    plt.xticks(rotation=0)
    
    # Adjust layout to prevent label cutoff
    # plt.tight_layout()
    
    # Save the plot with comprehensive filename
    save_filename = f'./ENISI/result/sobol_indices_{estimator_type}_k{k_value}_{dataset}_{method}_heatmap.png'
    plt.savefig(save_filename, bbox_inches='tight', dpi=300)
    print(f"Heatmap saved as: {save_filename}")
    
    # Display the plot
    # plt.show()
    
    # Print summary statistics
    print("\nSummary Statistics:")
    print(f"Maximum Sobol Index: {np.max(sobol_indices):.3f}")
    print(f"Average Sobol Index: {np.mean(sobol_indices):.3f}")
    max_indices = np.max(sobol_indices, axis=1)
    most_influential = np.argmax(max_indices)
    param_name = df.index[most_influential]
    print(f"Most influential parameter: {param_name} (max={max_indices[most_influential]:.3f})")

def plot_variance_across_time(dataset, save_dir='./ENISI/result'):
    data = pd.read_csv(f'ENISI/{dataset}.csv')
    
    # Get the number of parameters and timesteps
    n_params = 25  # Number of input parameters
    n_timesteps = 250  # Number of output timesteps
    
    # Get Y matrix (all output timesteps)
    Y = data.iloc[:, n_params+1:].values  # Skip 'Run' column and input parameters
    
    # Compute variance for each timestep
    variances = np.var(Y, axis=0)
    
    # Create time points array
    time_points = np.arange(1, Y.shape[1] + 1)
    
    # Create the plot
    plt.figure(figsize=(12, 6))
    plt.plot(time_points, variances, 'b-', linewidth=5)
    # plt.title(f'Variance of Response Across Time - {dataset}')
    plt.xlabel('t', fontsize=25)
        
    # Make axis lines thicker
    for spine in plt.gca().spines.values():
        spine.set_linewidth(2)
        
    # Make tick labels larger
    plt.xticks(fontsize=25)
    plt.yticks(fontsize=25)

    # plt.ylabel('Variance')
    # plt.grid(True, linestyle='--', alpha=0.7)
    
    # Add some statistics to the plot
    # mean_var = np.mean(variances)
    # max_var = np.max(variances)
    # plt.axhline(y=mean_var, color='r', linestyle='--', label=f'Mean Variance: {mean_var:.4f}')
    
    # Add legend
    # plt.legend()
    
    # Adjust layout to prevent label cutoff
    plt.tight_layout()
    
    # Save the plot
    save_filename = os.path.join(save_dir, f'variance_across_time_{dataset}.png')
    plt.savefig(save_filename, bbox_inches='tight', dpi=300)
    print(f"Variance plot saved as: {save_filename}")
    
    # Save variance data to CSV
    variance_df = pd.DataFrame({
        'Time_Step': time_points,
        'Variance': variances
    })
    csv_filename = os.path.join(save_dir, f'variance_across_time_{dataset}.csv')
    variance_df.to_csv(csv_filename, index=False)
    print(f"Variance data saved as: {csv_filename}")

def plot_combined_methods(csv_files, selected_params, dataset='', estimator_type='PART', k_value=4):
    """
    Plot Sobol indices from different methods together for selected parameters.
    
    Args:
        csv_files: Dictionary mapping method names to their CSV file paths
        selected_params: List of parameter names to plot
        dataset: Name of the dataset
        estimator_type: Type of estimator used
        k_value: k value used in calculations
    """
    # Enable LaTeX rendering
    plt.rcParams['text.usetex'] = True
    plt.rcParams['font.family'] = 'serif'
    
    # Read all CSV files
    dfs = {}
    param_names = None
    for method, csv_file in csv_files.items():
        if not os.path.exists(csv_file):
            print(f"Error: CSV file {csv_file} not found!")
            continue
        df = pd.read_csv(csv_file, index_col=0)
        dfs[method] = df
        if param_names is None:
            param_names = df.index.tolist()
    
    if not dfs:
        print("No valid CSV files found!")
        return
    
    # Convert parameter names to indices
    selected_indices = [param_names.index(param) for param in selected_params]
    
    # Create the plot
    plt.figure(figsize=(15, 8))
    
    # Generate enough colors for all methods
    import matplotlib.cm as cm
    method_colors = cm.rainbow(np.linspace(0, 1, len(dfs)))
    
    # Plot for each selected parameter
    for param_idx in selected_indices:
        param_name = param_names[param_idx]
        plt.subplot(len(selected_indices), 1, selected_indices.index(param_idx) + 1)
        
        # Plot each method
        for (method, df), color in zip(dfs.items(), method_colors):
            sobol_indices = df.values[param_idx]
            timesteps = range(1, len(sobol_indices) + 1)
            if method == 'timestep':
                label = 'Standard Sobol\' Index'  # Standard Sobol index
            elif method == 'iterative':
                label = 'Generalized Sobol\' Index'  # Iterative Sobol index
            elif method == 'windowed':
                label = 'Generalized Sobol\' Index'  # Windowed Sobol index
            plt.plot(timesteps, sobol_indices, 
                    label=label,
                    color=color,
                    alpha=0.8,
                    linewidth=5)
        
        # Customize each subplot
        # plt.title(f'Parameter: {param_name}')
        plt.xlabel('t', fontsize=25)
        # plt.ylabel('Sobol Index')
        # plt.grid(True, alpha=0.3)
        plt.legend(fontsize=25)
        
        # Make axis lines thicker
        for spine in plt.gca().spines.values():
            spine.set_linewidth(2)
            
        # Make tick labels larger
        plt.xticks(fontsize=25)
        plt.yticks(fontsize=25)
    
    # Add overall title
    # plt.suptitle(f'Comparison of Sobol Indices Methods - {dataset}\n({estimator_type}, k={k_value})', 
    #              y=1.02)
    
    # Adjust layout
    # plt.tight_layout()
    
    # Save the plot
    save_filename = f'./ENISI/result/sobol_indices_{estimator_type}_k{k_value}_{dataset}_combined_methods.png'
    plt.savefig(save_filename, bbox_inches='tight', dpi=300)
    print(f"Combined methods plot saved as: {save_filename}")

def analyze_single_factor_window_sizes(X, Y, param_names, target_param, window_sizes=[7, 14, 28, 56], estimator_type='PART', dataset='M1_LP', k=5):
    # Enable LaTeX rendering
    plt.rcParams['text.usetex'] = True
    plt.rcParams['font.family'] = 'serif'
    
    # Find the index of the target parameter
    if isinstance(param_names, np.ndarray):
        param_names = param_names.tolist()
    param_idx = param_names.index(target_param)
    n_timesteps = Y.shape[1]
    
    # Create directory for saving results if it doesn't exist
    save_dir = f'./ENISI/single_factor_window_size'
    os.makedirs(save_dir, exist_ok=True)
    
    # Initialize matrix to store results for each window size
    results = np.zeros((len(window_sizes), n_timesteps))
    
    # Calculate indices for each window size
    for i, window_size in enumerate(window_sizes):
        # Define the filename for this window size
        result_file = f'{save_dir}/{dataset}_window_{window_size}_{estimator_type}_k{k}.csv'
        
        if os.path.exists(result_file):
            print(f"\nLoading existing results for window size {window_size}...")
            windowed_indices = pd.read_csv(result_file, index_col=0).values
        else:
            print(f"\nCalculating indices for window size {window_size}...")
            windowed_indices = calculate_windowed_aggregated_sobol_indices(
                X, Y, param_names, 
                window_size=window_size,
                estimator_type=estimator_type, 
                k=k
            )
            # Save the results as CSV
            df = pd.DataFrame(windowed_indices, index=param_names)
            df.to_csv(result_file)
            print(f"Results saved to {result_file}")
        
        results[i, :] = windowed_indices[param_idx, :]
    
    # Create the plot
    plt.figure(figsize=(12, 6))
    
    # Define line styles and markers
    # line_styles = ['-', '--', '-.', ':', '-', '--']
    markers = ['o', 's', '^', 'D', 'v', '>']  # circle, square, triangle up, diamond, triangle down, triangle right
    
    # Generate colors for different window sizes
    colors = plt.cm.viridis(np.linspace(0, 1, len(window_sizes)))
    
    # Plot results for each window size
    for i, window_size in enumerate(window_sizes):
        plt.plot(range(1, n_timesteps + 1), results[i, :], 
                label=f'$\\Delta t = {window_size}$',
                color=colors[i],
                # linestyle=line_styles[i],
                marker=markers[i],
                markersize=4,
                markevery=10,  # Add marker every 10 points
                linewidth=2)
    
    # Customize the plot
    plt.xlabel('$t$')
    # plt.ylabel('$S_i(t)$')
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    # Adjust layout
    plt.tight_layout()
    
    # Save the plot
    save_filename = f'{save_dir}/sobol_indices_{target_param}_{estimator_type}_k{k}_{dataset}_window_sizes.png'
    plt.savefig(save_filename, bbox_inches='tight', dpi=300)
    print(f"Window size analysis plot saved as: {save_filename}")
    
    return results


# Example usage:
if __name__ == "__main__":
     # Configuration
    config = {
        'dataset': 'M1_LP', # 'M0_LP', 'M1_LP', 'M2_LP', 'iTreg_GLN'
        'estimator_type': 'PART',
        'k_value': 4,
        'threshold': 0,
        'method': 'windowed',  # 'timestep', 'aggregated', or 'iterative'
        'selected_params': ['bd'] # Use actual parameter names from factor_info.txt
    }

    def calculate_indices():
        """Calculate Sobol indices and save to CSV"""
        # Prepare data
        X, Y, param_names = prepare_ENISI_data(config['dataset'])
        
        # Plot variance across time
        print("\nComputing and plotting variance across time...")
        plot_variance_across_time(config['dataset'])
        
        # Define CSV filename
        csv_filename = f'./ENISI/result/sobol_indices_{config["estimator_type"]}_k{config["k_value"]}_{config["dataset"]}_{config["method"]}.csv'
        
        # Calculate indices based on method
        if config['method'] == 'timestep':
            sobol_indices = calculate_sobol_indices(X, Y, param_names, 
                                                  estimator_type=config['estimator_type'], 
                                                  k=config['k_value'])
            df = pd.DataFrame(
                sobol_indices,
                index=param_names,
                columns=[f"t_{t+1}" for t in range(sobol_indices.shape[1])]
            )
            
        elif config['method'] == 'iterative':
            sobol_indices = calculate_iterative_aggregated_sobol_indices(X, Y, param_names, 
                                                                       estimator_type=config['estimator_type'], 
                                                                       k=config['k_value'])
            df = pd.DataFrame(
                sobol_indices,
                index=param_names,
                columns=[f"t_{t+1}" for t in range(sobol_indices.shape[1])]
            )
            
        elif config['method'] == 'windowed':
            sobol_indices = calculate_windowed_aggregated_sobol_indices(X, Y, param_names, 
                                                                      window_size=28,
                                                                      estimator_type=config['estimator_type'], 
                                                                      k=config['k_value'])
            df = pd.DataFrame(
                sobol_indices,
                index=param_names,
                columns=[f"window_{w+1}" for w in range(sobol_indices.shape[1])]
            )
            
        else:  # aggregated
            sobol_indices = calculate_aggregated_sobol_indices(X, Y, param_names, 
                                                             estimator_type=config['estimator_type'], 
                                                             k=config['k_value'])
            df = pd.DataFrame(
                sobol_indices.reshape(-1, 1),
                index=param_names,
                columns=['Aggregated_Index']
            )
        
        # Save results
        df.to_csv(csv_filename)
        print(f"\nSobol indices have been saved to {csv_filename}")
        
        return csv_filename
    
    def plot_indices(csv_file=None, selected_params=None):
        """Plot Sobol indices from CSV file"""
        # If no CSV file provided, construct filename
        if csv_file is None:
            csv_file = f'./ENISI/result/sobol_indices_{config["estimator_type"]}_k{config["k_value"]}_{config["dataset"]}_{config["method"]}.csv'
        
        if not os.path.exists(csv_file):
            print(f"Error: CSV file {csv_file} not found!")
            return
        
        # Create visualizations
        if config['method'] != 'aggregated': 
            plot_selected_sobol_indices(csv_file, 
                                      threshold=config['threshold'],
                                      manual_params=None,
                                      estimator_type=config['estimator_type'],
                                      k_value=config['k_value'],
                                      dataset=config['dataset'],
                                      method=config['method'],
                                      selected_params=config.get('selected_params', None))
            
            plot_sobol_heatmap(csv_file,
                              dataset=config['dataset'],
                              method=config['method'],
                              estimator_type=config['estimator_type'],
                              k_value=config['k_value'])
        else:
            # For aggregated method, create a bar plot
            df = pd.read_csv(csv_file, index_col=0)
            sorted_df = df.sort_values(df.columns[0], ascending=True)  # Sort ascending for bottom-to-top bar plot
            
            # Create LaTeX labels for parameters
            latex_labels = []
            for param in sorted_df.index:
                if param == 'aT':
                    latex_labels.append(r'$\alpha_T$')
                elif param == 'p17':
                    latex_labels.append(r'$p_{17}$')
                elif param == 'anTreg':
                    latex_labels.append(r'$\alpha_{nTreg}$')
                elif param == 'vT':
                    latex_labels.append(r'$v_T$')
                elif param == 'a1':
                    latex_labels.append(r'$a_1$')
                elif param == 'i1':
                    latex_labels.append(r'$i_1$')
                elif param == 'y1':
                    latex_labels.append(r'$y_1$')
                elif param == 'a2':
                    latex_labels.append(r'$a_2$')
                elif param == 'i2':
                    latex_labels.append(r'$i_2$')
                elif param == 'y2':
                    latex_labels.append(r'$y_2$')
                elif param == 'ar':
                    latex_labels.append(r'$a_r$')
                elif param == 'ir':
                    latex_labels.append(r'$i_r$')
                elif param == 'yr':
                    latex_labels.append(r'$y_r$')
                elif param == 'a17':
                    latex_labels.append(r'$a_{17}$')
                elif param == 'i17':
                    latex_labels.append(r'$i_{17}$')
                elif param == 'y17':
                    latex_labels.append(r'$y_{17}$')
                elif param == 'vBM':
                    latex_labels.append(r'$v_{BM}$')
                elif param == 'vBD':
                    latex_labels.append(r'$v_{BD}$')
                elif param == 'vBs':
                    latex_labels.append(r'$v_{Bs}$')
                elif param == 'vEC':
                    latex_labels.append(r'$v_{EC}$')
                elif param == 'vEB':
                    latex_labels.append(r'$v_{EB}$')
                elif param == 'br':
                    latex_labels.append(r'$\beta_r$')
                elif param == 'uCE':
                    latex_labels.append(r'$\mu_{ce}$')
                elif param == 'bd':
                    latex_labels.append(r'$\beta_d$')
                elif param == 'uM1':
                    latex_labels.append(r'$\mu_{M1}$')
                else:
                    latex_labels.append(f'${param}$')
            
            plt.figure(figsize=(10, 8))
            bars = plt.barh(range(len(sorted_df)), sorted_df[sorted_df.columns[0]])
            
            # Customize the plot
            plt.yticks(range(len(sorted_df)), latex_labels)
            
            # Add value labels on the bars
            for i, bar in enumerate(bars):
                width = bar.get_width()
                plt.text(width, bar.get_y() + bar.get_height()/2, 
                        f'{width:.3f}', 
                        ha='left', va='center', fontsize=8)
            
            # plt.tight_layout()
            
            # Save the plot with comprehensive filename
            save_filename = f'./ENISI/result/sobol_indices_{config["estimator_type"]}_k{config["k_value"]}_{config["dataset"]}_{config["method"]}_barplot.png'
            plt.savefig(save_filename, bbox_inches='tight', dpi=300)
            print(f"Bar plot saved as: {save_filename}")
    
    # Calculate indices and save to CSV
    # csv_filename = calculate_indices()
    
    # Plot from existing CSV (you can specify a different CSV file if needed)
    # plot_indices(csv_file=csv_filename)  # or plot_indices("path/to/your/file.csv")
    
    # Plot combined methods using existing CSV files
    methods = ['timestep', 'windowed']
    csv_files = {}
    for method in methods:
        csv_file = f'./ENISI/result/sobol_indices_{config["estimator_type"]}_k{config["k_value"]}_{config["dataset"]}_{method}.csv'
        if os.path.exists(csv_file):
            csv_files[method] = csv_file
        else:
            print(f"Warning: CSV file for {method} not found: {csv_file}")
    
    # # Plot combined methods
    if csv_files:
        plot_combined_methods(csv_files, 
                            selected_params=config['selected_params'],
                            dataset=config['dataset'],
                            estimator_type=config['estimator_type'],
                            k_value=config['k_value'])
    
    plot_variance_across_time('M1_LP')

    # Example usage of the new function
    def analyze_window_sizes():
        # Prepare data
        X, Y, param_names = prepare_ENISI_data(config['dataset'])
        print(param_names)
        
        # Define window sizes to analyze
        window_sizes = [1, 4, 12, 28, 56, 84]
        
        # Choose a parameter to analyze (e.g., 'aT')
        
        # ['aT' 'p17' 'anTreg' 'vT' 'a1' 'i1' 'y1' 'a2' 'i2' 'y2' 'ar' 'ir' 'yr' 'a17' 'i17' 'y17' 'vBM' 'vBD' 'vBs' 'vEC' 'vEB' 'br' 'uCE' 'bd' 'uM1']
        # target_param = 'vEC'
        
        for target_param in param_names:
            # Run the analysis
            results = analyze_single_factor_window_sizes(
                X, Y, param_names,
                target_param=target_param,
                window_sizes=window_sizes,
                estimator_type=config['estimator_type'],
                dataset=config['dataset'],
                k=config['k_value']
            )
        
        return results

    # Uncomment to run the window size analysis
    # analyze_window_sizes()