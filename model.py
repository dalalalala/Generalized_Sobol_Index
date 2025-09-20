import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from abc import ABC, abstractmethod
from scipy.spatial.distance import cdist
from statsmodels.nonparametric.kernel_regression import KernelReg
import math

class SobolEstimator(ABC):
    _registry = {}
    
    @classmethod
    def register(cls, name):
        def decorator(wrapped_class):
            cls._registry[name] = wrapped_class
            return wrapped_class
        return decorator
    
    @classmethod
    def create(cls, config):
        estimator_type = config['estimator']
        if estimator_type not in cls._registry:
            raise ValueError(f"Estimator type {estimator_type} not supported")
        return cls._registry[estimator_type](config)
    
    @classmethod
    def get_all_estimators(cls):
        return list(cls._registry.keys())

    @abstractmethod
    def estimate_index(self, X, Y, d):
        pass
        
    @property
    def requires_training(self):
        return hasattr(self, 'model')

    def train(self, X, Y, d, config):
        return self
        
    def bootstrap_estimate(self, X, Y, d, k=1):
        if isinstance(X, torch.Tensor):
            X = X.numpy()
        if isinstance(Y, torch.Tensor):
            Y = Y.squeeze().numpy()
            
        n_samples = len(X)
        bootstrap_estimates = np.zeros(k)
        
        for i in range(k):
            # Generate bootstrap sample indices
            indices = np.random.choice(n_samples, size=n_samples, replace=True)
            X_boot = X[indices]
            Y_boot = Y[indices]
            
            # Compute Sobol index for this bootstrap sample
            bootstrap_estimates[i] = self.estimate_index(X_boot, Y_boot, d)
        
        # Compute statistics
        mean_estimate = np.mean(bootstrap_estimates)
        var_estimate = np.var(bootstrap_estimates)
        
        # Compute 95% confidence intervals
        ci_lower = np.percentile(bootstrap_estimates, 2.5)
        ci_upper = np.percentile(bootstrap_estimates, 97.5)
        
        return {
            'mean': mean_estimate,
            'variance': var_estimate,
            'ci_lower': ci_lower,
            'ci_upper': ci_upper,
            'bootstrap_samples': bootstrap_estimates
        }

    def subsample_estimate(self, X, Y, d, k=1, m=None):
        if isinstance(X, torch.Tensor):
            X = X.numpy()
        if isinstance(Y, torch.Tensor):
            Y = Y.squeeze().numpy()
            
        n_samples = len(X)
        if m is None:
            m = n_samples // 2  # Default to half the sample size
        
        if m >= n_samples:
            raise ValueError(f"Subsample size m={m} must be less than total samples n={n_samples}")
            
        subsample_estimates = np.zeros(k)
        
        for i in range(k):
            # Generate subsample indices without replacement
            indices = np.random.choice(n_samples, size=m, replace=False)
            X_sub = X[indices]
            Y_sub = Y[indices]
            
            # Compute Sobol index for this subsample
            subsample_estimates[i] = self.estimate_index(X_sub, Y_sub, d, m)
        
        # Compute statistics
        mean_estimate = np.mean(subsample_estimates)
        var_estimate = np.var(subsample_estimates) * m / n_samples

        # Compute 95% confidence intervals
        ci_lower = np.percentile(subsample_estimates, 2.5)
        ci_upper = np.percentile(subsample_estimates, 97.5)
        
        return {
            'mean': mean_estimate,
            'variance': var_estimate,
            'ci_lower': ci_lower,
            'ci_upper': ci_upper,
            'subsample_samples': subsample_estimates,
            'subsample_size': m
        }

@SobolEstimator.register("RANK")
class RankSobolEstimator(SobolEstimator):
    def __init__(self, config):
        self.config = config
        self.k = config.get('k')

    def _find_first_different(self, Y_sorted, current_idx, max_idx):
        current_value = Y_sorted[current_idx]
        for idx in range(current_idx + 1, max_idx):
            if Y_sorted[idx] != current_value:
                return Y_sorted[idx]
        return current_value

    def estimate_index(self, X, Y, d, budget=None):
        if isinstance(X, torch.Tensor):
            X = X.numpy()
        if isinstance(Y, torch.Tensor):
            Y = Y.squeeze().numpy()

        if budget is None:
            budget = self.config.get('budget')

        Y_mean = Y.mean()
        Y_squared_mean = (Y ** 2).mean()

        Xd_order = X[:, d].argsort()
        Y_sorted = Y[Xd_order]

        YY_sum = 0

        for offset in range(1, self.k + 1):
            # For each element in Y_sorted[:-offset]
            for i in range(len(Y_sorted) - offset):
                current_y = Y_sorted[i]
                next_y = Y_sorted[i + offset]
                
                # If adjacent elements are the same, find first different value
                if current_y == next_y:
                    next_y = self._find_first_different(Y_sorted, i + offset, len(Y_sorted))
                
                YY_sum += current_y * next_y

        YY_sum = YY_sum / self.k

        numerator = YY_sum / (budget - self.k) - Y_mean ** 2
        denominator = Y_squared_mean - Y_mean ** 2
        S = numerator / denominator

        return float(S)

@SobolEstimator.register("PART")
class PartitionSobolEstimator(SobolEstimator):
    def __init__(self, config):
        self.config = config
        self.k = config.get('k')
        

    def _get_input_range(self, X, d):
        x_min, x_max = X[:, d].min(), X[:, d].max()
        padding = 0.05 * (x_max - x_min)  # 5% padding
        return [x_min - padding, x_max + padding]

    def estimate_index(self, X, Y, d):
        if isinstance(X, torch.Tensor):
            X = X.numpy()
        if isinstance(Y, torch.Tensor):
            Y = Y.squeeze().numpy()

        budget = Y.shape[0]

        Y_mean = Y.mean()
        Y_squared_mean = (Y ** 2).mean()

        # lb, ub = self.config.get('input_range')
        lb, ub = self._get_input_range(X, d)

        edges = np.linspace(lb, ub, self.k + 1)
        x_grid_idx = np.digitize(X[:, d], edges) - 1

        # Pre-calculate means for each grid
        grid_sums = np.bincount(x_grid_idx, weights=Y, minlength=self.k)
        grid_counts = np.bincount(x_grid_idx, minlength=self.k)
        grid_means = np.divide(grid_sums, grid_counts, out=np.zeros_like(grid_sums), where=grid_counts!=0)

        # Calculate YY_sum using vectorized operations
        YY_sum = np.sum(Y * grid_means[x_grid_idx])

        numerator = YY_sum / budget - Y_mean ** 2
        denominator = Y_squared_mean - Y_mean ** 2
        S = numerator / denominator

        return float(S)

    def estimate_aggregated_index(self, X, Y, d):
        if isinstance(X, torch.Tensor):
            X = X.numpy()
        if isinstance(Y, torch.Tensor):
            Y = Y.squeeze().numpy()

        budget = self.config.get('budget')
        Y_dimension = Y.shape[1]
        
        # Initialize sums for numerator and denominator
        numerator_sum = 0
        denominator_sum = 0
        
        # Get partitions for current parameter
        lb, ub = self._get_input_range(X, d)
        edges = np.linspace(lb, ub, self.k + 1)
        x_grid_idx = np.digitize(X[:, d], edges) - 1
        
        # Calculate aggregated components across all timesteps
        for t in range(Y_dimension):
            y = Y[:, t]
            y_mean = y.mean()
            y_squared_mean = (y ** 2).mean()
            
            YY_sum = 0
            for j in range(budget):
                Y_same_grid = y[x_grid_idx == x_grid_idx[j]]
                YY_sum += y[j] * Y_same_grid.mean()
            
            # Calculate components for this timestep
            numerator = YY_sum / budget - y_mean ** 2
            denominator = y_squared_mean - y_mean ** 2
            
            # Add to sums
            numerator_sum += numerator
            denominator_sum += denominator
        
        # Calculate final Sobol index using aggregated components
        if denominator_sum > 0:  # Avoid division by zero
            S = numerator_sum / denominator_sum
        else:
            S = 0
            
        return float(S)

@SobolEstimator.register("NN")
class NearestNeighborSobolEstimator(SobolEstimator):
    def __init__(self, config):
        self.config = config
        self.k = config.get('k')

    def estimate_index(self, X, Y, d):
        if isinstance(X, torch.Tensor):
            X = X.numpy()
        if isinstance(Y, torch.Tensor):
            Y = Y.squeeze().numpy()

        budget = self.config.get('budget')

        Y_mean = Y.mean()
        Y_squared_mean = (Y ** 2).mean()

        X_d = X[:, d].reshape(-1, 1)
        
        D = cdist(X_d, X_d, metric='sqeuclidean')

        np.fill_diagonal(D, np.inf)

        N = np.argpartition(D, self.k, axis=1)[:, :self.k]

        Y_neighbors = Y[N]
        Y_neighbors_mean = Y_neighbors.mean(axis=1)
        YY_sum = np.sum(Y * Y_neighbors_mean)

        numerator = YY_sum / budget - Y_mean ** 2
        denominator = Y_squared_mean - Y_mean ** 2
        S = numerator / denominator

        return float(S)

@SobolEstimator.register("KERNEL")
class KernelSobolEstimator(SobolEstimator):
    def __init__(self, config):
        self.config = config
        self.k = config.get('k', 5)  # Use k for initial bandwidth estimation

    def _compute_bandwidth(self, X_d):
        """
        Compute bandwidth using a robust method based on nearest neighbors
        """
        # Sort the distances to k-th nearest neighbor for each point
        D = cdist(X_d, X_d, metric='sqeuclidean')
        np.fill_diagonal(D, np.inf)
        kth_distances = np.partition(D, self.k, axis=1)[:, self.k]
        # Use median of k-th nearest neighbor distances as bandwidth
        return np.median(np.sqrt(kth_distances))

    def estimate_index(self, X, Y, d):
        if isinstance(X, torch.Tensor):
            X = X.numpy()
        if isinstance(Y, torch.Tensor):
            Y = Y.squeeze().numpy()

        budget = self.config.get('budget')

        Y_mean = Y.mean()
        Y_squared_mean = (Y ** 2).mean()

        # Extract the d-th dimension
        X_d = X[:, d].reshape(-1, 1)
        
        # Compute bandwidth based on k-nearest neighbors
        bandwidth = self._compute_bandwidth(X_d)
        
        # Compute pairwise distances
        D = cdist(X_d, X_d, metric='sqeuclidean')
        
        # Compute kernel weights (using Gaussian kernel)
        K = np.exp(-0.5 * D / (bandwidth ** 2))
        np.fill_diagonal(K, 0)  # Exclude self-distances
        
        # Normalize weights
        K = K / K.sum(axis=1, keepdims=True)
        
        # Compute kernel-weighted means (conditional expectations)
        Y_kernel_means = K @ Y

        # Compute the final estimator
        YY_sum = np.sum(Y * Y_kernel_means)
        
        numerator = YY_sum / budget - Y_mean ** 2
        denominator = Y_squared_mean - Y_mean ** 2
        S = numerator / denominator

        return float(S)

class GenerativeEstimator(SobolEstimator):
    def __init__(self, model):
        self.model = model
    
    def estimate_index(self, X, Y, d):
        # Get conditional predictions
        x_i = X[:, d].unsqueeze(1)
        reconstructed_y = self.model.generate(x_i)
        reconstructed_y = reconstructed_y.squeeze()

        # Ensure Y and reconstructed_y have same dimensions
        Y = Y.squeeze()
        Y_mean = torch.mean(Y)
        Y_squared_mean = torch.mean(Y ** 2)

        # Calculate numerator using batch size
        budget = X.size(0)
        YY_sum = torch.sum(reconstructed_y * Y)
        reconstructed_mean = torch.mean(reconstructed_y)
        numerator = YY_sum / budget - reconstructed_mean * Y_mean

        denominator = Y_squared_mean - Y_mean ** 2
        return (numerator / denominator).item()

    def train(self, X, Y, d, config):
        """Training method for generative models."""
        dataset = TensorDataset(X, Y)
        dataloader = DataLoader(dataset, batch_size=config['batch_size'], shuffle=True)
        
        optimizer = torch.optim.Adam(self.model.parameters(), lr=config['learning_rate'])
        criterion = torch.nn.MSELoss()   # TODO: Use BCELoss

        for epoch in range(config['epochs']):
            for batch_x, batch_y in dataloader:
                x_i = batch_x[:, d].unsqueeze(1)
                loss = self._compute_loss(x_i, batch_y, criterion, config)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
        return self

    @abstractmethod
    def _compute_loss(self, x_i, batch_y, criterion, config):
        """Compute the loss for a specific generative model."""
        pass

@SobolEstimator.register("VAE")
class VAESobolEstimator(GenerativeEstimator):
    def __init__(self, config):
        model = ConditionalVAE(
            input_dim=1,
            latent_dim=config['latent_dim'],
            output_dim=1,
            hidden_layers=config['hidden_layers']
        )
        super().__init__(model)
        self.config = config

    def _compute_loss(self, x_i, batch_y, criterion, config):
        reconstructed_y, mu, log_var = self.model(x_i, batch_y)
        reconstruction_loss = criterion(reconstructed_y, batch_y)
        kl_divergence = -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp())
        return reconstruction_loss + config['beta'] * kl_divergence / batch_y.size(0)

class ConditionalVAE(nn.Module):
    def __init__(self, input_dim, latent_dim, output_dim, hidden_layers):
        super(ConditionalVAE, self).__init__()
        layers = []
        prev_dim = input_dim + output_dim

        # Dynamic encoder layers
        for h in hidden_layers:
            layers.append(nn.Linear(prev_dim, h))
            layers.append(nn.ReLU())
            prev_dim = h
        layers.append(nn.Linear(prev_dim, latent_dim * 2))  # Mean and log variance
        self.encoder = nn.Sequential(*layers)

        # Dynamic decoder layers
        layers = []
        prev_dim = input_dim + latent_dim
        for h in hidden_layers:
            layers.append(nn.Linear(prev_dim, h))
            layers.append(nn.ReLU())
            prev_dim = h
        layers.append(nn.Linear(prev_dim, output_dim))
        self.decoder = nn.Sequential(*layers)

        self.latent_dim = latent_dim

    def reparameterize(self, mu, log_var):
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x, y):
        xy = torch.cat([x, y], dim=1)
        encoded = self.encoder(xy)
        mu, log_var = torch.chunk(encoded, 2, dim=1)
        z = self.reparameterize(mu, log_var)
        zx = torch.cat([x, z], dim=1)
        return self.decoder(zx), mu, log_var

    def generate(self, x, n_samples=1):
        z = torch.randn((x.size(0), self.latent_dim))
        zx = torch.cat([x, z], dim=1)
        return self.decoder(zx)
    

@SobolEstimator.register("PARTS")
class PartitionStochasticSobolEstimator(SobolEstimator):
    def __init__(self, config):
        self.config = config
        self.k = config.get('k')
        

    def _get_input_range(self, X, d):
        x_min, x_max = X[:, d].min(), X[:, d].max()
        padding = 0.05 * (x_max - x_min)  # 5% padding
        return [x_min - padding, x_max + padding]
    
    def estimate_denominator(self, X, Y):
        if isinstance(X, torch.Tensor):
            X = X.numpy()
        if isinstance(Y, torch.Tensor):
            Y = Y.squeeze().numpy()

        d = X.shape[1]
        x_grid_all = np.zeros((X.shape[0], d))
        for i in range(d):
            lb, ub = self._get_input_range(X, i)
            edges = np.linspace(lb, ub, self.k + 1)
            x_grid_idx = np.digitize(X[:, i], edges) - 1
            x_grid_all[:, i] = x_grid_idx

        Y_mean = Y.mean()
        Y_squared_mean = 0
        for j in range(X.shape[0]):
            Y_same_grid = Y[x_grid_all[j] == x_grid_all]
            Y_squared_mean += Y[j] * Y_same_grid.mean()
        
        denominator = Y_squared_mean - Y_mean ** 2
        return float(denominator)


    def estimate_index(self, X, Y, d):
        if isinstance(X, torch.Tensor):
            X = X.numpy()
        if isinstance(Y, torch.Tensor):
            Y = Y.squeeze().numpy()

        budget = self.config.get('budget')

        Y_mean = Y.mean()
        Y_squared_mean = (Y ** 2).mean()

        lb, ub = self._get_input_range(X, d)

        edges = np.linspace(lb, ub, self.k + 1)

        x_grid_idx = np.digitize(X[:, d], edges) - 1

        YY_sum = 0

        for j in range(budget):
            Y_same_grid = Y[x_grid_idx == x_grid_idx[j]]
            YY_sum += Y[j] * Y_same_grid.mean()

        numerator = YY_sum / budget - Y_mean ** 2
        denominator = self.estimate_denominator(X, Y)
        S = numerator / denominator

        return float(S)

    def estimate_aggregated_index(self, X, Y, d):
        if isinstance(X, torch.Tensor):
            X = X.numpy()
        if isinstance(Y, torch.Tensor):
            Y = Y.squeeze().numpy()

        budget = self.config.get('budget')
        Y_dimension = Y.shape[1]
        
        # Initialize sums for numerator and denominator
        numerator_sum = 0
        denominator_sum = 0
        
        # Get partitions for current parameter
        lb, ub = self._get_input_range(X, d)
        edges = np.linspace(lb, ub, self.k + 1)
        x_grid_idx = np.digitize(X[:, d], edges) - 1
        
        # Calculate aggregated components across all timesteps
        for t in range(Y_dimension):
            y = Y[:, t]
            y_mean = y.mean()
            y_squared_mean = (y ** 2).mean()
            
            YY_sum = 0
            for j in range(budget):
                Y_same_grid = y[x_grid_idx == x_grid_idx[j]]
                YY_sum += y[j] * Y_same_grid.mean()
            
            # Calculate components for this timestep
            numerator = YY_sum / budget - y_mean ** 2
            denominator = self.estimate_denominator(X, Y)
            
            # Add to sums
            numerator_sum += numerator
            denominator_sum += denominator
        
        # Calculate final Sobol index using aggregated components
        if denominator_sum > 0:  # Avoid division by zero
            S = numerator_sum / denominator_sum
        else:
            S = 0
            
        return float(S)