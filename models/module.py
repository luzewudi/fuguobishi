import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, TensorDataset
import pandas as pd
import numpy as np
import math

class FeatureExtractor(nn.Module):
    def __init__(self, num_latent, hidden_size, num_layers=1):
        super(FeatureExtractor, self).__init__()
        self.num_latent = num_latent
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        self.normalize = nn.LayerNorm(num_latent)
        self.linear = nn.Linear(num_latent, num_latent)
        self.leakyrelu = nn.LeakyReLU()
        self.gru = nn.GRU(num_latent, hidden_size, num_layers, batch_first=True)

    def forward(self, x):
        x = self.normalize(x)
        out = self.linear(x)
        out = self.leakyrelu(out)
        stock_latent, _ = self.gru(out)
        return stock_latent[:,-1,:]

class FactorEncoder(nn.Module):
    def __init__(self, num_factors, num_portfolio, hidden_size):
        super(FactorEncoder, self).__init__()
        self.num_factors = num_factors
        self.linear = nn.Linear(hidden_size, num_portfolio)
        self.softmax = nn.Softmax(dim=0)
        
        self.linear_mu = nn.Linear(num_portfolio, num_factors)
        self.linear_sigma = nn.Linear(num_portfolio, num_factors)
        self.softplus = nn.Softplus()
        
    def mapping_layer(self, portfolio_return):
        mean = self.linear_mu(portfolio_return.squeeze(1))
        sigma = self.softplus(self.linear_sigma(portfolio_return.squeeze(1)))
        return mean, sigma
    
    def forward(self, stock_latent, returns):
        weights = self.linear(stock_latent)
        weights = self.softmax(weights)
        if returns.dim() == 1:
            returns = returns.unsqueeze(1)
        portfolio_return = torch.mm(weights.transpose(1,0), returns)
        return self.mapping_layer(portfolio_return)

class AlphaLayer(nn.Module):
    def __init__(self, hidden_size):
        super(AlphaLayer, self).__init__()
        self.linear1 = nn.Linear(hidden_size, hidden_size)
        self.leakyrelu = nn.LeakyReLU()
        self.mu_layer = nn.Linear(hidden_size, 1)
        self.sigma_layer = nn.Linear(hidden_size, 1)
        self.softplus = nn.Softplus()
        
    def forward(self, stock_latent):
        stock_latent = self.linear1(stock_latent)
        stock_latent = self.leakyrelu(stock_latent)
        alpha_mu = self.mu_layer(stock_latent)
        alpha_sigma = self.sigma_layer(stock_latent)
        return alpha_mu, self.softplus(alpha_sigma)
        
class BetaLayer(nn.Module):
    def __init__(self, hidden_size, num_factors):
        super(BetaLayer, self).__init__()
        self.linear1 = nn.Linear(hidden_size, num_factors)
    
    def forward(self, stock_latent):
        beta = self.linear1(stock_latent)
        return beta
        
class FactorDecoder(nn.Module):
    def __init__(self, alpha_layer, beta_layer):
        super(FactorDecoder, self).__init__()
        self.alpha_layer = alpha_layer
        self.beta_layer = beta_layer
    
    def reparameterize(self, mu, sigma):
        eps = torch.randn_like(sigma)
        return mu + eps * sigma
    
    def forward(self, stock_latent, factor_mu, factor_sigma):
        alpha_mu, alpha_sigma = self.alpha_layer(stock_latent)
        beta = self.beta_layer(stock_latent)
        factor_mu = factor_mu.view(-1, 1)
        factor_sigma = factor_sigma.view(-1, 1)
        factor_sigma[factor_sigma == 0] = 1e-6
        mu = alpha_mu + torch.matmul(beta, factor_mu)
        sigma = torch.sqrt(alpha_sigma**2 + torch.matmul(beta**2, factor_sigma**2) + 1e-6)
        return self.reparameterize(mu, sigma)

    def predict_mean(self, stock_latent, factor_mu):
        alpha_mu, alpha_sigma = self.alpha_layer(stock_latent)
        beta = self.beta_layer(stock_latent)
        factor_mu = factor_mu.view(-1, 1)
        mu = alpha_mu + torch.matmul(beta, factor_mu)
        return mu

class AttentionLayer(nn.Module):
    def __init__(self, hidden_size):
        super(AttentionLayer, self).__init__()
        self.query = nn.Parameter(torch.randn(hidden_size))
        self.key_layer = nn.Linear(hidden_size, hidden_size)
        self.value_layer = nn.Linear(hidden_size, hidden_size)
        self.dropout = nn.Dropout(0.1)
    
    def forward(self, stock_latent):
        self.key = self.key_layer(stock_latent)
        self.value = self.value_layer(stock_latent)
        attention_weights = torch.matmul(self.query, self.key.transpose(1,0))
        # 使用 Python 标量进行缩放，避免 CPU/GPU device 不一致的问题
        scale = math.sqrt(self.key.shape[1] + 1e-6)
        attention_weights = attention_weights / scale
        attention_weights = self.dropout(attention_weights)
        attention_weights = F.relu(attention_weights)
        attention_weights = F.softmax(attention_weights, dim=0)
        if torch.isnan(attention_weights).any() or torch.isinf(attention_weights).any():
            return torch.zeros_like(self.value[0])
        else:
            context_vector = torch.matmul(attention_weights, self.value)
            return context_vector 

class FactorPredictor(nn.Module):
    def __init__(self, hidden_size, num_factor):
        super(FactorPredictor, self).__init__()
        self.hidden_size = hidden_size
        self.num_factor = num_factor
        self.attention_layers = nn.ModuleList([AttentionLayer(self.hidden_size) for _ in range(num_factor)])
        self.linear = nn.Linear(hidden_size, hidden_size)
        self.leakyrelu = nn.LeakyReLU()
        self.mu_layer = nn.Linear(hidden_size, 1)
        self.sigma_layer = nn.Linear(hidden_size, 1)
        self.softplus = nn.Softplus()

    def forward(self, stock_latent):
        for i in range(self.num_factor):
            attention_layer = self.attention_layers[i](stock_latent)
            if i == 0:
                h_multi = attention_layer
            else:
                h_multi = torch.cat((h_multi, attention_layer), dim=0)
        h_multi = h_multi.view(self.num_factor, -1)
        h_multi = self.linear(h_multi)
        h_multi = self.leakyrelu(h_multi)
        pred_mu = self.mu_layer(h_multi)
        pred_sigma = self.sigma_layer(h_multi)
        pred_sigma = self.softplus(pred_sigma)
        pred_mu = pred_mu.view(-1)
        pred_sigma = pred_sigma.view(-1)
        return pred_mu, pred_sigma

class FeatureSelector(nn.Module):
    def __init__(self, num_features, hidden_size):
        super(FeatureSelector, self).__init__()
        self.num_features = num_features
        self.linear1 = nn.Linear(num_features, hidden_size)
        self.leakyrelu = nn.LeakyReLU()
        self.gru = nn.GRU(hidden_size, hidden_size, batch_first=True)
        self.linear2 = nn.Linear(hidden_size, num_features * 2)

    def forward(self, x):
        batch_size, seq_len, num_features = x.shape
        out = self.linear1(x)
        out = self.leakyrelu(out)
        out, _ = self.gru(out)
        logits = self.linear2(out)
        logits = logits.view(batch_size, seq_len, num_features, 2)
        probs = F.softmax(logits, dim=-1)
        select_probs = probs[:, :, :, 0]
        if self.training:
            mask = select_probs + (torch.round(select_probs) - select_probs).detach()
        else:
            mask = torch.round(select_probs)
        return mask

class FeatureReconstructor(nn.Module):
    def __init__(self, num_features, hidden_size):
        super(FeatureReconstructor, self).__init__()
        self.encoder = nn.Sequential(
            nn.Linear(num_features, hidden_size),
            nn.LeakyReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.LeakyReLU()
        )
        self.decoder = nn.Linear(hidden_size, num_features)

    def forward(self, masked_features):
        h = self.encoder(masked_features)
        reconstructed = self.decoder(h)
        return reconstructed

class EnvFeatureExtractor(nn.Module):
    def __init__(self, num_latent, hidden_size, num_layers=1):
        super(EnvFeatureExtractor, self).__init__()
        self.num_latent = num_latent
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.normalize = nn.LayerNorm(num_latent)
        self.linear = nn.Linear(num_latent, num_latent)
        self.leakyrelu = nn.LeakyReLU()
        self.gru = nn.GRU(num_latent, hidden_size, num_layers, batch_first=True)

    def forward(self, x):
        x = self.normalize(x)
        out = self.linear(x)
        out = self.leakyrelu(out)
        stock_latent, _ = self.gru(out)
        return stock_latent[:, -1, :]

class DFQFactorVAEPro(nn.Module):
    def __init__(self, config):
        super(DFQFactorVAEPro, self).__init__()
        self.config = config
        self.feature_selector = FeatureSelector(
            num_features=config.model.num_latent,
            hidden_size=config.model.mask_hidden_size
        )
        self.feature_reconstructor = FeatureReconstructor(
            num_features=config.model.num_latent,
            hidden_size=config.model.recon_hidden_size
        )
        self.shared_alpha_layer = AlphaLayer(config.model.hidden_size)
        self.shared_beta_layer = BetaLayer(config.model.hidden_size, config.model.num_factor)
        self.shared_factor_decoder = FactorDecoder(
            self.shared_alpha_layer,
            self.shared_beta_layer
        )
        self.vae_feature_extractor = FeatureExtractor(
            num_latent=config.model.num_latent,
            hidden_size=config.model.hidden_size,
            num_layers=config.model.num_layers
        )
        self.vae_factor_encoder = FactorEncoder(
            num_factors=config.model.num_factor,
            num_portfolio=config.model.num_portfolio,
            hidden_size=config.model.hidden_size
        )
        self.vae_factor_predictor = FactorPredictor(
            hidden_size=config.model.hidden_size,
            num_factor=config.model.num_factor
        )
        if config.use_environmental_training:
            self.env_vae_feature_extractor = EnvFeatureExtractor(
                num_latent=config.model.num_latent + config.data.env_size,
                hidden_size=config.model.hidden_size,
                num_layers=config.model.num_layers
            )
            self.env_vae_factor_encoder = FactorEncoder(
                num_factors=config.model.num_factor,
                num_portfolio=config.model.num_portfolio,
                hidden_size=config.model.hidden_size
            )
            self.env_vae_factor_predictor = FactorPredictor(
                hidden_size=config.model.hidden_size,
                num_factor=config.model.num_factor
            )
        else:
            self.env_vae_feature_extractor = None
            self.env_vae_factor_encoder = None
            self.env_vae_factor_predictor = None

    def forward(self, x, env_vars, returns):
        if self.config.use_feature_selection:
            feature_mask = self.feature_selector(x)
            masked_features = x * feature_mask
            reconstructed_features = self.feature_reconstructor(masked_features)
            reconstruction_loss = F.mse_loss(reconstructed_features, x)
        else:
            feature_mask = torch.ones_like(x)
            masked_features = x
            reconstruction_loss = torch.tensor(0.0, device=x.device)

        vae_stock_latent = self.vae_feature_extractor(masked_features)
        vae_factor_mu, vae_factor_sigma = self.vae_factor_encoder(vae_stock_latent, returns)
        vae_reconstruction = self.shared_factor_decoder(vae_stock_latent, vae_factor_mu, vae_factor_sigma)
        vae_pred_mu, vae_pred_sigma = self.vae_factor_predictor(vae_stock_latent)

        vae_reconstruction_loss = F.mse_loss(vae_reconstruction, returns)
        vae_kl_divergence = self.KL_Divergence(vae_factor_mu, vae_factor_sigma, vae_pred_mu, vae_pred_sigma)
        vae_loss = vae_reconstruction_loss + vae_kl_divergence

        if self.config.use_environmental_training:
            env_features = torch.cat([masked_features, env_vars], dim=-1)
            env_vae_stock_latent = self.env_vae_feature_extractor(env_features)
            env_vae_factor_mu, env_vae_factor_sigma = self.env_vae_factor_encoder(env_vae_stock_latent, returns)
            env_vae_reconstruction = self.shared_factor_decoder(env_vae_stock_latent, env_vae_factor_mu, env_vae_factor_sigma)
            env_vae_pred_mu, env_vae_pred_sigma = self.env_vae_factor_predictor(env_vae_stock_latent)
            env_vae_reconstruction_loss = F.mse_loss(env_vae_reconstruction, returns)
            env_vae_kl_divergence = self.KL_Divergence(env_vae_factor_mu, env_vae_factor_sigma, env_vae_pred_mu, env_vae_pred_sigma)
            inter_kl_divergence = self.KL_Divergence(vae_pred_mu, vae_pred_sigma, env_vae_pred_mu, env_vae_pred_sigma)
            # combine reconstruction and kl to a single env VAE loss value
            env_vae_loss = env_vae_reconstruction_loss + env_vae_kl_divergence
        else:
            env_vae_loss = torch.tensor(0.0, device=x.device)
            inter_kl_divergence = torch.tensor(0.0, device=x.device)
            env_vae_reconstruction = torch.zeros_like(vae_reconstruction)

        total_loss = (
            self.config.model.lambda_recon * reconstruction_loss +
            self.config.model.lambda_vae * vae_loss +
            self.config.model.lambda_env_vae * env_vae_loss +
            self.config.model.lambda_kl * inter_kl_divergence
        )

        return {
            'total_loss': total_loss,
            'reconstruction_loss': reconstruction_loss,
            'vae_loss': vae_loss,
            'env_vae_loss': env_vae_loss,
            'inter_kl': inter_kl_divergence,
            'predictions': vae_reconstruction,
            'feature_mask': feature_mask,
            'vae_reconstruction': vae_reconstruction,
            'env_vae_reconstruction': env_vae_reconstruction if self.config.use_environmental_training else torch.zeros_like(vae_reconstruction)
        }

    def prediction(self, x):
        if self.config.use_feature_selection:
            feature_mask = self.feature_selector(x)
            masked_features = x * feature_mask
        else:
            feature_mask = torch.ones_like(x)
            masked_features = x * feature_mask

        vae_stock_latent = self.vae_feature_extractor(masked_features)
        pred_mu, pred_sigma = self.vae_factor_predictor(vae_stock_latent)
        if self.config.use_mean_prediction:
            y_pred = self.shared_factor_decoder.predict_mean(vae_stock_latent, pred_mu)
        else:
            y_pred = self.shared_factor_decoder(vae_stock_latent, pred_mu, pred_sigma)
        return y_pred

    @staticmethod
    def KL_Divergence(mu1, sigma1, mu2, sigma2):
        sigma1 = torch.clamp(sigma1, min=1e-6)
        sigma2 = torch.clamp(sigma2, min=1e-6)
        kl_div = (torch.log(sigma2 / sigma1) +
                 (sigma1**2 + (mu1 - mu2)**2) / (2 * sigma2**2) - 0.5).sum()
        return kl_div


