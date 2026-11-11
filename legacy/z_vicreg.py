# # f: encoder network, lambda, mu, nu: coefficients of the
# invariance, variance and covariance losses, N: batch size
# , D: dimension of the representations
# # mse_loss: Mean square error loss function, off_diagonal:
# off-diagonal elements of a matrix, relu: ReLU activation
# function
for x in loader: # load a batch with N samples
    # two randomly augmented versions of x
    x_a, x_b = augment(x)
    # compute representations
    z_a = f(x_a) # N x D
    z_b = f(x_b) # N x D
    # invariance loss
    sim_loss = mse_loss(z_a, z_b)
    # variance loss
    std_z_a = torch.sqrt(z_a.var(dim=0) + 1e-04)
    std_z_b = torch.sqrt(z_b.var(dim=0) + 1e-04)
    std_loss = torch.mean(relu(1 - std_z_a)) + torch.mean(
    relu(1 - std_z_b))
    # covariance loss
    z_a = z_a - z_a.mean(dim=0)
    z_b = z_b - z_b.mean(dim=0)
    cov_z_a = (z_a.T @ z_a) / (N - 1)
    cov_z_b = (z_b.T @ z_b) / (N - 1)
    cov_loss = off_diagonal(cov_z_a).pow_(2).sum() / D
    + off_diagonal(cov_z_b).pow_(2).sum() / D
    # loss
    loss = lambda * sim_loss + mu * std_loss + nu * cov_loss
    # optimization step
    loss.backward()
    optimizer.step()