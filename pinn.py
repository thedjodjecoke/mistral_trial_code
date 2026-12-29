"""PINN 1D avec un KAN (package ``pykan``) :  -u''(x) = f(x)  sur ]0,1[, u(0) = u(1) = 0.

Choix :
    f(x) = pi^2 sin(pi x)   =>   solution exacte u(x) = sin(pi x)

La loss combine :
    - physique :  MSE(-u''(x) - f(x)) aux points de collocation
    - bord     :  MSE(u(0)) + MSE(u(1))
    - controle :  MSE(u(x_c) - y_c) aux points de controle modifiables
"""

import math

import torch
from kan import KAN

PI = math.pi

# Points de controle par defaut : (position, valeur exacte sin(pi x)).
CONTROL_POINTS = [(0.25, math.sin(PI * 0.25)), (0.5, 1.0), (0.75, math.sin(PI * 0.75))]


def exact_solution(x):
    return torch.sin(PI * x)


def forcing(x):
    return PI**2 * torch.sin(PI * x)


def train_pinn(
    control_y,
    control_x=None,
    control_weight: float = 10.0,
    n_collocation: int = 50,
    n_iter: int = 2000,
    width=(1, 8, 8, 1),
    grid: int = 20,
    k: int = 5,
    lr: float = 1e-3,
    seed: int = 0,
):
    """Entraîne le KAN-PINN. control_y : valeurs cibles aux points de controle.

    Retourne (model, losses) avec les pertes finales en dictionnaire.
    """
    if control_x is None:
        control_x = [p[0] for p in CONTROL_POINTS]
    torch.manual_seed(seed)

    model = KAN(
        width=list(width),
        grid=grid,
        k=k,
        seed=seed,
        symbolic_enabled=False,
        auto_save=False,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    x_r = torch.linspace(0.0, 1.0, n_collocation).unsqueeze(1).requires_grad_(True)
    x_bc = torch.tensor([[0.0], [1.0]])
    x_c = torch.tensor(control_x, dtype=torch.float32).unsqueeze(1)
    y_c = torch.tensor(control_y, dtype=torch.float32).unsqueeze(1)
    ones = torch.ones_like(x_r)

    for _ in range(n_iter):
        u = model(x_r)
        u_x = torch.autograd.grad(u, x_r, ones, create_graph=True)[0]
        u_xx = torch.autograd.grad(u_x, x_r, ones)[0]

        loss_phys = torch.mean((-u_xx - forcing(x_r)) ** 2)
        loss_bc = torch.mean(model(x_bc) ** 2)
        loss_data = torch.mean((model(x_c) - y_c) ** 2)
        loss = loss_phys + loss_bc + control_weight * loss_data

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    losses = {
        "phys": loss_phys.item(),
        "bc": loss_bc.item(),
        "data": loss_data.item(),
        "total": loss.item(),
    }
    return model, losses


def predict(model, n_points: int = 200):
    """Retourne (x, u_pred, u_xx) sur une grille reguliere (tenseurs detaches)."""
    x = torch.linspace(0.0, 1.0, n_points).unsqueeze(1).requires_grad_(True)
    u = model(x)
    ones = torch.ones_like(x)
    u_x = torch.autograd.grad(u, x, ones, create_graph=True)[0]
    u_xx = torch.autograd.grad(u_x, x, ones)[0]
    return x.detach(), u.detach(), u_xx.detach()
