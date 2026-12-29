"""App Streamlit : KAN (pykan) + PINN 1D avec points de controle modifiables en direct.

Lancer avec :
    streamlit run app.py
"""

import math

import plotly.graph_objects as go
import streamlit as st
import torch

from pinn import CONTROL_POINTS, forcing, predict, train_pinn

st.set_page_config(page_title="KAN + PINN 1D", layout="wide")

st.title("KAN + PINN 1D — points de contrôle interactifs")
st.markdown(
    """
Équation résolue : **-u''(x) = f(x)** sur ]0,1[ avec **u(0) = u(1) = 0** et f(x) = π² sin(πx).
Solution exacte : **u(x) = sin(πx)**.

Un KAN (package `pykan`) est entraîné comme un PINN : perte de physique + conditions
aux limites + **points de contrôle**. Modifie les valeurs des points de contrôle
dans la barre latérale et observe l'impact sur la prédiction.
"""
)

# ---------------------------------------------------------------------------
# Barre latérale : points de contrôle et hyperparamètres
# ---------------------------------------------------------------------------
st.sidebar.header("Points de contrôle")
control_x = [p[0] for p in CONTROL_POINTS]
control_y = []
for x, y_exact in CONTROL_POINTS:
    control_y.append(
        st.sidebar.slider(
            f"u({x:g})  (exact : {y_exact:.3f})",
            min_value=-1.5,
            max_value=1.5,
            value=round(y_exact, 3),
            step=0.01,
            key=f"control_{x}",
        )
    )

st.sidebar.header("Entraînement")
control_weight = st.sidebar.slider("Poids des points de contrôle", 0.0, 100.0, 10.0, 1.0)
n_iter = st.sidebar.slider("Itérations Adam", 100, 5000, 500, 100)
auto_retrain = st.sidebar.checkbox("Réentraîner automatiquement", value=True)
retrain_button = st.sidebar.button("Réentraîner")

st.sidebar.markdown(
    """
**À essayer**
- Laisse les points sur la solution exacte : la prédiction la retrouve.
- Force u(0.5) = 0 : la physique déforme toute la courbe.
- Mets le poids des points de contrôle à 0 : ils sont ignorés.
"""
)


# ---------------------------------------------------------------------------
# Entraînement (mis en cache dans la session)
# ---------------------------------------------------------------------------
def train_if_needed():
    key = (tuple(control_y), control_weight, n_iter)
    forced = st.session_state.get("force_retrain", False)
    st.session_state["force_retrain"] = False

    params_changed = st.session_state.get("key") != key
    should_train = (
        "model" not in st.session_state
        or forced
        or retrain_button
        or (auto_retrain and params_changed)
    )
    if should_train:
        with st.spinner("Entraînement du KAN-PINN en cours..."):
            model, losses = train_pinn(
                control_y,
                control_x=control_x,
                control_weight=control_weight,
                n_iter=n_iter,
            )
        st.session_state["model"] = model
        st.session_state["losses"] = losses
        st.session_state["key"] = key
    elif params_changed and not auto_retrain:
        st.info("Points de contrôle modifiés : clique sur « Réentraîner ».")

    return st.session_state["model"], st.session_state["losses"]


if retrain_button:
    st.session_state["force_retrain"] = True

model, losses = train_if_needed()

# ---------------------------------------------------------------------------
# Résultats
# ---------------------------------------------------------------------------
x, u_pred, u_xx = predict(model, 200)
x_np = x.numpy().ravel()
u_np = u_pred.numpy().ravel()
u_exact_np = torch.sin(math.pi * x).detach().numpy().ravel()
residual_np = (-u_xx - forcing(x)).detach().numpy().ravel()
error_max = float(abs(u_pred - torch.sin(math.pi * x)).max())

col1, col2 = st.columns(2)

with col1:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(x=x_np, y=u_exact_np, mode="lines", name="Solution exacte sin(πx)",
                   line=dict(dash="dash", color="gray"))
    )
    fig.add_trace(
        go.Scatter(x=x_np, y=u_np, mode="lines", name="Prédiction KAN-PINN",
                   line=dict(color="royalblue", width=2))
    )
    fig.add_trace(
        go.Scatter(x=control_x, y=control_y, mode="markers+text", name="Points de contrôle",
                   text=[f"u({c:g})" for c in control_x], textposition="top center",
                   marker=dict(size=12, color="crimson", symbol="circle"))
    )
    fig.update_layout(title="u(x) : prédiction vs solution exacte", xaxis_title="x", yaxis_title="u(x)")
    st.plotly_chart(fig, use_container_width=True)

with col2:
    fig_res = go.Figure()
    fig_res.add_trace(
        go.Scatter(x=x_np, y=residual_np, mode="lines", name="-u'' - f", line=dict(color="darkorange"))
    )
    fig_res.add_hline(y=0, line=dict(dash="dash", color="gray"))
    fig_res.update_layout(title="Résidu de l'équation -u''(x) - f(x)", xaxis_title="x")
    st.plotly_chart(fig_res, use_container_width=True)

st.subheader("Pertes finales")
m1, m2, m3, m4 = st.columns(4)
m1.metric("Physique", f"{losses['phys']:.3e}")
m2.metric("Conditions aux limites", f"{losses['bc']:.3e}")
m3.metric("Points de contrôle", f"{losses['data']:.3e}")
m4.metric("Erreur max vs exact", f"{error_max:.3e}")
