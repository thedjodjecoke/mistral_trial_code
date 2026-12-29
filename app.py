"""App Streamlit : KAN [1, 5, 1] + PINN 1D avec modification manuelle des paramètres.

Lancer avec :
    streamlit run app.py
"""

import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import torch

from pinn import CONTROL_POINTS, forcing, predict, train_pinn

PARAM_NAMES = ("coef", "scale_base", "scale_sp")
WIDTH = (1, 5, 1)


def parameter_snapshot(model):
    return [
        {name: getattr(layer, name).detach().clone() for name in PARAM_NAMES}
        for layer in model.act_fun
    ]


def restore_parameters(model, snapshot):
    with torch.no_grad():
        for layer, saved in zip(model.act_fun, snapshot):
            for name in PARAM_NAMES:
                getattr(layer, name).copy_(saved)


def parameter_frame(tensor, param_name):
    records = []
    if param_name == "coef" and tensor.ndim == 3:
        for in_idx, out_idx, coef_idx in np.ndindex(tuple(tensor.shape)):
            records.append(
                {
                    "entrée": in_idx + 1,
                    "sortie": out_idx + 1,
                    "coefficient": coef_idx + 1,
                    "valeur": float(tensor[in_idx, out_idx, coef_idx].item()),
                }
            )
    else:
        for in_idx, out_idx in np.ndindex(tuple(tensor.shape)):
            records.append(
                {
                    "entrée": in_idx + 1,
                    "sortie": out_idx + 1,
                    "valeur": float(tensor[in_idx, out_idx].item()),
                }
            )
    return pd.DataFrame(records)


def apply_parameter_edits(layer, param_name, edited):
    parameter = getattr(layer, param_name)
    current = parameter.detach().cpu().numpy().reshape(-1)
    values = pd.to_numeric(edited["valeur"], errors="coerce").to_numpy(dtype=np.float32)
    if values.shape != current.shape:
        return
    values = np.where(np.isnan(values), current, values)
    if np.allclose(values, current, rtol=0.0, atol=1e-6):
        return
    updated = torch.tensor(
        values, dtype=parameter.dtype, device=parameter.device
    ).reshape(parameter.shape)
    with torch.no_grad():
        parameter.copy_(updated)


st.set_page_config(page_title="KAN [1,5,1] + PINN 1D", layout="wide")

st.title("KAN [1, 5, 1] + PINN 1D — modification manuelle des paramètres")
st.markdown(
    """
Équation résolue : **-u''(x) = f(x)** sur ]0,1[ avec **u(0) = u(1) = 0** et f(x) = π² sin(πx).
Solution exacte : **u(x) = sin(πx)**.

Le réseau est entraîné une première fois. Ensuite, modifie directement les paramètres
**coef**, **scale_base** ou **scale_sp** dans le tableau : la prédiction est recalculée
sans réentraînement et sans appel à l'optimiseur.
"""
)

st.sidebar.header("Entraînement")
st.sidebar.write("Architecture : **[1, 5, 1]**")
n_iter = st.sidebar.slider("Itérations Adam", 100, 5000, 500, 100)
retrain = st.sidebar.button("Entraîner / Réentraîner", key="train_model")
st.sidebar.markdown(
    """
L’entraînement n’est lancé qu’au chargement initial ou avec ce bouton.
Les modifications manuelles des paramètres ne le déclenchent pas.
"""
)

if retrain or "model" not in st.session_state:
    with st.spinner("Entraînement initial du KAN-PINN..."):
        model, losses = train_pinn(
            [point[1] for point in CONTROL_POINTS],
            control_weight=10.0,
            n_iter=n_iter,
            width=WIDTH,
            grid=5,
            k=3,
        )
    st.session_state["model"] = model
    st.session_state["losses"] = losses
    st.session_state["trained_params"] = parameter_snapshot(model)
    st.session_state["trained_prediction"] = None
    st.session_state["editor_version"] = st.session_state.get("editor_version", 0) + 1
    st.rerun()

model = st.session_state["model"]
losses = st.session_state["losses"]

if st.session_state.get("trained_prediction") is None:
    _, trained_u, _ = predict(model, 200)
    st.session_state["trained_prediction"] = trained_u.detach().clone()
trained_u = st.session_state["trained_prediction"]

st.subheader("Modifier les paramètres sans réentraînement")
st.write(
    "Choisis une couche et un tenseur, puis modifie les cellules de la colonne **Valeur**. "
    "La courbe après modification se met à jour automatiquement."
)

if st.button("Restaurer les paramètres entraînés", key="reset_parameters"):
    restore_parameters(model, st.session_state["trained_params"])
    st.session_state["editor_version"] = st.session_state.get("editor_version", 0) + 1
    st.rerun()

layer_idx = st.selectbox(
    "Couche",
    options=list(range(len(model.act_fun))),
    format_func=lambda idx: (
        f"Couche {idx + 1} : {model.act_fun[idx].in_dim} → {model.act_fun[idx].out_dim}"
    ),
)
param_labels = {
    "coef": "coef — coefficients de spline",
    "scale_base": "scale_base — partie SiLU",
    "scale_sp": "scale_sp — partie spline",
}
param_name = st.selectbox(
    "Paramètre",
    options=PARAM_NAMES,
    format_func=lambda name: param_labels[name],
)
layer = model.act_fun[layer_idx]
parameter = getattr(layer, param_name)
frame = parameter_frame(parameter.detach(), param_name)
editor_key = (
    f"parameter_editor_{st.session_state.get('editor_version', 0)}_"
    f"{layer_idx}_{param_name}"
)
edited = st.data_editor(
    frame,
    key=editor_key,
    num_rows="fixed",
    disabled=[column for column in frame.columns if column != "valeur"],
    column_config={
        "valeur": st.column_config.NumberColumn(
            "Valeur", step=0.01, format="%.6f"
        )
    },
    use_container_width=True,
)
apply_parameter_edits(layer, param_name, edited)

x, u_pred, u_xx = predict(model, 200)
x_np = x.numpy().ravel()
u_np = u_pred.numpy().ravel()
trained_np = trained_u.numpy().ravel()
u_exact_np = torch.sin(math.pi * x).numpy().ravel()
residual_np = (-u_xx - forcing(x)).detach().numpy().ravel()
error_max = float((u_pred - torch.sin(math.pi * x)).abs().max())
error_trained = float((trained_u - torch.sin(math.pi * x)).abs().max())

col1, col2 = st.columns(2)

with col1:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=x_np,
            y=u_exact_np,
            mode="lines",
            name="Solution exacte sin(πx)",
            line=dict(dash="dash", color="gray"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x_np,
            y=trained_np,
            mode="lines",
            name="Prédiction entraînée",
            line=dict(dash="dot", color="darkgray"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x_np,
            y=u_np,
            mode="lines",
            name="Prédiction après modification",
            line=dict(color="royalblue", width=2),
        )
    )
    fig.update_layout(
        title="u(x) : avant / après modification des paramètres",
        xaxis_title="x",
        yaxis_title="u(x)",
    )
    st.plotly_chart(fig, use_container_width=True)

with col2:
    fig_res = go.Figure()
    fig_res.add_trace(
        go.Scatter(
            x=x_np,
            y=residual_np,
            mode="lines",
            name="-u'' - f",
            line=dict(color="darkorange"),
        )
    )
    fig_res.add_hline(y=0, line=dict(dash="dash", color="gray"))
    fig_res.update_layout(
        title="Résidu après modification : -u''(x) - f(x)", xaxis_title="x"
    )
    st.plotly_chart(fig_res, use_container_width=True)

st.subheader("Résultats")
m1, m2, m3, m4 = st.columns(4)
m1.metric("Erreur max actuelle", f"{error_max:.3e}")
m2.metric("Erreur max entraînée", f"{error_trained:.3e}")
m3.metric("Perte physique à l'entraînement", f"{losses['phys']:.3e}")
m4.metric("Perte totale à l'entraînement", f"{losses['total']:.3e}")
st.caption(
    "Les pertes affichées sont celles de l’entraînement ; elles ne sont pas recalculées "
    "après les modifications manuelles."
)
