"""
Máscara de acciones inválidas para A2C, DQN y QR-DQN, y configuración de PPO
según el paper "A Closer Look at Invalid Action Masking in Policy Gradient
Algorithms" (Huang y Ontañón).

Qué hay aquí
------------
1) PPO con máscara (MaskablePPO) ya existe en sb3-contrib: pone a -inf los
   logits de las acciones inválidas antes del softmax, que es justo el
   "invalid action masking" del paper (el gradiente de los logits inválidos es 0).
   Aquí solo se define la configuración de PPO del paper (tabla 4 y
   optimizaciones del apéndice), compartida por PPO con y sin máscara para que
   la única diferencia entre ambos sea la máscara.

2) A2C con máscara: se usa MaskablePPO configurado para que sea A2C
   (ver `hiperparametros_a2c_mascara`).

3) DQN y QR-DQN con máscara: el paper solo trata métodos de gradiente de
   política, así que esto es una adaptación. La máscara se calcula a partir del
   propio tablero (la observación) y se aplica DENTRO de la red Q:
       - la acción voraz es la mejor entre las VÁLIDAS,
       - el objetivo de Bellman usa el máximo sobre las válidas del estado
         siguiente (la red objetivo es una copia de la misma red),
       - la exploración epsilon-greedy elige al azar solo entre las válidas.
   Solo funciona con la observación "raw" o "log2" (0 = casilla vacía).
"""
import numpy as np
import torch

from stable_baselines3 import DQN
from stable_baselines3.dqn.policies import DQNPolicy, QNetwork
from sb3_contrib import QRDQN
from sb3_contrib.qrdqn.policies import QRDQNPolicy, QuantileNetwork

MENOS_INFINITO = -1e8     # valor Q de una acción inválida (igual que el M del paper)


# ============================================================
# MÁSCARA A PARTIR DEL TABLERO
# ============================================================

def mascara_desde_obs(obs):
    """
    Acciones válidas a partir de la observación del tablero.

    obs: tensor (B, 4, 4) con la observación "raw" o "log2" (0 = casilla vacía).
    Devuelve un tensor bool (B, 4): 0 izquierda, 1 derecha, 2 arriba, 3 abajo
    (el mismo orden y el mismo resultado que Game2048Env.action_masks()).

    Un movimiento cambia el tablero si y solo si hay una ficha con una casilla
    vacía justo delante, o dos fichas iguales juntas en esa dirección.
    """
    if obs.dim() == 2:
        obs = obs.unsqueeze(0)

    ocupada = obs > 1e-6
    vacia = ~ocupada

    def iguales(a, b):
        return (a - b).abs() < 1e-4

    def alguna(x):
        return x.flatten(1).any(dim=1)

    # hueco delante de una ficha, en cada dirección
    izq = alguna(vacia[:, :, :-1] & ocupada[:, :, 1:])
    der = alguna(vacia[:, :, 1:] & ocupada[:, :, :-1])
    arr = alguna(vacia[:, :-1, :] & ocupada[:, 1:, :])
    aba = alguna(vacia[:, 1:, :] & ocupada[:, :-1, :])

    # fusiones posibles (iguales y no vacías), horizontales y verticales
    fus_h = alguna(iguales(obs[:, :, :-1], obs[:, :, 1:]) & ocupada[:, :, :-1])
    fus_v = alguna(iguales(obs[:, :-1, :], obs[:, 1:, :]) & ocupada[:, :-1, :])

    validas = torch.stack([izq | fus_h, der | fus_h, arr | fus_v, aba | fus_v], dim=1)

    # Partida terminada (ninguna válida): no se enmascara nada, para no romper
    # el argmax. Esos estados no se usan en el objetivo de Bellman (done=1).
    return validas | ~validas.any(dim=1, keepdim=True)


def _validas_aleatorias(observacion):
    """Una acción válida al azar por cada tablero de `observacion`."""
    obs = np.asarray(observacion, dtype=np.float32)
    vectorizada = obs.ndim == 3
    validas = mascara_desde_obs(torch.as_tensor(obs.reshape(-1, 4, 4))).numpy()
    acciones = np.array([np.random.choice(np.flatnonzero(fila)) for fila in validas])
    return acciones if vectorizada else acciones[0]


# ============================================================
# DQN CON MÁSCARA
# ============================================================

class QNetworkMascara(QNetwork):
    def forward(self, obs):
        q = super().forward(obs)
        return q.masked_fill(~mascara_desde_obs(obs), MENOS_INFINITO)


class PoliticaDQNMascara(DQNPolicy):
    def make_q_net(self):
        net_args = self._update_features_extractor(self.net_args, features_extractor=None)
        return QNetworkMascara(**net_args).to(self.device)


# ============================================================
# QR-DQN CON MÁSCARA
# ============================================================

class QuantileNetworkMascara(QuantileNetwork):
    def forward(self, obs):
        cuantiles = super().forward(obs)                       # (B, n_cuantiles, 4)
        validas = mascara_desde_obs(obs).unsqueeze(1)          # (B, 1, 4)
        return cuantiles.masked_fill(~validas, MENOS_INFINITO)


class PoliticaQRDQNMascara(QRDQNPolicy):
    def make_quantile_net(self):
        net_args = self._update_features_extractor(self.net_args, features_extractor=None)
        return QuantileNetworkMascara(**net_args).to(self.device)


# ============================================================
# EXPLORACIÓN SOLO ENTRE ACCIONES VÁLIDAS
# ============================================================

class _ExploracionValida:
    """Mezcla para DQN/QR-DQN: la exploración elige solo entre acciones válidas."""

    def predict(self, observation, state=None, episode_start=None, deterministic=False):
        if not deterministic and np.random.rand() < self.exploration_rate:
            return _validas_aleatorias(observation), state
        return self.policy.predict(observation, state, episode_start, deterministic)

    def _sample_action(self, learning_starts, action_noise=None, n_envs=1):
        if self.num_timesteps < learning_starts:        # fase inicial: todo al azar
            acciones = _validas_aleatorias(self._last_obs)
            return acciones, acciones
        return super()._sample_action(learning_starts, action_noise, n_envs)


class DQNMascara(_ExploracionValida, DQN):
    """DQN que solo elige (y solo explora) movimientos válidos."""


class QRDQNMascara(_ExploracionValida, QRDQN):
    """QR-DQN que solo elige (y solo explora) movimientos válidos."""


# ============================================================
# A2C CON MÁSCARA (MaskablePPO configurado como A2C)
# ============================================================

def hiperparametros_a2c_mascara():
    """
    Argumentos de MaskablePPO para que haga exactamente lo que A2C:
    un solo paso de gradiente por cada tanda de n_steps (1 época y un único
    minibatch con toda la tanda). Como la política no ha cambiado entre recoger
    los datos y actualizar, el cociente de probabilidades es 1 y el recorte de
    PPO no actúa, así que el gradiente es el de A2C. Mismos hiperparámetros y
    mismo optimizador (RMSprop) que el A2C sin máscara.
    """
    from stable_baselines3.common.sb2_compat.rmsprop_tf_like import RMSpropTFLike
    return dict(
        learning_rate=7e-4,
        n_steps=32,
        batch_size=32,          # = n_steps x 1 entorno: un único minibatch
        n_epochs=1,
        gamma=0.99,
        gae_lambda=0.95,
        ent_coef=0.01,
        vf_coef=0.5,
        max_grad_norm=0.5,
        normalize_advantage=False,
        policy_kwargs=dict(
            optimizer_class=RMSpropTFLike,
            optimizer_kwargs=dict(alpha=0.99, eps=1e-5, weight_decay=0),
        ),
    )


# ============================================================
# PPO SEGÚN EL PAPER (con y sin máscara)
# ============================================================

class CalendarioLineal:
    """Learning rate que decae linealmente a 0 durante el entrenamiento (annealing)."""

    def __init__(self, inicial):
        self.inicial = inicial

    def __call__(self, progreso_restante):
        return progreso_restante * self.inicial


def hiperparametros_ppo(config="paper"):
    """
    Hiperparámetros de PPO.

    "paper": tabla 4 del paper (gamma 0,99; lambda GAE 0,97; clip 0,2; entropía
        0,01; norma máxima del gradiente 0,5; 10 épocas; lr 3e-4) y las
        optimizaciones del apéndice que SB3 permite: annealing lineal del lr,
        normalización de ventajas, minibatches, recorte global del gradiente,
        inicialización ortogonal (ya viene por defecto) y recorte de la pérdida
        de la función de valor. Además se escala la recompensa (ver
        `escalar_recompensa`), necesario para que ese recorte tenga sentido.
        NO se normaliza la observación (obligaría a guardar sus estadísticas
        junto a cada modelo).
    "anterior": la configuración que se usó en las fases anteriores.
    """
    if config == "paper":
        return dict(
            learning_rate=CalendarioLineal(3e-4),
            n_steps=2048,
            batch_size=256,
            n_epochs=10,
            gamma=0.99,
            gae_lambda=0.97,
            clip_range=0.2,
            clip_range_vf=0.2,
            ent_coef=0.01,
            max_grad_norm=0.5,
            normalize_advantage=True,
        )
    if config == "anterior":
        return dict(
            learning_rate=3e-4,
            n_steps=2048,
            batch_size=256,
            n_epochs=10,
            gamma=0.99,
            gae_lambda=0.95,
            ent_coef=0.01,
        )
    raise ValueError(f"config desconocida: {config}")


def escalar_recompensa(env, gamma=0.99):
    """
    Escalado de recompensas del paper: divide la recompensa por la desviación
    típica del retorno descontado acumulado. Se aplica SOLO al entorno de
    entrenamiento, por fuera de Monitor, así que los episodios registrados y la
    evaluación siguen usando la puntuación real del juego.
    """
    import gymnasium as gym
    return gym.wrappers.NormalizeReward(env, gamma=gamma)