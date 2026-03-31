# Les imports
from abc import ABC, abstractmethod

import random

import torch
import torch.nn as nn

from tqdm import tqdm

class NeuralNetwork(nn.Module) :
    def __init__(self, layer_dims, output_activation=None):
        super(NeuralNetwork, self).__init__()

        # Création des couches séquentielles
        layers = []
        for i in range(len(layer_dims) - 1):
            layers.append(nn.Linear(layer_dims[i], layer_dims[i + 1]))
            if i < len(layer_dims) - 2:  # ReLU pour toutes les couches sauf la dernière
                layers.append(nn.Tanh())
        
        # Ajout de l'activation de sortie si spécifiée
        if output_activation:
            layers.append(output_activation)
        
        self.model = nn.Sequential(*layers)
        
    def forward(self, x):
        return self.model(x)

class DeepRLAgent():
    def __init__(self, state_features, nb_actions, layer_dims, alpha = 0.1, gamma = 0.9, epsilon = 0.1):
        """
        state_features : nombre de caractéristiques d'état
        nb_actions : nombre d'actions possibles
        layer_dims : liste des dimensions des couches du réseau de neurones
        alpha : taux d'apprentissage
        gamma : facteur de discount
        epsilon : taux d'exploration
        memory_size : taille de la mémoire d'expérience
        batch_size : taille du batch d'entraînement
        train_frequency : fréquence d'entraînement (nombre de pas)
        """

        # Vérification des dimensions
        assert(state_features + nb_actions == layer_dims[0])
        assert(layer_dims[-1] == 1)

        # Traitement des actions en codage one-hot.
        self.actions_one_hot = {}     # Dictionnaire pour passer de l'action à l'index one-hot
        self.one_hot_actions = {}     # Dictionnaire pour passer de l'index one-hot à l'action (Afin de pouvoir l'utiliser dans l'environnement)
        self.one_hot_index = 0        # Prochain index pour le one-hot
        
        # Initialisation du réseau
        self.network = NeuralNetwork(layer_dims)
        
        # Optimiseurs
        self.network_optimizer = torch.optim.Adam(self.network.parameters(), lr=alpha)
        
        # Initialisation des hyperparamètres
        self.state_features = state_features
        self.nb_actions = nb_actions
        self.gamma = gamma
        self.epsilon = epsilon

    @staticmethod
    def valid_state(state):
        """
        Args:
            state (Any): état du jeux

        Returns:
            Tuple: un state mais en version immuable 
        """
        if isinstance(state, int):
            return (state,)
        else:
            return tuple(state)
        
    def actions_to_one_hot(self, actions):
        """
        Convertit une liste d'actions en une représentation one-hot.

        Paramètres :
            - actions : liste d'actions
        
        Retourne :
            - Tensor : un tenseur de taille (len(action), self.nb_actions) où chaque ligne est un vecteur one-hot représentant une action de actions.
        """
        one_hot_list = []
        for a in actions :

            # Si l'action n'est pas déjà dans le dictionnaire, on l'ajoute
            if a not in self.actions_one_hot:
                self.actions_one_hot[a] = self.one_hot_index
                self.one_hot_actions[self.one_hot_index] = a
                self.one_hot_index += 1

            one_hot_list.append(torch.zeros(self.nb_actions).scatter_(0, torch.tensor(self.actions_one_hot[a]), 1))
        
        return torch.stack(one_hot_list)

    def get_q_values(self, state, actions, network):
        """
        state : tuple représentant l'état actuel
        actions : tenseur représentant les actions possibles
        """

        # Conversion de l'état en tenseur et ajout d'une dimension de batch
        state = torch.tensor(self.valid_state(state), dtype=torch.float32).unsqueeze(0)

        # Répéter l'état pour chaque action
        states = state.repeat(actions.size(0), 1)

        # Concaténation des états et des actions
        x = torch.cat([states, actions], dim=1)

        # Passer les données dans le réseau
        return network.forward(x)

    def choose_action(self, state, possible_actions, epsilon = None):
        """    
        Choisit une action en fonction de l'état actuel et des actions possibles selon une politique epsilon-greedy

        Paramètres :
            state : état actuel
            possible_actions : liste des actions possibles en one-hot
            network : "Actor" ou "Critic" pour spécifier quel réseau utiliser
            epsilon : taux d'exploration (si None, utilise self.epsilon)

        Retourne :
            action : action choisie
            q_value : valeur Q associée à l'action choisie
        """
        # On transforme les actions avec le codage one-hot
        actions = self.actions_to_one_hot(possible_actions)

        if epsilon is None:
            epsilon = self.epsilon

        # Exploration vs exploitation
        if random.random() < epsilon:
            # Exploration : choisir une action aléatoire parmi les actions possibles
            action = random.choice(actions)
            q_value = self.get_q_values(state, action.unsqueeze(0), self.network).item()
        else:
            # Exploitation
            q_values = self.get_q_values(state, actions, self.network)

            # Choisir l'action avec la valeur Q maximale
            index = torch.argmax(q_values).item()
            action = actions[index]

            # Extraire la q-valeur
            q_value = q_values[index].item()

        # Retrouver l'action de l'env asscoiée
        index = torch.argmax(action).item()
        action_env = self.one_hot_actions[index]
        
        return action_env, action, q_value 

    @abstractmethod
    def train(self, env, num_episodes):
        """
        Méthode pour entraîner le réseau de neurones
        """

        raise("Abstract class, please implement the train method in your subclass")
        