# Les imports
import random
import copy
import torch
import torch.nn as nn
import pickle

import matplotlib.pyplot as plt
from collections import deque

from tqdm import tqdm

class NeuralNetwork(nn.Module):
    def __init__(self, layer_dims, output_activation=None):
        super(NeuralNetwork, self).__init__()        
        # Création des couches séquentielles
        layers = []
        for i in range(len(layer_dims) - 1):
            layers.append(nn.Linear(layer_dims[i], layer_dims[i + 1]))
            if i < len(layer_dims) - 2:  # ReLU pour toutes les couches sauf la dernière
                layers.append(nn.ReLU())
        
        # Ajout de l'activation de sortie si spécifiée
        if output_activation:
            layers.append(output_activation)
        
        self.model = nn.Sequential(*layers)
        
    def forward(self, x):
        return self.model(x)

class DeepQLAgent():
    def __init__(self, state_features, nb_actions, layer_dims, alpha = 0.1, gamma = 0.9, epsilon = 0.2, memory_size=10000, batch_size=32, train_frequency=500):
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

        self.actions_one_hot = {}     # Dictionnaire pour passer de l'action à l'index one-hot
        self.one_hot_actions = {}     # Dictionnaire pour passer de l'index one-hot à l'action (Afin de pouvoir l'utiliser dans l'environnement)
        self.one_hot_index = 0        # Prochain index pour le one-hot
        
        # Initialisation des réseaux avec la même architecture
        self.actor = NeuralNetwork(layer_dims)
        self.critic = copy.deepcopy(self.actor)
    
        
        # Optimiseurs
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=alpha)
        
        # Initialisation des hyperparamètres
        self.state_features = state_features
        self.nb_actions = nb_actions
        self.gamma = gamma
        self.epsilon = epsilon
        self.layer_dims = layer_dims
        self.memory_size = memory_size
        self.batch_size = batch_size
        self.train_frequency = train_frequency
        self.total_train_steps = 0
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

    def get_q_values(self, state, actions, network="Actor"):
        """
        state : tuple ou liste représentant l'état
        actions : Tensor one-hot – peut être sur CPU ou GPU
        network : "Actor" ou "Critic"
        """
        # 1) Choix du réseau
        ann = self.actor if network == "Actor" else self.critic

        # 2) Récupération dynamique du device du réseau
        device = next(ann.parameters()).device

        # 3) Création du tensor d'état ET envoi sur le même device
        state_np     = self.valid_state(state)
        state_tensor = torch.tensor(state_np, dtype=torch.float32, device=device).unsqueeze(0)

        # 4) On colle vos actions sur ce même device
        actions = actions.to(device)

        # 5) Répéter l'état et concaténer
        states = state_tensor.repeat(actions.size(0), 1)
        x      = torch.cat([states, actions], dim=1)

        # 6) Forward, avec ou sans grad selon Actor/Critic
        if network == "Actor":
            return ann(x)
        else:
            with torch.no_grad():
                return ann(x)


    def choose_action(self, state, possible_actions, network="Actor", epsilon = None):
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

        if epsilon is None:
            epsilon = self.epsilon

        # Exploration vs exploitation
        if random.random() < epsilon:
            # Exploration : choisir une action aléatoire parmi les actions possibles
            action = random.choice(possible_actions)
            
            q_value = self.get_q_values(state, action.unsqueeze(0), network).item()
        else:
            # Exploitation
            q_values = self.get_q_values(state, possible_actions, network)

            # Choisir l'action avec la valeur Q maximale
            index = torch.argmax(q_values).item()
            action = possible_actions[index]
            q_value = q_values[index].item()
        
        return action, q_value 

    def train_step(self, env, experience_replay, step):
        """
        Méthode pour mettre à jour les paramètres du réseau de neurones en utilisant les expériences de la mémoire
        """
        # Vérifier si on a assez d'expériences
        if len(experience_replay) < self.batch_size:
            return

        # Tirer un batch aléatoire d'expériences
        experiences = random.sample(list(experience_replay), self.batch_size)

        # Extraire les colonnes state, action, reward, next_state, done
        states, actions, rewards, next_states, dones = zip(*experiences)
        states = torch.tensor(states, dtype=torch.float32)
        actions = torch.cat(actions, dim=0)
        rewards = torch.tensor(rewards, dtype=torch.float32)
        next_states = torch.tensor(next_states, dtype=torch.float32)
        dones = torch.tensor(dones, dtype=torch.float32)

        # Obtenir les valeurs Q actuelles (q_current) pour les états et actions du batch
        q_current = self.actor(torch.cat([states, actions], dim=1))

        # Calculer les valeurs Q cibles (q_target)
        q_target_list = [] 
        for i in range(self.batch_size):
            # Récupérer les éléments originaux de l'expérience
            current_experience = experiences[i]
            s, a, r, s_prime, d = current_experience 

            if d:  # Si l'épisode est terminé
                q_target_list.append(torch.tensor(r, dtype=torch.float32)) # r est un scalaire
            else:
                # Utiliser s_prime (format original)
                possible_next_actions_list = env.get_legal_actions(s_prime) # Liste d'actions au format de l'env
                if not possible_next_actions_list: # Si aucune action légale depuis s_prime
                    q_value_next = 0.0 # Pas de valeur future si pas d'actions
                else:
                    possible_next_actions_one_hot = self.actions_to_one_hot(possible_next_actions_list)
                    # choose_action attend s_prime au format original
                    _, q_value_next = self.choose_action(s_prime, possible_next_actions_one_hot, network="Critic", epsilon=0)
                
                q_target_list.append(torch.tensor(r, dtype=torch.float32) + self.gamma * q_value_next)
        q_target = torch.tensor(q_target_list, dtype=torch.float32).unsqueeze(1)

        # Calculer la perte (MSE entre q_current et q_target)
        loss = nn.MSELoss()(q_current, q_target)

        # Optimisation : descente de gradient pour le réseau acteur
        self.actor_optimizer.zero_grad()
        loss.backward()
        self.actor_optimizer.step()

        self.total_train_steps += 1
        if self.total_train_steps % self.train_frequency == 0:
            self.critic.load_state_dict(self.actor.state_dict()) 


    def train(self, env, num_episodes):
        """
        Méthode pour entraîner le réseau de neurones
        """

        # Initialisation de la mémoire
        experience_replay = deque(maxlen=self.memory_size)

        # Liste pour stocker les récompenses cumulées
        rewards = []

        for _ in tqdm(range(num_episodes)):
            state = env.reset()
            done = False
            step = 0

            total_reward = 0

            # On impose un nombre maximum d'itérations pour éviter les boucles infinies
            while not done and step < 200:

                possible_actions = self.actions_to_one_hot(env.get_legal_actions(state))

                action, _ = self.choose_action(state, possible_actions, "Actor")

                # Récupérer l'indice du 1 dans le vecteur one-hot
                action_index = torch.argmax(action).item()

                # Utiliser l'indice pour récupérer le tuple correspondant dans le dictionnaire
                action_tuple = self.one_hot_actions[action_index]
                
                next_state, reward, done = env.step(action_tuple)

                # Stockage de l'expérience
                experience_replay.append((state, action.unsqueeze(0), reward, next_state, done))
                total_reward += reward
                self.train_step(env, experience_replay, step)

                state = next_state
                step += 1
            
            rewards.append(total_reward)
        
        return rewards
    
    
    
    def save(self, filename="deepq_agent.pkl"):
        data = {
            "gamma":                 self.gamma,
            "epsilon":               self.epsilon,
            "state_features":        self.state_features,
            "nb_actions":            self.nb_actions,
            "layer_dims":            self.layer_dims,
            "actor_state_dict":      self.actor.state_dict(),
            "critic_state_dict":     self.critic.state_dict(),
            "actions_one_hot":       self.actions_one_hot,
            "one_hot_actions":       self.one_hot_actions,
            "one_hot_index":         self.one_hot_index,
        }
        with open(filename, "wb") as f:
            pickle.dump(data, f)

    @staticmethod
    def load(filename="deepq_agent.pkl"):
        """Recrée un DeepQLAgent à partir d’un fichier pickle."""
        with open(filename, "rb") as f:
            data = pickle.load(f)

        agent = DeepQLAgent(
            state_features   = data["state_features"],
            nb_actions       = data["nb_actions"],
            layer_dims       = data["layer_dims"],
            gamma            = data["gamma"],
            epsilon          = data["epsilon"],
            #on peut laisser les autres paramètres par défaut
        )
        # restaurer les réseaux
        agent.actor.load_state_dict(data["actor_state_dict"])
        agent.critic.load_state_dict(data["critic_state_dict"])
        # restaurer le mapping d’actions
        agent.actions_one_hot = data["actions_one_hot"]
        agent.one_hot_actions = data["one_hot_actions"]
        agent.one_hot_index   = data["one_hot_index"]

        return agent